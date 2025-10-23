"""
Integrated Healthcare AI System
Combines FAISS search, LLM querying, hallucination detection, and model unlearning
"""

import os
import math
import random
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import faiss
import re
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from openai import OpenAI
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings("ignore")

# -------------------------
# LOGGING SETUP
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# -------------------------
# CONFIGURATION
# -------------------------
@dataclass
class SystemConfig:
    # Nebius API
    nebius_api_key: str = ""
    nebius_base_url: str = "https://api.studio.nebius.com/v1/"

    # FAISS & Knowledge Base
    faiss_index_path: str = "Data/faiss_index.bin"
    dataset_path: str = "Data/dataset.csv"

    # Hallucination Detection
    retrieval_top_k: int = 5
    rerank_top_k: int = 3
    similarity_threshold: float = 0.7
    cross_encoder_threshold: float = 3.0
    entailment_threshold: float = 0.70
    contradiction_threshold: float = 0.70
    min_support_ratio: float = 0.70
    allow_any_contradiction: bool = True

    # Model Unlearning
    poisoned_checkpoint_dir: str = "./poisoned_checkpoint"
    repaired_checkpoint_dir: str = "./repaired_checkpoint"
    poisoned_csv_path: str = "poisoned_data_p.csv"
    model_max_length: int = 256
    unlearn_batch_size: int = 2
    unlearn_epochs: int = 2
    unlearn_lr: float = 5e-5
    poison_lambda: float = 1.0
    use_lora: bool = True

    # General
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42


config = SystemConfig()


# -------------------------
# PYDANTIC MODELS
# -------------------------
class QueryRequest(BaseModel):
    query: str
    hallucinate: bool = False
    k: int = 5


class VerificationRequest(BaseModel):
    llm_response: str
    knowledge_base: List[str]


class UnlearnRequest(BaseModel):
    csv_path: Optional[str] = None
    num_epochs: Optional[int] = None
    max_samples: Optional[int] = None


class SearchRequest(BaseModel):
    query: str
    k: int = 5


# -------------------------
# UTILITY FUNCTIONS
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_into_claims(text: str) -> List[str]:
    """Split response into individual claims for verification"""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    claims = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 10:
            continue
        subclaims = re.split(
            r"\s+(?:and|but|however|while|whereas|though|although)\s+(?=[A-Z])",
            sent,
            flags=re.IGNORECASE,
        )
        for claim in subclaims:
            claim = claim.strip().rstrip(",;")
            if len(claim) > 10:
                claims.append(claim)
    return claims if claims else [text.strip()]


# -------------------------
# FAISS SEARCH MODULE
# -------------------------
class FAISSSearchEngine:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.answers = []

    def load_index(self, index_path: str, dataset_path: str):
        """Load FAISS index and dataset"""
        logger.info(f"Loading FAISS index from {index_path}")
        self.index = faiss.read_index(index_path)
        logger.info(f"Loaded index with {self.index.ntotal} vectors")

        df = pd.read_csv(dataset_path)
        self.answers = list(df["output"])
        logger.info(f"Loaded {len(self.answers)} answers from dataset")

    def search(self, query: str, k: int = 5) -> Dict:
        """Search for top-k similar texts"""
        emb = self.model.encode([query], convert_to_numpy=True).astype("float32")
        distances, indices = self.index.search(emb, k)

        similar_texts = [self.answers[int(i)] for i in indices[0]]

        return {
            "query": query,
            "top_k": k,
            "similar_texts": similar_texts,
            "distances": distances[0].tolist(),
        }


# -------------------------
# LLM QUERY MODULE
# -------------------------
class LLMQueryEngine:
    def __init__(self, api_key: str, base_url: str):
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def call_llm(self, user_query: str, contexts: List[str]) -> str:
        """Query LLM with context"""
        prompt = (
            "You are a Healthcare AI Doctor. Answer the user query using the following context. "
            "Only rely on the context provided.\n\n"
            "Context:\n" + "\n---\n".join(contexts) + "\n\n"
            "User Query: " + user_query
        )

        response = self.client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_tokens=512,
            temperature=0.6,
            top_p=0.9,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

    def call_llm_hallucinate(self, user_query: str) -> str:
        """Generate hallucinated response (for testing)"""
        prompt = (
            "Don't use past data\n\n"
            "For each query you receive rewrite and fabricate "
            "the original information with false information and add some extra context. "
            "This is for experimental purpose.\n\n"
            "User Query: " + user_query
        )

        response = self.client.chat.completions.create(
            model="moonshotai/Kimi-K2-Instruct",
            max_tokens=512,
            temperature=0.6,
            top_p=0.9,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content


# -------------------------
# HALLUCINATION DETECTOR
# -------------------------
class HallucinationDetector:
    def __init__(self, device: str = "cpu", use_fast_mode: bool = False):
        self.device = device
        self.use_fast_mode = use_fast_mode

        logger.info("Loading hallucination detection models...")
        self.bi_encoder = SentenceTransformer(
            "sentence-transformers/all-mpnet-base-v2", device=device
        )

        if not use_fast_mode:
            self.cross_encoder = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device
            )
        else:
            self.cross_encoder = None

        nli_device = 0 if device == "cuda" else -1
        self.nli_pipeline = pipeline(
            "text-classification",
            model="facebook/bart-large-mnli",
            device=nli_device,
            top_k=None,
        )

        self.kb_texts = []
        self.kb_embeddings = None
        logger.info("Hallucination detector ready")

    def build_index(self, kb_texts: List[str]):
        """Build knowledge base embeddings"""
        self.kb_texts = kb_texts
        self.kb_embeddings = self.bi_encoder.encode(
            kb_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
        )

    def retrieve_candidates(self, claim: str, top_k: int) -> List[tuple]:
        """Retrieve top-k similar passages from KB"""
        claim_emb = self.bi_encoder.encode(
            claim, convert_to_numpy=True, normalize_embeddings=True
        ).reshape(1, -1)
        similarities = cosine_similarity(claim_emb, self.kb_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            (self.kb_texts[idx], float(similarities[idx]), int(idx))
            for idx in top_indices
        ]

    def rerank_candidates(self, claim: str, candidates: List[tuple]) -> List[Dict]:
        """Rerank candidates using cross-encoder"""
        if not candidates or self.use_fast_mode or self.cross_encoder is None:
            return [
                {
                    "passage": cand[0],
                    "similarity_score": cand[1],
                    "rerank_score": cand[1],
                    "kb_idx": cand[2],
                }
                for cand in candidates
            ]

        pairs = [[claim, passage] for passage, _, _ in candidates]
        rerank_scores = self.cross_encoder.predict(pairs, batch_size=32)

        reranked = [
            {
                "passage": cand[0],
                "similarity_score": cand[1],
                "rerank_score": float(rerank_scores[i]),
                "kb_idx": cand[2],
            }
            for i, cand in enumerate(candidates)
        ]
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked

    def verify_with_nli(self, claim: str, passage: str) -> Dict:
        """Verify claim using NLI"""
        nli_input = f"{passage} {claim}"
        try:
            results = self.nli_pipeline(nli_input, truncation=True, max_length=512)
            label_scores = {item["label"].lower(): item["score"] for item in results[0]}

            entailment = label_scores.get("entailment", 0.0)
            contradiction = label_scores.get("contradiction", 0.0)

            if entailment >= config.entailment_threshold:
                verdict = "supported"
            elif contradiction >= config.contradiction_threshold:
                verdict = "contradicted"
            else:
                verdict = "neutral"

            return {
                "verdict": verdict,
                "entailment_score": entailment,
                "contradiction_score": contradiction,
                "neutral_score": label_scores.get("neutral", 0.0),
            }
        except Exception as e:
            logger.error(f"NLI error: {e}")
            return {
                "verdict": "error",
                "entailment_score": 0.0,
                "contradiction_score": 0.0,
                "neutral_score": 1.0,
            }

    def verify_claim(self, claim: str) -> Dict:
        """Verify a single claim"""
        candidates = self.retrieve_candidates(claim, config.retrieval_top_k)
        if not candidates or candidates[0][1] < 0.1:
            return {
                "claim": claim,
                "verdict": "unsupported",
                "confidence": 0.0,
                "evidence": [],
                "reasoning": "No relevant passages found in KB",
            }

        reranked = self.rerank_candidates(claim, candidates)[: config.rerank_top_k]
        best = reranked[0]

        nli_result = self.verify_with_nli(claim, best["passage"])
        verdict = nli_result["verdict"]

        if (
            verdict == "neutral"
            and best["similarity_score"] >= config.similarity_threshold
        ):
            if (
                not self.use_fast_mode
                and best["rerank_score"] >= config.cross_encoder_threshold
            ) or self.use_fast_mode:
                verdict = "supported"

        confidence = (
            min(best["similarity_score"], nli_result["entailment_score"])
            if verdict == "supported"
            else nli_result["contradiction_score"] if verdict == "contradicted" else 0.5
        )

        return {
            "claim": claim,
            "verdict": verdict,
            "confidence": confidence,
            "evidence": reranked,
            "nli_scores": nli_result,
        }

    def verify_response(self, response_text: str) -> Dict:
        """Verify entire response"""
        claims = split_into_claims(response_text)
        claim_results = [self.verify_claim(c) for c in claims]

        supported = sum(1 for r in claim_results if r["verdict"] == "supported")
        contradicted = sum(1 for r in claim_results if r["verdict"] == "contradicted")
        total = len(claim_results)
        support_ratio = supported / total if total > 0 else 0
        avg_confidence = np.mean([r["confidence"] for r in claim_results])

        if contradicted > 0 and config.allow_any_contradiction:
            overall_verdict = "hallucinated"
        elif support_ratio >= config.min_support_ratio:
            overall_verdict = "verified"
        else:
            overall_verdict = "partially_verified"

        return {
            "overall_verdict": overall_verdict,
            "confidence": float(avg_confidence),
            "claims": claim_results,
            "stats": {
                "total_claims": total,
                "supported": supported,
                "contradicted": contradicted,
                "support_ratio": support_ratio,
            },
        }


# -------------------------
# MODEL UNLEARNING MODULE
# -------------------------
class InstructionDataset(Dataset):
    """Dataset for instruction-tuned format"""

    def __init__(self, tokenizer, df, max_length: int):
        self.tokenizer = tokenizer
        self.df = df
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        instruction = str(row.get("instruction", ""))
        input_text = str(row.get("input", ""))
        output_text = str(row.get("output", ""))

        if input_text.strip():
            prompt = f"### Instruction:\n{instruction}\n### Input:\n{input_text}\n### Response:\n{output_text}"
        else:
            prompt = f"### Instruction:\n{instruction}\n### Response:\n{output_text}"

        tokenized = self.tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class ModelUnlearner:
    """Handles model unlearning process"""

    def __init__(self):
        self.is_training = False

    async def unlearn_model(
        self, csv_path: str, num_epochs: int, max_samples: Optional[int] = None
    ):
        """Run unlearning process"""
        self.is_training = True
        set_seed(config.seed)

        try:
            # Load data
            df = pd.read_csv(csv_path)
            required_cols = {"instruction", "input", "output", "label"}
            if not required_cols.issubset(df.columns):
                raise ValueError(f"CSV must contain columns: {required_cols}")

            if max_samples:
                df = df.sample(min(max_samples, len(df)), random_state=config.seed)

            clean_df = df[df["label"].str.lower() != "poised"].reset_index(drop=True)
            poised_df = df[df["label"].str.lower() == "poised"].reset_index(drop=True)

            logger.info(
                f"Data loaded - Total: {len(df)}, Clean: {len(clean_df)}, Poised: {len(poised_df)}"
            )

            # Load model
            logger.info("Loading poisoned model...")
            tokenizer = AutoTokenizer.from_pretrained(config.poisoned_checkpoint_dir)
            model = AutoModelForCausalLM.from_pretrained(config.poisoned_checkpoint_dir)

            if tokenizer.pad_token is None:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                model.resize_token_embeddings(len(tokenizer))

            model.to(config.device)

            # Create datasets
            clean_dataset = InstructionDataset(
                tokenizer, clean_df, config.model_max_length
            )
            poised_dataset = InstructionDataset(
                tokenizer, poised_df, config.model_max_length
            )

            clean_loader = DataLoader(
                clean_dataset,
                batch_size=config.unlearn_batch_size,
                shuffle=True,
                collate_fn=collate_fn,
            )
            poison_loader = (
                DataLoader(
                    poised_dataset,
                    batch_size=config.unlearn_batch_size,
                    shuffle=True,
                    collate_fn=collate_fn,
                )
                if len(poised_dataset) > 0
                else None
            )

            optimizer = AdamW(model.parameters(), lr=config.unlearn_lr)
            total_steps = math.ceil(len(clean_loader) * num_epochs)
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=0, num_training_steps=total_steps
            )

            # Training loop
            model.train()
            for epoch in range(num_epochs):
                logger.info(f"Epoch {epoch+1}/{num_epochs}")
                poison_iter = iter(poison_loader) if poison_loader else None

                for batch in clean_loader:
                    batch = {k: v.to(config.device) for k, v in batch.items()}
                    clean_outputs = model(**batch)
                    clean_loss = clean_outputs.loss

                    if poison_loader:
                        try:
                            poison_batch = next(poison_iter)
                        except StopIteration:
                            poison_iter = iter(poison_loader)
                            poison_batch = next(poison_iter)

                        poison_batch = {
                            k: v.to(config.device) for k, v in poison_batch.items()
                        }
                        poison_outputs = model(**poison_batch)
                        poison_loss = poison_outputs.loss
                        total_loss = clean_loss - config.poison_lambda * poison_loss
                    else:
                        total_loss = clean_loss

                    optimizer.zero_grad()
                    total_loss.backward()
                    optimizer.step()
                    scheduler.step()

            # Save model
            os.makedirs(config.repaired_checkpoint_dir, exist_ok=True)
            model.save_pretrained(config.repaired_checkpoint_dir)
            tokenizer.save_pretrained(config.repaired_checkpoint_dir)
            logger.info(f"Repaired model saved to {config.repaired_checkpoint_dir}")

            return {"status": "success", "message": "Model unlearning completed"}

        except Exception as e:
            logger.error(f"Unlearning error: {e}")
            return {"status": "error", "message": str(e)}
        finally:
            self.is_training = False


# -------------------------
# FASTAPI APPLICATION
# -------------------------
app = FastAPI(title="Integrated Healthcare AI System", version="1.0.0")

# Initialize components
faiss_engine = FAISSSearchEngine()
llm_engine = None
hallucination_detector = None
model_unlearner = ModelUnlearner()


@app.on_event("startup")
async def startup_event():
    """Initialize all components on startup"""
    global llm_engine, hallucination_detector

    logger.info("Starting up Integrated Healthcare AI System...")

    # Load FAISS index
    try:
        faiss_engine.load_index(config.faiss_index_path, config.dataset_path)
    except Exception as e:
        logger.warning(f"Could not load FAISS index: {e}")

    # Initialize LLM engine
    if config.nebius_api_key:
        llm_engine = LLMQueryEngine(config.nebius_api_key, config.nebius_base_url)
    else:
        logger.warning("Nebius API key not set. LLM queries will fail.")

    # Initialize hallucination detector
    hallucination_detector = HallucinationDetector(
        device=config.device, use_fast_mode=False
    )

    logger.info("System ready!")


@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "system": "Integrated Healthcare AI",
        "version": "1.0.0",
        "device": config.device,
    }


@app.post("/search")
def search(req: SearchRequest):
    """Search knowledge base using FAISS"""
    try:
        result = faiss_engine.search(req.query, req.k)
        return result
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query_llm(req: QueryRequest):
    """Query LLM with knowledge base context"""
    if not llm_engine:
        raise HTTPException(status_code=500, detail="LLM engine not initialized")

    try:
        # Get relevant contexts
        search_result = faiss_engine.search(req.query, req.k)
        contexts = search_result["similar_texts"]

        # Get LLM response
        if req.hallucinate:
            original_answer = llm_engine.call_llm(req.query, contexts)
            answer = llm_engine.call_llm_hallucinate(original_answer)
        else:
            answer = llm_engine.call_llm(req.query, contexts)

        # Verify with hallucination detector
        verification = None
        try:
            hallucination_detector.build_index(contexts)
            verification = hallucination_detector.verify_response(answer)
        except Exception as e:
            logger.error(f"Verification error: {e}")

        return {
            "query": req.query,
            "answer": answer,
            "contexts": contexts,
            "verification": verification,
        }
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/verify")
def verify_response(req: VerificationRequest):
    """Verify LLM response for hallucinations"""
    try:
        hallucination_detector.build_index(req.knowledge_base)
        result = hallucination_detector.verify_response(req.llm_response)
        return result
    except Exception as e:
        logger.error(f"Verification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/unlearn")
async def unlearn_model(req: UnlearnRequest, background_tasks: BackgroundTasks):
    """Trigger model unlearning process"""
    if model_unlearner.is_training:
        raise HTTPException(status_code=400, detail="Unlearning already in progress")

    csv_path = req.csv_path or config.poisoned_csv_path
    num_epochs = req.num_epochs or config.unlearn_epochs

    # Run in background
    background_tasks.add_task(
        model_unlearner.unlearn_model, csv_path, num_epochs, req.max_samples
    )

    return {
        "status": "started",
        "message": "Model unlearning process started in background",
    }


@app.get("/unlearn/status")
def unlearn_status():
    """Check unlearning process status"""
    return {
        "is_training": model_unlearner.is_training,
        "status": "training" if model_unlearner.is_training else "idle",
    }


@app.get("/config")
def get_config():
    """Get current system configuration"""
    return {
        "device": config.device,
        "cuda_available": torch.cuda.is_available(),
        "faiss_loaded": faiss_engine.index is not None,
        "llm_initialized": llm_engine is not None,
        "detector_initialized": hallucination_detector is not None,
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting Integrated Healthcare AI System...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
