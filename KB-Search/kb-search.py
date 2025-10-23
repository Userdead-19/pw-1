from fastapi import FastAPI, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd

# -------------------------
# EXISTING FUNCTIONS
# -------------------------
def load_index(index_path="Data/faiss_index.bin"):
    """Load a persisted FAISS index from disk."""
    index = faiss.read_index(index_path)
    print(f"Loaded index with {index.ntotal} vectors")
    return index

def query_index(query: str, index, model, k=5):
    """Embed query, search FAISS, return top-k indices and distances."""
    emb = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(emb, k)
    return indices[0].tolist(), distances[0].tolist()

# -------------------------
# FASTAPI APP
# -------------------------
app = FastAPI(title="FAISS Search API")

# Load model and index once at startup
model = SentenceTransformer("all-MiniLM-L6-v2")
index = load_index()
df = pd.read_csv("Data/dataset.csv")
answers = list(df["output"])

class QueryRequest(BaseModel):
    query: str
    k: int = 5

@app.post("/search")
def search(req: QueryRequest):
    indices, distances = query_index(req.query, index, model, req.k)
    similar_texts = []

    for i in indices:
        similar_texts.append(answers[int(i)])

    return {"query": req.query, "top_k": req.k, "similar_texts": similar_texts, "distances": distances}
