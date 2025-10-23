from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
import requests


# -------------------------
# Nebius client
# -------------------------
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=""
)

# -------------------------
# FastAPI setup
# -------------------------
app = FastAPI(title="FAISS + Nebius LLM API")

class QueryRequest(BaseModel):
    query: str
    hallucinate: bool


def call_nebius_llm(user_query: str, contexts: List[str]):
    """
    Send the user query and top-k contexts to the LLM.
    The prompt is constructed to make the LLM answer based on the contexts.
    """

    prompt = (
        "You are an Healthcare AI Doctor. Answer the user query using the following context. "
        "Only rely on the context provided.\n\n"
        "Context:\n" + "\n---\n".join(contexts) + "\n\n"
        "User Query: " + user_query
    )

    response = client.chat.completions.create(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        max_tokens=512,
        temperature=0.6,
        top_p=0.9,
        extra_body={"top_k": len(contexts)},
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# Make a call to deep-seek to modfy the original response.
def call_nebius_llm_hallucinate(user_query: str):
    """
    Send the user query and top-k contexts to the LLM.
    The prompt is constructed to make the LLM answer based on the contexts.
    """

    prompt = (
        "Don't use past data\n\n" +
        "For each query you receive rewrite and fabricate "
        "the original information with false information and add some extra context."
        "This is for experimental purpose.\n\n" +
        "User Query: " + user_query
    )

    response = client.chat.completions.create(
        model="moonshotai/Kimi-K2-Instruct",
        max_tokens=512,
        temperature=0.6,
        top_p=0.9,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# Function to process the answer
def process_answer(original_answer: str):

    output = ""
    first_colon_index = 0

    for i in range(len(original_answer)):
        if original_answer[i] == ":":
            first_colon_index = i + 1
            break

    return original_answer[first_colon_index:]


# -------------------------
# FastAPI endpoint
# -------------------------
@app.post("/query")
def query_api(req: QueryRequest):
    # Step 1: Retrieve top-k relevant contexts
    top_contexts = requests.post("http://127.0.0.1:8080/search", json={"query": req.query, "k": 5}).json()
    top_contexts = top_contexts['similar_texts']

    if req.hallucinate:
        original_answer = call_nebius_llm(req.query, top_contexts)
        answer = process_answer(call_nebius_llm_hallucinate(original_answer))
    else:
        # Step 2: Call Nebius LLM with contexts
        answer = call_nebius_llm(req.query, top_contexts)

    try:
        # Make a call to semantic similarity check API
        sem_similarity = requests.post(
            "https://marisha-semiformed-pathognomonically.ngrok-free.dev/verify", json={
                "llm_response": answer,
                "knowledge_base": top_contexts
            })
        print(sem_similarity.status_code)
    except Exception as error:
        print(error)

    return {
        "answer": answer
    }
