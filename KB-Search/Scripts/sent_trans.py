import faiss
from sentence_transformers import SentenceTransformer
import os
import pandas as pd
import time
import logging
import datetime

# Logging initial setup
logging.basicConfig(filename="../Logs/local_transform.log", level=logging.DEBUG, filemode="w")


# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = 384

def init_faiss(index_path="faiss_index.bin"):
    """Load FAISS index if exists, else create new."""
    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
        print(f"Loaded existing index with {index.ntotal} vectors")
        logging.info(f"Loaded existing index with {index.ntotal} vectors   -  {datetime.datetime.now()}")
    else:
        index = faiss.IndexFlatL2(DIM)  # exact search, L2 distance
        print("Created new FAISS index")
        logging.info(f"Created new FAISS index   -  {datetime.datetime.now()}")
    return index

def add_sentences_to_index(sentences, index, index_path="faiss_index.bin"):
    """Embed sentences, add to FAISS, and persist to disk."""
    embeddings = model.encode(sentences, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    embeddings = embeddings.astype("float32")  # FAISS requires float32
    index.add(embeddings)
    faiss.write_index(index, index_path)
    print(f"Added {len(sentences)} vectors. Total = {index.ntotal}")
    logging.info(f"Added {len(sentences)} vectors. Total = {index.ntotal}   -  {datetime.datetime.now()}")

# --- Example usage ---
if __name__ == "__main__":
    index_path = "../Data/faiss_index.bin"
    index = init_faiss(index_path)

    df = pd.read_csv("/Data/dataset.csv")
    texts = df["input"].dropna().astype(str).tolist()

    offset = 64
    start = 0

    while start <= 100_000:
        add_sentences_to_index(texts[start:start + offset], index, index_path)
        time.sleep(2.0)
        start += offset

















