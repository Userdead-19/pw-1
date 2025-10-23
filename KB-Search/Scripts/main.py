import faiss
from sentence_transformers import SentenceTransformer
import pandas as pd

# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_index(index_path="faiss_index.bin"):
    """Load a persisted FAISS index from disk."""
    index = faiss.read_index(index_path)
    print(f"Loaded index with {index.ntotal} vectors")
    return index

def query_index(query: str, index, k=5):
    """Embed query, search FAISS, return top-k indices and distances."""
    emb = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(emb, k)
    return indices[0], distances[0]

# Example usage
if __name__ == "__main__":
    index = load_index("../Data/faiss_index.bin")
    ids, dists = query_index("I feeling dizzy, I am 23 year old male.", index, k=3)
    print("Top indices:", ids)
    print("Distances:", dists)

    df = pd.read_csv("../Data/dataset.csv")
    answers = list(df['output'])

    for i in ids:
        print(answers[int(i)])

