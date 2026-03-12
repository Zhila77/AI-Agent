import numpy as np
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from pydantic import BaseModel
import bm25s

# -----------------------
# Model
# -----------------------
model = SentenceTransformer("BAAI/bge-small-en")

# -----------------------
# Documents
# -----------------------
documents = [
    "Artificial intelligence is transforming industries",
    "Machine learning is part of artificial intelligence",
    "Cats are domestic animals",
    "Deep learning models require large datasets"
]

# -----------------------
# BM25 Setup
# -----------------------
tokenized_docs = [doc.lower().split() for doc in documents]

bm25 = bm25s.BM25()
bm25.index(tokenized_docs)

# -----------------------
# Embedding Setup
# -----------------------
def vectorize(text):
    return model.encode(text, normalize_embeddings=True)

doc_embeddings = np.array([vectorize(doc) for doc in documents])

# -----------------------
# Hybrid Retrieve
# -----------------------
def retrieve(query):

    # ----- BM25 retrieval -----
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)

    # ----- Embedding retrieval -----
    query_vec = vectorize(query)
    dense_scores = doc_embeddings @ query_vec

    # ----- Combine scores -----
    final_scores = 0.5 * bm25_scores + 0.5 * dense_scores

    idx = np.argmax(final_scores)

    return documents[idx]


# -----------------------
# FastAPI
# -----------------------
app = FastAPI()

class Query(BaseModel):
    text: str

@app.post("/search")
def search(query: Query):

    result = retrieve(query.text)

    return {
        "query": query.text,
        "result": result
    }