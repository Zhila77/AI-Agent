import os 
import openai 
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np 


load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=API_KEY)

documents = [
    "Transformers are deep learning models used in NLP.",
    "RAG combines retrieval with generation.",
    "FAISS is a library for efficient similarity search."
]

model_embedding = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = model_embedding.encode(documents)
dimension = doc_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
# print(type(doc_embeddings))
index.add(np.array(doc_embeddings))

query = "What is RAG?"
query_embedding = model_embedding.encode([query])
k=2

distances, indices = index.search(query_embedding, k)
retrieved_docs = [documents[i] for i in indices[0]]

# print(retrieved_docs)

context = "\n".join(retrieved_docs)
prompt = f"""Answer the question using the context.
Question: {query}
Context: {context}
"""

response = client.responses.create(
    model = "gpt-4.1-mini",
    input=prompt
)

print(response.output_text)





