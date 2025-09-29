# toy_rag.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

print("Step 1: Load embedding model (small + fast)")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Step 2: Example knowledge base (tiny corpus)")
documents = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "EliseAI builds conversational AI products.",
    "Docker lets you package applications into containers.",
    "Python is a popular programming language for machine learning."
]

print("Step 3: Embed documents")
doc_embeddings = model.encode(documents, convert_to_numpy=True)

print("Step 4: Create FAISS index")
dim = doc_embeddings.shape[1]  # embedding dimensions
index = faiss.IndexFlatL2(dim)
index.add(doc_embeddings)

print("Step 5: Query")
query = "What is the capital of France?"
query_embedding = model.encode([query], convert_to_numpy=True)

print("Step 6: Retrieve top-k docs")
k = 2
distances, indices = index.search(query_embedding, k)

print(f"\n🔍 Query: {query}")
print("📄 Retrieved docs:")
for i, idx in enumerate(indices[0]):
    print(f"  {i+1}. {documents[idx]} (score: {distances[0][i]:.4f})")

# Step 7: Mock "LLM answer"
retrieved_context = " ".join(documents[idx] for idx in indices[0])
print("\n🤖 Mock LLM Answer:")
print(f"Based on my knowledge: {retrieved_context}")
