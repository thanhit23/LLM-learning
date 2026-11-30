
# pyrefly: ignore[missing-import]
from pymilvus import MilvusClient
# pyrefly: ignore[missing-import]
from sentence_transformers import SentenceTransformer

# 1. Connect to Milvus
client = MilvusClient(uri="http://localhost:19530")

# 2. Load Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")

collection_name = "documents"

# 3. Create Collection
if not client.has_collection(collection_name):
    client.create_collection(
        collection_name=collection_name,
        dimension=384,
        metric_type="COSINE",
        auto_id=False,
        enable_dynamic_field=True
    )

# 4. Prepare Documents
documents = [
    "Python programming tutorial",
    "JWT authentication for backend",
    "How to secure REST API endpoints",
    "How to cook chicken",
    "How to take care of cats" 
]

# 5. Generate Embeddings
vectors = model.encode(
    documents,
    normalize_embeddings=True
)

# 6. Prepare Entities
data = [
    {
        "id": i,
        "vector": vectors[i].tolist(),
        "text": documents[i]
    }
    for i in range(len(documents))
]

# 7. Upsert into Milvus
client.upsert(
    collection_name=collection_name,
    data=data
)

# 8. Generate Query Embedding
query = "How can I protect my API?"

query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

print("Generated Query Embedding: ", query_vector)

# 9. Semantic Search
results = client.search(
    collection_name=collection_name,
    data=[query_vector],
    limit=3,
    output_fields=["text"]
)

# 10. Display Results
print(f"\nQuery: {query}\n")

for hit in results[0]:
    print("Text:", hit["entity"]["text"])
    print("Score:", hit["distance"])
    print("--------------------")

client.close()
