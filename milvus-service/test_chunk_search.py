from app.database import client
from app.embedding import generate_embedding
from app.ingestion import initialize_chunk_collection

initialize_chunk_collection()

query = "How does JWT authentication work?"

query_vector = generate_embedding(query)

results = client.search(
    collection_name="document_chunks",
    data=[query_vector],
    anns_field="embedding",
    limit=3,
    output_fields=[
        "content",
        "source",
        "document_id",
        "chunk_index",
        "token_count"
    ],
    search_params={
        "metric_type": "COSINE",
        "params": {
            "ef": 64
        }
    }
)

for hit in results[0]:
    entity = hit["entity"]

    print("Source:", entity["source"])
    print("Chunk:", entity["chunk_index"])
    print("Score:", hit["distance"])
    print("Content:", entity["content"])
    print("-" * 50)

client.close()

