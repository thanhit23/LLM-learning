
from app.database import client
from app.embedding import generate_embedding

from app.config import (
    RAG_COLLECTION,
    RAG_TOP_K,
    RAG_MIN_SCORE
)


def retrieve_documents(
    query: str,
    top_k: int = RAG_TOP_K,
    min_score: float = RAG_MIN_SCORE
) -> list[dict]:

    query_vector = generate_embedding(query)

    results = client.search(
        collection_name=RAG_COLLECTION,
        data=[query_vector],
        anns_field="embedding",
        limit=top_k,
        output_fields=[
            "content",
            "source",
            "document_id",
            "chunk_index"
        ],
        search_params={
            "metric_type": "COSINE",
            "params": {
                "ef": max(64, top_k)
            }
        }
    )

    documents = []

    for hit in results[0]:

        score = float(hit["distance"])

        if score < min_score:
            continue

        entity = hit["entity"]

        documents.append({
            "chunk_id": hit["id"],
            "content": entity["content"],
            "source": entity["source"],
            "document_id": entity["document_id"],
            "chunk_index": entity["chunk_index"],
            "score": score
        })

    return documents
