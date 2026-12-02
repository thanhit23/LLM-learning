
from pymilvus import AnnSearchRequest, RRFRanker

from app.database import client
from app.embedding import generate_embedding


def hybrid_search(
    query: str,
    top_k: int = 20
) -> list[dict]:

    query_vector = generate_embedding(query)

    dense_request = AnnSearchRequest(
        data=[query_vector],
        anns_field="embedding",
        param={
            "metric_type": "COSINE",
            "params": {
                "ef": max(64, top_k)
            }
        },
        limit=top_k
    )

    sparse_request = AnnSearchRequest(
        data=[query],
        anns_field="sparse_embedding",
        param={
            "metric_type": "BM25",
            "params": {}
        },
        limit=top_k
    )

    results = client.hybrid_search(
        collection_name="hybrid_document_chunks",
        reqs=[
            dense_request,
            sparse_request
        ],
        ranker=RRFRanker(k=60),
        limit=top_k,
        output_fields=[
            "content",
            "source",
            "document_id",
            "chunk_index"
        ]
    )

    documents = []

    for hit in results[0]:

        entity = hit["entity"]

        documents.append({
            "chunk_id": hit["id"],
            "content": entity["content"],
            "source": entity["source"],
            "document_id": entity["document_id"],
            "chunk_index": entity["chunk_index"],
            "fusion_score": float(hit["distance"])
        })

    return documents
