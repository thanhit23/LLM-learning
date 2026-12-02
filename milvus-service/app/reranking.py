
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import (
    RERANK_MODEL,
    RERANK_BATCH_SIZE,
    RERANK_MAX_LENGTH,
    FINAL_TOP_K
)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:

    return CrossEncoder(
        RERANK_MODEL,
        max_length=RERANK_MAX_LENGTH
    )


def rerank_documents(
    query: str,
    documents: list[dict],
    top_k: int = FINAL_TOP_K
) -> list[dict]:

    if not documents:
        return []

    if top_k < 1:
        raise ValueError("top_k must be positive")

    model = get_reranker()

    pairs = [
        (query, document["content"])
        for document in documents
    ]

    scores = model.predict(
        pairs,
        batch_size=RERANK_BATCH_SIZE,
        show_progress_bar=False
    )

    ranked_documents = [
        {
            **document,
            "rerank_score": float(score),
            "retrieval_rank": index
        }
        for index, (document, score) in enumerate(
            zip(documents, scores),
            start=1
        )
    ]

    ranked_documents.sort(
        key=lambda document: document["rerank_score"],
        reverse=True
    )

    return [
        {
            **document,
            "rerank_rank": index
        }
        for index, document in enumerate(
            ranked_documents[:top_k],
            start=1
        )
    ]
