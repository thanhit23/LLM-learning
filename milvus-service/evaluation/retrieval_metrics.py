
import math


def precision_at_k(
    retrieved_ids: list,
    relevant_ids: list,
    k: int
) -> float:

    if k < 1:
        raise ValueError("k must be positive")

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(retrieved & relevant) / k


def recall_at_k(
    retrieved_ids: list,
    relevant_ids: list,
    k: int
) -> float | None:

    relevant = set(relevant_ids)

    if not relevant:
        return None

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(
    retrieved_ids: list,
    relevant_ids: list,
    k: int
) -> float:

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_ids: list,
    relevant_ids: list,
    k: int
) -> float:

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return float(bool(retrieved & relevant))


def ndcg_at_k(
    retrieved_ids: list,
    relevant_ids: list,
    k: int
) -> float | None:

    relevant = set(relevant_ids)

    if not relevant:
        return None

    seen = set()
    dcg = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):
        if chunk_id in relevant and chunk_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)

        seen.add(chunk_id)

    ideal_count = min(k, len(relevant))

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg


def evaluate_retrieval(
    retrieved_ids: list,
    relevant_ids: list,
    k: int = 5
) -> dict:

    if not relevant_ids:
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "reciprocal_rank": None,
            "hit": None,
            "ndcg": None
        }

    precision = precision_at_k(
        retrieved_ids, relevant_ids, k
    )

    recall = recall_at_k(
        retrieved_ids, relevant_ids, k
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reciprocal_rank": reciprocal_rank(
            retrieved_ids, relevant_ids, k
        ),
        "hit": hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "ndcg": ndcg_at_k(
            retrieved_ids, relevant_ids, k
        )
    }
