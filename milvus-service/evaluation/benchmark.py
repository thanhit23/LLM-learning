
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import requests

from evaluation.retrieval_metrics import (
    evaluate_retrieval
)


BASE_URL = "http://localhost:8000"

ROOT = Path(__file__).resolve().parent

REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

CONFIGURATIONS = [
    {
        "name": "basic_rag",
        "endpoint": "/chat",
        "options": {
            "top_k": 5
        }
    },
    {
        "name": "advanced_rag",
        "endpoint": "/chat/advanced",
        "options": {
            "retrieval_top_k": 20,
            "final_top_k": 5,
            "enable_reranking": True,
            "enable_rewriting": False
        }
    }
]


def load_dataset():

    with open(
        ROOT / "dataset.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def extract_ids(documents):

    ids = []

    for document in documents:

        chunk_id = document.get(
            "chunk_id",
            document.get("id")
        )

        if chunk_id is None:
            raise ValueError("Missing chunk ID")

        ids.append(str(chunk_id))

    return ids


def evaluate_case(
    session,
    case,
    config
):

    started_at = perf_counter()

    response = session.post(
        BASE_URL + config["endpoint"],
        json={
            "query": case["question"],
            **config["options"]
        },
        timeout=120
    )

    latency_ms = (
        perf_counter() - started_at
    ) * 1000

    response.raise_for_status()

    result = response.json()

    documents = result["retrieved_documents"]

    candidates = result["candidate_documents"]

    relevant_ids = [
        str(chunk_id)
        for chunk_id in case["relevant_chunk_ids"]
    ]

    metrics = evaluate_retrieval(
        retrieved_ids=extract_ids(documents),
        relevant_ids=relevant_ids,
        k=5
    )

    candidate_metrics = evaluate_retrieval(
        retrieved_ids=extract_ids(candidates),
        relevant_ids=relevant_ids,
        k=20
    )

    usage = result.get("usage") or {}

    return {
        "system": config["name"],
        "question_id": case["id"],
        "question": case["question"],
        "category": case["category"],
        "answerable": case["answerable"],
        "reference_answer": case["reference_answer"],
        "answer": result["answer"],
        "retrieved_contexts": [
            document["content"]
            for document in documents
        ],
        "retrieved_ids": extract_ids(documents),
        "candidate_recall": candidate_metrics["recall"],
        "latency_ms": latency_ms,
        "input_tokens": usage.get(
            "input_tokens",
            usage.get("prompt_tokens")
        ),
        "output_tokens": usage.get(
            "output_tokens",
            usage.get("completion_tokens")
        ),
        "error": None,
        **metrics
    }


def run_benchmark():

    dataset = load_dataset()

    results = []

    with requests.Session() as session:

        for config in CONFIGURATIONS:

            print(f"\nTesting {config['name']}")

            for case in dataset:

                try:

                    result = evaluate_case(
                        session,
                        case,
                        config
                    )

                    results.append(result)

                    print(
                        case["id"],
                        f"{result['latency_ms']:.2f} ms",
                        "SUCCESS"
                    )

                except Exception as error:

                    results.append({
                        "system": config["name"],
                        "question_id": case["id"],
                        "answerable": case["answerable"],
                        "error": str(error)
                    })

                    print(case["id"], "FAILED", error)

    return results


def build_summary(results):

    df = pd.DataFrame(results)

    summary = []

    for system, group in df.groupby("system"):

        successful = group[
            group["error"].isna()
        ]

        answerable = successful[
            successful["answerable"] == True
        ]

        row = {
            "system": system,
            "total_requests": len(group),
            "success_rate": len(successful) / len(group)
        }

        if not successful.empty:

            latency = successful["latency_ms"]

            row.update({
                "mean_latency_ms": latency.mean(),
                "p50_latency_ms": np.percentile(latency, 50),
                "p95_latency_ms": np.percentile(latency, 95),
                "p99_latency_ms": np.percentile(latency, 99)
            })

        if not answerable.empty:

            row.update({
                "precision_at_5": answerable["precision"].mean(),
                "recall_at_5": answerable["recall"].mean(),
                "candidate_recall_at_20": answerable["candidate_recall"].mean(),
                "mrr_at_5": answerable["reciprocal_rank"].mean(),
                "hit_rate_at_5": answerable["hit"].mean(),
                "ndcg_at_5": answerable["ndcg"].mean()
            })

        summary.append(row)

    return pd.DataFrame(summary)


if __name__ == "__main__":

    results = run_benchmark()

    with open(
        REPORT_DIR / "results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    summary = build_summary(results)

    summary.to_csv(
        REPORT_DIR / "summary.csv",
        index=False
    )

    print("\nBENCHMARK SUMMARY\n")

    print(summary.to_string(index=False))
