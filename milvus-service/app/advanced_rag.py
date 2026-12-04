
import re
from time import perf_counter

from app.config import (
    RETRIEVAL_TOP_K,
    FINAL_TOP_K,
    ENABLE_RERANKING,
    ENABLE_QUERY_REWRITING
)

from app.hybrid_retrieval import hybrid_search
from app.query_processing import rewrite_query
from app.retrieval import retrieve_documents
from app.reranking import rerank_documents
from app.context_processing import deduplicate_documents
from app.prompts import build_messages
from app.llm import generate_answer


def ask_advanced(
    query: str,
    conversation_history: str = "",
    retrieval_top_k: int = RETRIEVAL_TOP_K,
    final_top_k: int = FINAL_TOP_K,
    enable_reranking: bool = ENABLE_RERANKING,
    enable_rewriting: bool = ENABLE_QUERY_REWRITING
) -> dict:

  if not 1 <= final_top_k <= retrieval_top_k:
    raise ValueError("Invalid Top-K configuration")

  started_at = perf_counter()

  latency = {}

  # 1. Query processing
  step_started = perf_counter()

  search_query = (
    rewrite_query(query, conversation_history)
    if enable_rewriting
    else query
  )

  latency["query_processing_ms"] = round(
    (perf_counter() - step_started) * 1000, 2
  )

  # 2. Candidate retrieval
  step_started = perf_counter()

  candidates = hybrid_search(
    query=search_query,
    top_k=retrieval_top_k
  )

  latency["retrieval_ms"] = round(
    (perf_counter() - step_started) * 1000, 2
  )

  # 3. Deduplication
  unique_documents = deduplicate_documents(
    candidates
  )

  # 4. Reranking
  step_started = perf_counter()

  if enable_reranking:

    documents = rerank_documents(
      query=search_query,
      documents=unique_documents,
      top_k=final_top_k
    )

  else:

    documents = unique_documents[:final_top_k]

  latency["reranking_ms"] = round(
    (perf_counter() - step_started) * 1000, 2
  )

  retrieval_stats = {
    "retrieved": len(candidates),
    "after_deduplication": len(unique_documents),
    "final_context": len(documents),
    "reranking_enabled": enable_reranking
  }

  # 5. Handle empty context
  if not documents:

      latency["generation_ms"] = 0

      latency["total_ms"] = round(
          (perf_counter() - started_at) * 1000, 2
      )

      return {
          "query": query,
          "search_query": search_query,
          "answer": "Not enough information in the knowledge base.",
          "sources": [],
          "retrieval": retrieval_stats,
          "latency": latency
      }

  # 6. Build augmented prompt
  messages = build_messages(
      query=query,
      documents=documents
  )

  # 7. Generation
  step_started = perf_counter()

  result = generate_answer(messages)

  latency["generation_ms"] = round(
      (perf_counter() - step_started) * 1000, 2
  )

  # 8. Citation validation
  cited_ids = {
    int(value)
    for value in re.findall(
        r"\[(\d+)\]",
        result["answer"]
    )
  }
  print("cited_ids", cited_ids)

  valid_ids = set(
      range(1, len(documents) + 1)
  )
  print("valid_ids", valid_ids)
  print("documents", documents)

  sources = [
    {
      "citation_id": index,
      **document
    }
    for index, document in enumerate(
      documents,
      start=1
    )
    if index in cited_ids
  ]

  latency["total_ms"] = round(
    (perf_counter() - started_at) * 1000, 2
  )

  return {
    "query": query,
    "search_query": search_query,
    "answer": result["answer"],
    "sources": sources,
    "invalid_citations": sorted(
      cited_ids - valid_ids
    ),
    "retrieval": retrieval_stats,
    "usage": result["usage"],
    "latency": latency,
    "candidate_documents": candidates,
    "retrieved_documents": documents
  }
