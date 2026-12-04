import re
from time import perf_counter

from app.retrieval import retrieve_documents
from app.prompts import build_messages
from app.llm import generate_answer

from app.config import (
  RAG_TOP_K,
  RAG_MIN_SCORE
)

def ask(
  query: str,
  top_k: int = RAG_TOP_K,
  min_score: float = RAG_MIN_SCORE,
) -> dict:

  started_at = perf_counter()

  # 1. Retrieval
  retrieval_started = perf_counter()

  documents = retrieve_documents(
    query=query,
    top_k=top_k,
    min_score=min_score,
  )

  retrieval_time = perf_counter() - retrieval_started

  # 2. Handle missing context
  if not documents:
    return {
      "query": query,
      "answer": ("I do not have enough information in the knowledge base."),
      "sources": [],
      "usage": None,
      "latency": {
        "retrieval_ms": round(retrieval_time * 1000, 2),
        "generation_ms": 0,
        "total_ms": round((perf_counter() - started_at) * 1000, 2),
      },
    }
  
  # 3. Context Augmentation

  messages = build_messages(
    query=query,
    documents=documents,
  )
  print("messages: ", messages)

  # 4. LLM Generation
  generation_started = perf_counter()

  result = generate_answer(messages)

  generation_time = perf_counter() - generation_started

  # 5. Validate citation IDs
  cited_ids = {
    int(value)
    for value in re.findall(
      r'\[(\d+)\]', result['answer']
    )
  }

  valid_ids = set(
    range(1, len(documents) + 1)
  )

  sources = [
    {
      "citation_id": index,
      **document,
    }
    for index, document in enumerate(
      documents,
      start=1
    )
    if index in cited_ids
  ]

  return {
    "query": query,
    "answer": result["answer"],
    "sources": sources,
    "invalid_citations": sorted(
      cited_ids - valid_ids
    ),
    "model": result["model"],
    "usage": result["usage"],
    "latency": {
      "retrieval_ms": round(
        retrieval_time * 1000, 2
      ),
      "generation_ms": round(
        generation_time * 1000, 2
      ),
      "total_ms": round(
        (perf_counter() - started_at) * 1000,
        2
      )
    },
    "candidate_documents": documents,
    "retrieved_documents": documents
  }
