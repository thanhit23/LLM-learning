import json

from app.advanced_rag import ask_advanced
from app.database import client
from app.ingestion import initialize_chunk_collection

try:
  initialize_chunk_collection()

  result = ask_advanced(
    query="How can I prevent JWT token theft?",
    retrieval_top_k=20,
    final_top_k=5,
    enable_reranking=True,
    enable_rewriting=False
  )

  print(
    json.dumps(
      result,
      indent=2,
      ensure_ascii=False
    )
  )

finally:

  client.close()