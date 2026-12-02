import json

from app.rag import ask
from app.database import client
from app.ingestion import initialize_chunk_collection

try:
  initialize_chunk_collection()

  result = ask(
    query="What are the three parts of a JWT?",
    top_k=3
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