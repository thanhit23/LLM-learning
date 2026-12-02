
import hashlib


def deduplicate_documents(
  documents: list[dict]
) -> list[dict]:

  seen = set()
  unique_documents = []
  
  for document in documents:
    normalized_content = " ".join(
      document["content"].split()
    )

    content_hash = hashlib.sha256(
      normalized_content.encode("utf-8")
    ).hexdigest()

    if content_hash in seen:
      continue

    seen.add(content_hash)

    unique_documents.append(document)

  return unique_documents
