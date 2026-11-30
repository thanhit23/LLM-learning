from app.ingestion import ingest_document

result = ingest_document(
    file_path="documents/backend-guide.md",
    chunk_size=100,
    chunk_overlap=20
)

print(result)

