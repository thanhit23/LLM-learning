
from uuid import uuid4
from pathlib import Path

from pymilvus import MilvusClient, DataType

from app.database import client
from app.embedding import generate_embeddings, model
from app.chunking import chunk_document, count_tokens


COLLECTION = "document_chunks"


def initialize_chunk_collection():

    if client.has_collection(COLLECTION):
        client.load_collection(COLLECTION)
        return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        "id",
        DataType.VARCHAR,
        is_primary=True,
        max_length=100
    )

    schema.add_field(
        "document_id",
        DataType.VARCHAR,
        max_length=64
    )

    schema.add_field(
        "chunk_index",
        DataType.INT64
    )

    schema.add_field(
        "content",
        DataType.VARCHAR,
        max_length=65535
    )

    schema.add_field(
        "source",
        DataType.VARCHAR,
        max_length=1024
    )

    schema.add_field(
        "token_count",
        DataType.INT64
    )

    schema.add_field(
        "embedding",
        DataType.FLOAT_VECTOR,
        dim=model.get_sentence_embedding_dimension()
    )

    indexes = client.prepare_index_params()

    indexes.add_index(
        field_name="embedding",
        index_type="HNSW",
        metric_type="COSINE",
        params={
            "M": 16,
            "efConstruction": 200
        }
    )

    client.create_collection(
        collection_name=COLLECTION,
        schema=schema,
        index_params=indexes,
        consistency_level="Strong"
    )

    client.load_collection(COLLECTION)


def ingest_document(
    file_path: str,
    chunk_size: int = 200,
    chunk_overlap: int = 30
):

    initialize_chunk_collection()

    path = Path(file_path)
    text = path.read_text(encoding="utf-8")

    document_id = str(uuid4())

    chunks = chunk_document(
        text=text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:
        raise ValueError("Document is empty")

    embeddings = generate_embeddings(chunks)

    entities = [
        {
            "id": f"{document_id}_{i}",
            "document_id": document_id,
            "chunk_index": i,
            "content": chunk,
            "source": path.name,
            "token_count": count_tokens(chunk),
            "embedding": embeddings[i]
        }
        for i, chunk in enumerate(chunks)
    ]

    client.upsert(
        collection_name=COLLECTION,
        data=entities
    )

    return {
        "document_id": document_id,
        "source": path.name,
        "total_chunks": len(chunks)
    }

