
from pymilvus import (
    MilvusClient,
    DataType,
    Function,
    FunctionType
)

from app.database import client
from app.embedding import generate_embedding

COLLECTION_NAME = "hybrid_document_chunks"

def initialize_hybrid_collection():

    if client.has_collection(COLLECTION_NAME):
        client.load_collection(COLLECTION_NAME)
        return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True
    )

    schema.add_field(
        field_name="content",
        datatype=DataType.VARCHAR,
        max_length=65535,
        enable_analyzer=True
    )

    schema.add_field(
        field_name="embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=384
    )

    schema.add_field(
        field_name="sparse_embedding",
        datatype=DataType.SPARSE_FLOAT_VECTOR
    )

    schema.add_field(
        field_name="source",
        datatype=DataType.VARCHAR,
        max_length=1024
    )

    schema.add_field(
        field_name="document_id",
        datatype=DataType.VARCHAR,
        max_length=128
    )

    schema.add_field(
        field_name="chunk_index",
        datatype=DataType.INT64
    )

    schema.add_function(
        Function(
            name="content_bm25",
            input_field_names=["content"],
            output_field_names=["sparse_embedding"],
            function_type=FunctionType.BM25
        )
    )

    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="embedding",
        index_type="HNSW",
        metric_type="COSINE",
        params={
            "M": 16,
            "efConstruction": 200
        }
    )

    index_params.add_index(
        field_name="sparse_embedding",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25"
    )

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )

    client.load_collection(COLLECTION_NAME)

    print(f"Created collection: {COLLECTION_NAME}")

def ingest_sample_documents():

    documents = [
        "JWT consists of a header, payload and signature.",

        "JWT tokens can be generated using a signing library.",

        "HttpOnly cookies prevent JavaScript from reading stored tokens.",

        "Prevent XSS attacks using output encoding and Content Security Policy.",

        "Short-lived access tokens reduce the impact of token theft.",

        "Refresh token rotation helps limit token reuse.",

        "PostgreSQL supports database transactions."
    ]

    data = [
        {
            "id": index,
            "content": content,
            "embedding": generate_embedding(content),
            "source": "security-guide.md",
            "document_id": "sample_001",
            "chunk_index": index
        }
        for index, content in enumerate(
            documents,
            start=1
        )
    ]

    client.upsert(
        collection_name=COLLECTION_NAME,
        data=data
    )

    client.flush(
        collection_name=COLLECTION_NAME
    )

    print(f"Ingested {len(data)} documents")
