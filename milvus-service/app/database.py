
from pymilvus import MilvusClient, DataType

from app.config import (
    MILVUS_URI,
    COLLECTION_NAME,
    EMBEDDING_DIMENSION
)

client = MilvusClient(uri=MILVUS_URI)


def initialize_database():
    if client.has_collection(COLLECTION_NAME):
        client.load_collection(COLLECTION_NAME)
        return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=64
    )

    schema.add_field(
        field_name="content",
        datatype=DataType.VARCHAR,
        max_length=65535
    )

    schema.add_field(
        field_name="category",
        datatype=DataType.VARCHAR,
        max_length=100
    )

    schema.add_field(
        field_name="embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIMENSION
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

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong"
    )

    client.load_collection(COLLECTION_NAME)

    print("Milvus collection initialized!")


def insert_document(data: dict):
    return client.insert(
        collection_name=COLLECTION_NAME,
        data=[data]
    )


def search_documents(
    vector: list[float],
    top_k: int = 5,
    category: str | None = None
):
    options = {}

    if category is not None:
        options["filter"] = "category == {category}"

        options["filter_params"] = {
            "category": category
        }

    return client.search(
        collection_name=COLLECTION_NAME,
        data=[vector],
        anns_field="embedding",
        limit=top_k,
        output_fields=["content", "category"],
        search_params={
            "metric_type": "COSINE",
            "params": {
                "ef": max(64, top_k)
            }
        },
        **options
    )


def delete_document(document_id: str):
    return client.delete(
        collection_name=COLLECTION_NAME,
        ids=[document_id]
    )
