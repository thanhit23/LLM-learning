
from pymilvus import MilvusClient

client = MilvusClient(
    uri="http://localhost:19530"
)

collection_name = "test_vectors"

if not client.has_collection(collection_name):
    client.create_collection(
        collection_name=collection_name,
        dimension=3,
        metric_type="COSINE",
        consistency_level="Strong"
    )

data = [
    {
        "id": 1,
        "vector": [0.9, 0.1, 0.2],
        "text": "Python Programming"
    },
    {
        "id": 2,
        "vector": [0.8, 0.2, 0.1],
        "text": "JavaScript Programming"
    },
    {
        "id": 3,
        "vector": [0.1, 0.9, 0.2],
        "text": "Cooking Food"
    }
]

client.upsert(
    collection_name=collection_name,
    data=data
)

results = client.search(
    collection_name=collection_name,
    data=[[0.9, 0.15, 0.1]],
    limit=3,
    output_fields=["text"]
)

for hit in results[0]:
    print(
        hit["entity"]["text"],
        hit["distance"]
    )

client.close()

