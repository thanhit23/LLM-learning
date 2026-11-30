from pymilvus import MilvusClient

client = MilvusClient(
    uri="http://localhost:19530"
)

try:
    print("Connected to Milvus successfully!")
    print("Collections:", client.list_collections())
finally:
    client.close()

