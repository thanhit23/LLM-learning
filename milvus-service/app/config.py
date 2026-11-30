import os 
from dotenv import load_dotenv

load_dotenv()

MILVUS_URI = os.getenv(
    "MILVUS_URI",
    "http://localhost:19530"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "knowledge_base"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

EMBEDDING_DIMENSION = int(
    os.getenv("EMBEDDING_DIMENSION", "384")
)

