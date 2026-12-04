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

RAG_COLLECTION = os.getenv(
    "RAG_COLLECTION",
    "document_chunks"
)

RAG_TOP_K = int(
    os.getenv("RAG_TOP_K", "5")
)

RAG_MIN_SCORE = float(
    os.getenv("RAG_MIN_SCORE", "0.3")
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL")
EVALUATOR_MODEL = os.getenv("EVALUATOR_MODEL")
EVALUATOR_EMBEDDING_MODEL = os.getenv("EVALUATOR_EMBEDDING_MODEL")

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-4.1-mini"
)

RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

RERANK_BATCH_SIZE = int(
    os.getenv("RERANK_BATCH_SIZE", "16")
)

RERANK_MAX_LENGTH = int(
    os.getenv("RERANK_MAX_LENGTH", "512")
)

RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "20")
)

FINAL_TOP_K = int(
    os.getenv("FINAL_TOP_K", "5")
)

ENABLE_RERANKING = bool(
    os.getenv("ENABLE_RERANKING", "true")
)

ENABLE_QUERY_REWRITING = bool(
    os.getenv("ENABLE_QUERY_REWRITING", "true")
)
