from uuid import uuid4
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.embedding import generate_embedding
from app.advanced_rag import ask_advanced
from app.rag import ask
from app.ingestion import initialize_chunk_collection
from agents.simple_agent import run_agent

from app.database import (
    client,
    initialize_database,
    insert_document,
    search_documents,
    delete_document
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    initialize_chunk_collection()
    try:
        yield
    finally:
        client.close()


app = FastAPI(
    title="Vector Search Service",
    version="1.0.0",
    lifespan=lifespan
)

class SimpleAgentRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)

class AdvancedChatRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=4000
    )

    retrieval_top_k: int = Field(
        default=20,
        ge=1,
        le=100
    )

    final_top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    enable_reranking: bool = True

    enable_rewriting: bool = False

    conversation_history: str = Field(
        default="",
        max_length=12000
    )

class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.3, ge=0, le=1)

class DocumentRequest(BaseModel):
    content: str = Field(min_length=1, max_length=16000)
    category: str = Field(min_length=1, max_length=25)

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    category: str | None = None

@app.post("/simple-agent")
def simple_agent(request: SimpleAgentRequest):

    response = run_agent(
        user_goal=request.query,
    )

    return response

@app.post("/chat/advanced")
def advanced_chat(request: AdvancedChatRequest):

    if request.final_top_k > request.retrieval_top_k:
        raise HTTPException(
            status_code=422,
            detail=(
                "final_top_k must not exceed "
                "retrieval_top_k"
            )
        )

    return ask_advanced(
        **request.model_dump()
    )

@app.post("/chat")
def chat(request: ChatRequest):
    response = ask(
        query=request.query,
        top_k=request.top_k,
        min_score=request.min_score
    )

    return response

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "collections": client.list_collections()
    }


@app.post("/documents")
def create_document(request: DocumentRequest):
    document_id = str(uuid4())

    vector = generate_embedding(
        request.content
    )

    insert_document({
        "id": document_id,
        "content": request.content,
        "category": request.category,
        "embedding": vector
    })

    return {
        "id": document_id,
        "message": "Document inserted"
    }


@app.post("/search")
def search(request: SearchRequest):
    vector = generate_embedding(
        request.query
    )

    results = search_documents(
        vector=vector,
        top_k=request.top_k,
        category=request.category
    )

    documents = [
        {
            "id": hit["id"],
            "content": hit["entity"]["content"],
            "category": hit["entity"]["category"],
            "score": hit["distance"]
        }
        for hit in results[0]
    ]

    return {
        "query": request.query,
        "results": documents
    }


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    delete_document(document_id)

    return {
        "message": "Delete request completed"
    }


