
from uuid import uuid4
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.embedding import generate_embedding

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
    yield
    client.close()


app = FastAPI(
    title="Vector Search Service",
    version="1.0.0",
    lifespan=lifespan
)


class DocumentRequest(BaseModel):
    content: str = Field(min_length=1, max_length=16000)
    category: str = Field(min_length=1, max_length=25)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    category: str | None = None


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


