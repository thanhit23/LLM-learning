from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

model = SentenceTransformer(EMBEDDING_MODEL)


def generate_embedding(text: str) -> list[float]:
    vector = model.encode(
        text,
        normalize_embeddings=True
    )

    return vector.tolist()


def generate_embeddings(
    texts: list[str]
) -> list[list[float]]:

    vectors = model.encode(
        texts,
        normalize_embeddings=True
    )

    return vectors.tolist()

