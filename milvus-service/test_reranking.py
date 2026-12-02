
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

query = "How can I prevent JWT tokens from being stolen?"

documents = [
    "JWT consists of a header, payload and signature.",

    "JWT tokens can be generated using a signing library.",

    "HttpOnly cookies prevent JavaScript from reading stored tokens.",

    "Prevent XSS attacks using output encoding and Content Security Policy.",

    "PostgreSQL supports database transactions."
]

pairs = [
    (query, document)
    for document in documents
]

scores = model.predict(pairs)

results = sorted(
    zip(documents, scores),
    key=lambda item: float(item[1]),
    reverse=True
)

for index, (document, score) in enumerate(
    results,
    start=1
):
    print(f"Rank: {index}")
    print(f"Score: {float(score):.4f}")
    print(f"Document: {document}")
    print("-" * 50)
