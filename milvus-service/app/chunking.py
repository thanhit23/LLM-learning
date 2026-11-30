
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.embedding import model


def count_tokens(text: str) -> int:
    return len(
        model.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False
        )
    )


def chunk_document(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 30
) -> list[str]:

    special_tokens = (
        model.tokenizer.num_special_tokens_to_add(
            pair=False
        )
    )

    max_tokens = (
        model.max_seq_length - special_tokens
    )

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    if chunk_size > max_tokens:
        raise ValueError(
            f"Chunk size exceeds model limit: {max_tokens}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_text(text)

    if any(count_tokens(c) > max_tokens for c in chunks):
        raise ValueError("A chunk exceeds the model limit")

    return chunks

