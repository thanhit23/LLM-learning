
from app.llm import generate_answer


REWRITE_PROMPT = """
You are a search query optimization assistant.

Rewrite the user's question into a clear,
standalone search query.

Rules:
- Preserve the original intent.
- Preserve technical terms and exact identifiers.
- Resolve references using conversation history.
- Do not answer the question.
- Do not invent missing information.
- Keep the original language.
- Return only the rewritten query.
""".strip()


def rewrite_query(
  query: str,
  conversation_history: str = ""
) -> str:

  messages = [
    {
      "role": "system",
      "content": REWRITE_PROMPT
    },
    {
      "role": "user",
      "content": (
        f"Conversation history:\n"
        f"{conversation_history}\n\n"
        f"Question:\n{query}"
      )
    }
  ]

  result = generate_answer(messages)

  rewritten_query = result["answer"].strip()

  return rewritten_query or query
