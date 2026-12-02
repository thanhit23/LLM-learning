from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
    LLM_MODEL
)

def generate_answer(message: list[dict]) -> dict:

  if not OPENAI_API_KEY:
    raise RuntimeError(
      "OPENAI_API_KEY is not configured"
    )

  with OpenAI(
    api_key=OPENAI_API_KEY,
    timeout=30.0,
    max_retries=2
  ) as client:
    response = client.chat.completions.create(
      model=LLM_MODEL,
      messages=message,
      temperature=0.1,
      max_completion_tokens=1024
    )
  
  answer = (response.choices[0].message.content or "")

  usage = response.usage

  return {
    "answer": answer,
    "model": response.model,
    "usage": {
      "input_tokens": (
        usage.prompt_tokens if usage else 0
      ),
      "output_tokens": (
        usage.completion_tokens if usage else 0
      ),
      "total_tokens": (
        usage.total_tokens if usage else 0
      )
    }
  }
