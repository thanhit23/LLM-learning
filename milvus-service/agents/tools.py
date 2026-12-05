def get_leave_balance() -> dict:
  return {
    "remaining_days": 8
  }

def search_documents(query: str) -> dict:
  return {
    "query": query,
    "content": (
      "Employees have 12 annual leave days. "
      "Leave of 3 or more days requires "
      "manager approval."
    )
  }

def build_search_tool(retrieval_service):

  def search_documents(query: str) -> dict:

    documents = retrieval_service.search(
      query=query,
      top_k=5
    )

    return {
      "query": query,
      "documents": documents
    }

  return search_documents

def subtract(a: float, b: float) -> dict:
  return {
    "result": a - b
  }

TOOLS = {
  "get_leave_balance": get_leave_balance,
  "search_documents": search_documents,
  "subtract": subtract,
}
