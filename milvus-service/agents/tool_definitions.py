TOOL_DEFINITIONS = [
  {
    "type": "function",
    "function": {
      "name": "search_documents",
      "description": (
        "Search internal company documents "
        "for policies and procedures."
      ),
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": (
              "The document search query"
            )
          }
        },
        "required": ["query"],
        "additionalProperties": False
      },
      "strict": True
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_leave_balance",
      "description": (
        "Get the current user's remaining "
        "annual leave days."
      ),
      "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False
      },
      "strict": True
    }
  },
  {
    "type": "function",
    "function": {
      "name": "subtract",
      "description": (
        "Subtract number b from number a."
      ),
      "parameters": {
        "type": "object",
        "properties": {
          "a": {
            "type": "number",
            "description": "First number"
          },
          "b": {
            "type": "number",
            "description": "Number to subtract"
          }
        },
        "required": ["a", "b"],
        "additionalProperties": False
      },
      "strict": True
    }
  }
]
