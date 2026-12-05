import json
import logging

from jsonschema import validate, ValidationError

from agents.tools import TOOLS
from agents.tool_definitions import TOOL_DEFINITIONS

logger = logging.getLogger(__name__)

TOOL_SHEMAS = {
    tool["function"]["name"]: tool["function"]["parameters"]
    for tool in TOOL_DEFINITIONS
}

def execute_tools(tool_calls) -> dict:

  tool_name = tool_calls.function.name

  if tool_name not in TOOLS:
    return {
      "error": f"Unknown tool: {tool_name}"
    }

  try:
    arguments = json.loads(tool_calls.function.arguments)

    validate(
      instance=arguments,
      schema=TOOL_SHEMAS[tool_name]
    )

    # Get function from Tool Registry
    tool = TOOLS[tool_name]

    # Executor function

    result = tool(**arguments)

    return {
      "success": True,
      "data": result
    }

  except json.JSONDecodeError:
    return {
      "error": "Invalid JSON arguments"
    }

  except ValidationError as error:
    return {
      "error": error.message
    }

  except Exception:
    logger.exception("Tool execution failed")

    return {
      "error": "Tool execution failed"
    }