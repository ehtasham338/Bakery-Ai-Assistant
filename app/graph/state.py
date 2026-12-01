
from typing import Any, Dict, List
from typing_extensions import TypedDict


class ChatState(TypedDict, total=False):
    user_message: str
    history: List[Dict[str, Any]]
    route: str
    reply: str

    # Shared MCP Client instance used by agents.
    mcp_client: Any
