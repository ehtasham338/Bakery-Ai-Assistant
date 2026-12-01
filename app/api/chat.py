
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.graph.workflow import build_graph
from app.security.auth import get_current_user

# Input and Output Guardrails
from app.guardrails.input_guard import validate_user_input
from app.guardrails.output_guard import validate_model_output


router = APIRouter()

# Simple in-memory conversation store (development only).
CONVERSATIONS: dict[str, list] = {}

MAX_HISTORY = 10

graph = build_graph()


class ChatRequest(BaseModel):
    message: str
    session_id: str = Field(default="default")


class ChatResponse(BaseModel):
    reply: str
    route: str = "knowledge"


@router.post("/v1/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    user: str = Depends(get_current_user),
):

    # Step 1: Validate user input before processing.
    validation = validate_user_input(req.message)

    if not validation["allowed"]:
        raise HTTPException(
            status_code=400,
            detail="Your message was rejected by input validation.",
        )

    # Use the cleaned message after validation.
    user_message = req.message.strip()

    # Step 2: Retrieve conversation history.
    history = CONVERSATIONS.setdefault(req.session_id, [])

    # Step 3: Retrieve the shared MCP Client initialized by FastAPI lifespan.
    mcp_client = request.app.state.mcp_client

    # Step 4: Prepare LangGraph state.
    state = {
        "user_message": user_message,
        "history": history[-MAX_HISTORY:],
        "route": "",
        "reply": "",
        "mcp_client": mcp_client,
    }

    # Step 5: Execute LangGraph workflow.
    try:
        result = await graph.ainvoke(state)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your message.",
        )

    # Step 6: Extract AI response.
    reply = result.get("reply")

    # Step 7: Validate AI output before returning it to the user.
    output_validation = validate_model_output(reply)

    if not output_validation["allowed"]:
        raise HTTPException(
            status_code=502,
            detail="The AI service returned an invalid response.",
        )

    route = result["route"]

    # Step 8: Update conversation history.
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})

    # Step 9: Return validated response.
    return ChatResponse(reply=reply, route=route)
