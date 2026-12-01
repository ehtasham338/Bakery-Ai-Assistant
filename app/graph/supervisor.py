import os

import litellm
from dotenv import load_dotenv

from app.gateway.llm_client import MODEL

load_dotenv()

ROUTE_PROMPT = (
    "You are the supervisor of a bakery management chatbot. "
    "Classify the user's message into exactly ONE category:\n"
    "- inventory: products, stock, ingredients ke sawal\n"
    "- order: order banana, status, cancel\n"
    "- report: sales reports, income, daily/monthly figures\n"
    "- knowledge: general questions, recipes, policies, greetings, baat-cheet\n\n"
    "Respond with ONLY ONE word: inventory, order, report, or knowledge."
)

VALID_ROUTES = ("inventory", "order", "report", "knowledge")


def decide_route(state: dict) -> dict:
    response = litellm.completion(
        model=MODEL,
        messages=[
            {"role": "system", "content": ROUTE_PROMPT},
            {"role": "user", "content": state["user_message"]},
        ],
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )
    route = (response.choices[0].message.content or "").strip().lower()
    # Model kabhi kabhi extra likh deta hai — pehla valid word dhoondo
    for word in route.split():
        if word in VALID_ROUTES:
            return {"route": word}
    return {"route": "knowledge"}