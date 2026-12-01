from langgraph.graph import END, StateGraph

from app.graph.agents.inventory_agent import handle as inventory_handle
from app.graph.agents.knowledge_agent import handle as knowledge_handle
from app.graph.agents.order_agent import handle as order_handle
from app.graph.agents.report_agent import handle as report_handle
from app.graph.state import ChatState
from app.graph.supervisor import decide_route


def build_graph():
    graph = StateGraph(ChatState)

    graph.add_node("supervisor", decide_route)
    graph.add_node("inventory_agent", inventory_handle)
    graph.add_node("order_agent", order_handle)
    graph.add_node("report_agent", report_handle)
    graph.add_node("knowledge_agent", knowledge_handle)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["route"],
        {
            "inventory": "inventory_agent",
            "order": "order_agent",
            "report": "report_agent",
            "knowledge": "knowledge_agent",
        },
    )

    graph.add_edge("inventory_agent", END)
    graph.add_edge("order_agent", END)
    graph.add_edge("report_agent", END)
    graph.add_edge("knowledge_agent", END)

    return graph.compile()