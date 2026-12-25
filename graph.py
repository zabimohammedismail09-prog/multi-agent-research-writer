"""LangGraph workflow definition connecting the Research and Writer agents."""

from langgraph.graph import END, START, StateGraph

from agents import research_agent, writer_agent
from state import ResearchState


def build_research_graph():
    """Create and compile the StateGraph for the multi-agent workflow.

    Workflow:
        START -> research_agent -> writer_agent -> END
    """
    workflow = StateGraph(ResearchState)

    # Register each agent function as a graph node
    workflow.add_node("research_agent", research_agent)
    workflow.add_node("writer_agent", writer_agent)

    # Define the sequential flow between nodes
    workflow.add_edge(START, "research_agent")
    workflow.add_edge("research_agent", "writer_agent")
    workflow.add_edge("writer_agent", END)

    return workflow.compile()
