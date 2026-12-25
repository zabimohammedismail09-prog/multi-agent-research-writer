"""Agent node functions for the Research and Writer multi-agent system."""

import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from state import ResearchState
from tools import search_web


def _get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    """Create and return a configured Gemini LLM client.

    Supports either GEMINI_API_KEY (recommended) or GOOGLE_API_KEY.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Please add it to your .env file."
        )

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )


def _extract_text(content: object) -> str:
    """Normalize LangChain AIMessage content into a plain string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def research_agent(state: ResearchState) -> dict:
    """Research Agent node.

    1. Reads the user's topic from shared state.
    2. Calls Tavily Search to gather relevant web information.
    3. Uses Gemini to extract important facts, key points, and source URLs.
    4. Returns state updates to pass findings to the Writer Agent.
    """
    topic = state.get("topic", "").strip()
    if not topic:
        return {"error": "No research topic was provided."}

    print(f"\n[Research Agent] Searching the web for: '{topic}'...")

    try:
        raw_results = search_web(topic, max_results=5)
    except Exception as exc:
        return {"error": str(exc)}

    print("[Research Agent] Extracting key facts and points...")

    try:
        llm = _get_llm(temperature=0.2)
        messages = [
            SystemMessage(
                content=(
                    "You are a careful Research Agent. "
                    "Analyze the provided web search results and extract only "
                    "relevant, accurate, and reliable facts about the topic. "
                    "Organize your findings as clear bullet points and preserve "
                    "important figures and dates. Do not include source URLs or links."
                )
            ),
            HumanMessage(
                content=(
                    f"Research Topic: {topic}\n\n"
                    f"Web Search Results:\n{raw_results}\n\n"
                    "Please extract only the most important facts and key points. "
                    "Do not list sources or URLs."
                )
            ),
        ]
        response = llm.invoke(messages)
        research_notes = _extract_text(response.content)
        if not research_notes:
            return {"error": "Research Agent returned empty notes."}
    except Exception as exc:
        return {"error": f"Research Agent LLM error: {exc}"}

    return {
        "raw_results": raw_results,
        "research_notes": research_notes,
        "error": "",
    }


def writer_agent(state: ResearchState) -> dict:
    """Writer Agent node.

    1. Checks for any error from the previous step.
    2. Reads the extracted research notes from shared state.
    3. Uses Gemini to produce a clear, well-structured final summary.
    4. Updates 'final_report' in shared state.
    """
    # Skip writing if an earlier agent reported an error
    if state.get("error"):
        return {}

    topic = state.get("topic", "").strip()
    research_notes = state.get("research_notes", "").strip()
    if not research_notes:
        return {"error": "Writer Agent did not receive any research findings."}

    print("[Writer Agent] Organizing findings and writing the final report...")

    try:
        llm = _get_llm(temperature=0.4)
        messages = [
            SystemMessage(
                content=(
                    "You are a professional Writer Agent. "
                    "Turn the provided research notes into a clear, informative, "
                    "and well-structured report using simple, professional English. "
                    "Avoid repetition and irrelevant details. "
                    "Use these sections:\n"
                    "1. Title\n"
                    "2. Overview\n"
                    "3. Key Findings\n"
                    "4. Key Takeaways\n"
                    "Do not include a Sources section, URLs, or citations. Give only the clear answer."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n\n"
                    f"Research Notes:\n{research_notes}\n\n"
                    "Write the final research summary based only on these notes."
                )
            ),
        ]
        response = llm.invoke(messages)
        final_report = _extract_text(response.content)
        if not final_report:
            return {"error": "Writer Agent returned an empty report."}
    except Exception as exc:
        return {"error": f"Writer Agent LLM error: {exc}"}

    return {
        "final_report": final_report,
        "error": "",
    }
