"""External tools used by the agents (Tavily web search)."""

import os
from tavily import TavilyClient


def search_web(query: str, max_results: int = 5) -> str:
    """Search the web using the Tavily Search API and return formatted results.

    Args:
        query: Search query string (usually the user's research topic).
        max_results: Maximum number of web results to fetch.

    Returns:
        A readable, formatted string containing titles, URLs, and snippets.

    Raises:
        ValueError: If TAVILY_API_KEY is missing or the query is empty.
        RuntimeError: If the Tavily API call fails.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is not set. Please add it to your .env file."
        )

    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=cleaned_query,
            search_depth="basic",
            max_results=max_results,
            include_answer=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Tavily search failed: {exc}") from exc

    sections: list[str] = []

    # Include Tavily's short direct answer when available
    quick_answer = response.get("answer")
    if quick_answer:
        sections.append(f"Quick Answer:\n{quick_answer}")

    results = response.get("results", [])
    if not results:
        raise RuntimeError("No search results were found for this topic.")

    for index, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        url = item.get("url", "N/A")
        content = item.get("content", "").strip()
        sections.append(
            f"[Source {index}] {title}\n"
            f"URL: {url}\n"
            f"Summary: {content}"
        )

    return "\n\n".join(sections)
