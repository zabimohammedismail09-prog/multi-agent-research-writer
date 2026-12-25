"""Terminal entry point for the Multi-Agent Research and Writer System."""

import os
from dotenv import load_dotenv

from graph import build_research_graph


def check_environment() -> bool:
    """Verify that required API keys are loaded from environment variables."""
    missing: list[str] = []

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        missing.append("GEMINI_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")

    if missing:
        print("\n[Error] Missing required API key(s):", ", ".join(missing))
        print("Copy .env.example to .env and add your keys, then run again.\n")
        return False

    return True


def display_report(report: str) -> None:
    """Print the final research report cleanly in the terminal."""
    separator = "=" * 60
    print(f"\n{separator}")
    print("FINAL RESEARCH REPORT")
    print(separator)
    print(report)
    print(f"{separator}\n")


def main() -> None:
    """Run the interactive terminal loop."""
    load_dotenv()

    print("=" * 60)
    print("  Multi-Agent Research & Writer System (LangGraph)")
    print("=" * 60)
    print("Type a research topic to begin, or type 'exit' to quit.")

    if not check_environment():
        return

    app = build_research_graph()

    while True:
        try:
            topic = input("\nEnter a research topic (or 'exit' to quit): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting application. Goodbye!")
            break

        if not topic:
            print("Please enter a valid topic.")
            continue

        if topic.lower() in {"exit", "quit", "q"}:
            print("Exiting application. Goodbye!")
            break

        initial_state = {
            "topic": topic,
            "raw_results": "",
            "research_notes": "",
            "final_report": "",
            "error": "",
        }

        try:
            result = app.invoke(initial_state)
        except Exception as exc:
            print(f"\n[Error] Workflow execution failed: {exc}")
            continue

        error_message = result.get("error")
        if error_message:
            print(f"\n[Error] {error_message}")
        else:
            display_report(result.get("final_report", ""))

        while True:
            try:
                choice = input("Research another topic? (y/n): ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                choice = "n"

            if choice in {"y", "yes"}:
                break
            if choice in {"n", "no", "exit", "quit", "q"}:
                print("Exiting application. Goodbye!")
                return
            print("Please enter 'y' or 'n'.")


if __name__ == "__main__":
    main()
