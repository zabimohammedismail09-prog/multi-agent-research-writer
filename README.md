# Multi-Agent Research and Writer System

A terminal app built with LangGraph, Gemini and Tavily.

## How it works
The Research Agent searches the web and extracts key facts.
The Writer Agent turns those facts into a report.
They share data through a LangGraph StateGraph.

## Run (Windows PowerShell)
    python -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt
    copy .env.example .env
    (add your API keys to .env)
    .\venv\Scripts\python.exe main.py
