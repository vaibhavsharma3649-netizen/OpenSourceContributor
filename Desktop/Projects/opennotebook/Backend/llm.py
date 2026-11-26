"""
LLM factory — plain model for subgraph nodes, tool-bound for Q&A.

Fix: subgraph nodes use plain model (no tools_condition without ToolNode loop).
"""
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.tools import DuckDuckGoSearchResults

from .config import LLM_MODEL, NVIDIA_API_KEY

_model: ChatNVIDIA | None = None
_llm_tools = None
_tools: list | None = None


def get_model() -> ChatNVIDIA:
    """Plain model — use inside subgraph nodes."""
    global _model
    if _model is None:
        _model = ChatNVIDIA(
            model=LLM_MODEL,
            api_key=NVIDIA_API_KEY,
            temperature=0.7,
            top_p=0.95,
        )
    return _model


def get_tools():
    """DuckDuckGo search tool list."""
    global _tools
    if _tools is None:
        _tools = [DuckDuckGoSearchResults()]
    return _tools


def get_llm_with_tools():
    """Model with search tool bound — only for QA graph with ToolNode loop."""
    global _llm_tools
    if _llm_tools is None:
        _llm_tools = get_model().bind_tools(get_tools())
    return _llm_tools
