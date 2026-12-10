"""
LLM factory — plain model for subgraph nodes, tool-bound for Q&A.

Fix: subgraph nodes use plain model (no tools_condition without ToolNode loop).
"""
from pathlib import PurePosixPath

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import StructuredTool

from .config import LLM_MODEL, NVIDIA_API_KEY, BINARY_EXTENSIONS

_model: ChatNVIDIA | None = None

_MAX_READ_CHARS = 100_000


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


def _list_files_tool(repo):
    def list_repo_files() -> str:
        """List every file path in the repository, including all subfolders."""
        tree = repo.get_git_tree("HEAD", recursive=True)
        paths = [item.path for item in tree.tree if item.type == "blob"]
        if not paths:
            return "Repository has no files."
        return "\n".join(paths)

    return StructuredTool.from_function(
        func=list_repo_files,
        name="list_repo_files",
        description=(
            "List all file paths in the indexed GitHub repository, "
            "covering every folder. Use this to find the exact path of a "
            "file before reading it."
        ),
    )


def _read_file_tool(repo):
    def read_repo_file(path: str) -> str:
        """Read the text contents of one repository file by its exact path."""
        if PurePosixPath(path).suffix.lower() in BINARY_EXTENSIONS:
            return f"'{path}' is a binary file and cannot be read as text."
        try:
            content = repo.get_contents(path)
        except Exception as exc:
            return (
                f"Could not read '{path}' ({exc}). "
                "The path may be wrong — call list_repo_files to verify it."
            )
        if isinstance(content, list):
            return (
                f"'{path}' is a directory, not a file. "
                "Call list_repo_files to see the exact file paths."
            )
        raw = content.decoded_content
        if raw is None:
            return (
                f"Content of '{path}' is unavailable "
                "(file may be too large for the GitHub API to return)."
            )
        text = raw.decode("utf-8", errors="replace")
        if len(text) > _MAX_READ_CHARS:
            return text[:_MAX_READ_CHARS] + "\n...[truncated]"
        return text

    return StructuredTool.from_function(
        func=read_repo_file,
        name="read_repo_file",
        description=(
            "Read the full text of one file from the repository by its "
            "exact path (any folder). Call list_repo_files first if you "
            "do not know the path."
        ),
    )


def get_tools(repo=None):
    """DuckDuckGo search, plus repo file tools when a repo session is given."""
    tools = [DuckDuckGoSearchResults()]
    if repo is not None:
        tools.append(_list_files_tool(repo))
        tools.append(_read_file_tool(repo))
    return tools


def get_llm_with_tools(tools):
    """Model with the given tools bound — only for QA graph with ToolNode loop."""
    return get_model().bind_tools(tools)
