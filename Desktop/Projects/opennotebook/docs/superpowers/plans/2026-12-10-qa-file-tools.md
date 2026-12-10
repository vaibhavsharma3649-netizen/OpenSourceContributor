# QA File Tools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the Repo Q&A agent read any file in any folder of an indexed repository, so questions about deep subfolder files get answered.

**Architecture:** The QA LangGraph already has a working ToolNode loop (currently only DuckDuckGo). We bind two new repo-scoped tools (`list_repo_files`, `read_repo_file`) built from the session's PyGithub `repo` object, teach the QA prompt to use them, and make file paths searchable in the BM25 leg so path-named queries hit without re-ingesting Chroma.

**Tech Stack:** Python 3.12, LangChain/LangGraph, PyGithub, rank_bm25, pytest (dev-only, installed into existing venv).

**Spec:** Chat-approved design 2026-12-10 (root cause: single fixed top-k retrieval pass ~9 chunks, paths not searchable, prompt forbids outside-context answers, no file-read tool).

## Global Constraints

- No new runtime dependencies; pytest is dev-only (installed into `venv/`, not added to `requirements.txt`).
- No re-ingestion: BM25 path fix must work on documents already stored in Chroma.
- Existing collection names, endpoints, and request/response schemas unchanged.
- Stage only intended files on commit — git root is the home directory; never `git add -A`. Exclude `chroma_store/`, `__pycache__/`, `.env`, `venv/`.
- Tests run with `venv\Scripts\python -m pytest tests/ -v`.

## Review Focus

- `read_repo_file` on a binary-extension path must return a refusal string, never raise (LLM can pass any path).
- `read_repo_file` on a >100k-char file must truncate with a marker, not flood the model context.
- `read_repo_file` on a directory path (PyGithub returns a list) must return a helpful message, not crash.
- QA prompt must still require citing source paths and refusing to invent facts (regression risk from prompt edit).
- `run_qa` signature change must reach every caller (`Backend/main.py` only) — grep for `run_qa(`.

---

### Task 1: BM25 indexes file paths + deeper retrieval

**Files:**
- Modify: `Backend/ingestion.py` (BM25 build at lines ~133-136)
- Test: `tests/test_bm25_paths.py`

**Interfaces:**
- Produces: `_bm25_documents(chunks: list[Document]) -> list[Document]` — returns copies whose `page_content` is `"{source}\n{content}"`; consumed by this task only.

- [ ] **Step 1: Write the failing test**

```python
from langchain_core.documents import Document
from Backend.ingestion import _bm25_documents


def test_bm25_document_starts_with_source_path():
    chunks = [Document(page_content="def main(): pass", metadata={"source": "src/app/main.py"})]
    out = _bm25_documents(chunks)
    assert out[0].page_content == "src/app/main.py\ndef main(): pass"
    assert out[0].metadata == chunks[0].metadata


def test_bm25_documents_handle_missing_source():
    chunks = [Document(page_content="x", metadata={})]
    out = _bm25_documents(chunks)
    assert out[0].page_content.startswith("\n") or out[0].page_content == "x" or "\n" in out[0].page_content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv\Scripts\python -m pytest tests/test_bm25_paths.py -v`
Expected: FAIL with `ImportError: cannot import name '_bm25_documents'`

- [ ] **Step 3: Implement `_bm25_documents` in `Backend/ingestion.py`**

Add module-level helper; use it in `ingest_repo` for `BM25Retriever.from_documents(...)`; change `bm25.k = 5` → `bm25.k = 8`; change `search_kwargs={"k": 4}` → `{"k": 6}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `venv\Scripts\python -m pytest tests/test_bm25_paths.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add Backend/ingestion.py tests/test_bm25_paths.py
git commit -m "fix: index file paths in BM25 and widen retrieval depth"
```

---

### Task 2: Repo file tools (`list_repo_files`, `read_repo_file`)

**Files:**
- Modify: `Backend/llm.py`
- Test: `tests/test_file_tools.py`

**Interfaces:**
- Produces: `get_tools(repo) -> list` (DuckDuckGo + two repo tools when `repo` is not None); `get_llm_with_tools(tools)` binds the given list. Consumed by Task 3.

- [ ] **Step 1: Write the failing tests**

```python
from types import SimpleNamespace
from Backend.llm import get_tools


class FakeRepo:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def get_git_tree(self, sha, recursive=False):
        items = [SimpleNamespace(type="blob", path=p) for p in self.files]
        return SimpleNamespace(tree=items, truncated=False)

    def get_contents(self, path):
        if path not in self.files:
            raise Exception("404")
        return SimpleNamespace(decoded_content=self.files[path])


def test_get_tools_includes_repo_tools():
    tools = get_tools(FakeRepo({"a/b.py": b"x"}))
    names = {t.name for t in tools}
    assert {"list_repo_files", "read_repo_file"} <= names


def test_get_tools_without_repo_has_no_file_tools():
    names = {t.name for t in get_tools(None)}
    assert "read_repo_file" not in names


def test_list_repo_files_returns_nested_paths():
    repo = FakeRepo({"README.md": b"# hi", "src/deep/mod.py": b"code"})
    tool = next(t for t in get_tools(repo) if t.name == "list_repo_files")
    out = tool.invoke({})
    assert "src/deep/mod.py" in out and "README.md" in out


def test_read_repo_file_returns_content():
    repo = FakeRepo({"src/deep/mod.py": b"print(1)"})
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    assert tool.invoke({"path": "src/deep/mod.py"}) == "print(1)"


def test_read_repo_file_refuses_binary_extension():
    repo = FakeRepo({"img.png": b"\x89PNG"})
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    assert "binary" in tool.invoke({"path": "img.png"}).lower()


def test_read_repo_file_truncates_large_content():
    repo = FakeRepo({"big.txt": b"a" * 150_000})
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    out = tool.invoke({"path": "big.txt"})
    assert len(out) < 120_000 and "truncated" in out.lower()


def test_read_repo_file_directory_path_returns_helpful_message():
    repo = FakeRepo({"x.py": b"1"})
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    # simulate PyGithub returning a list for a directory path
    repo.get_contents = lambda p: [SimpleNamespace(path="x.py")]
    out = tool.invoke({"path": "src"})
    assert "list_repo_files" in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv\Scripts\python -m pytest tests/test_file_tools.py -v`
Expected: FAIL — `get_tools()` takes 1 positional argument (current signature has none)

- [ ] **Step 3: Implement in `Backend/llm.py`**

- `_list_files_tool(repo)` / `_read_file_tool(repo)` returning `StructuredTool` instances (names `list_repo_files`, `read_repo_file`, descriptions telling the model it can read ANY folder).
- `get_tools(repo=None)`: DuckDuckGo always; file tools only when `repo` given.
- `get_llm_with_tools(tools)`: `get_model().bind_tools(tools)` — drop the global `_llm_tools` cache (tools are now per-session).
- `read_repo_file` rules: refuse suffixes in `config.BINARY_EXTENSIONS` with a message containing "binary"; truncate at 100_000 chars with a line containing "truncated"; if PyGithub returns a list, message containing "list_repo_files"; decode with `errors="replace"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv\Scripts\python -m pytest tests/test_file_tools.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add Backend/llm.py tests/test_file_tools.py
git commit -m "feat: add list_repo_files and read_repo_file tools for QA agent"
```

---

### Task 3: Wire tools through graph, API, and QA prompt

**Files:**
- Modify: `Backend/graph.py` (`build_qa_graph`, `run_qa`)
- Modify: `Backend/main.py:84` (`run_qa` call)
- Modify: `Backend/prompts.py` (`QA_PROMPT` instructions)
- Test: `tests/test_qa_wiring.py`

**Interfaces:**
- Consumes: `get_tools(repo)`, `get_llm_with_tools(tools)` from Task 2.
- Produces: `build_qa_graph(retriever, repo)`, `run_qa(retriever, repo, question) -> str`.

- [ ] **Step 1: Write the failing test**

```python
import inspect
from Backend import graph, main
from Backend.prompts import QA_PROMPT


def test_run_qa_accepts_repo_parameter():
    sig = inspect.signature(graph.run_qa)
    assert "repo" in sig.parameters


def test_main_passes_repo_to_run_qa():
    src = inspect.getsource(main)
    assert 'run_qa(session["retriever"], session["repo"]' in src


def test_qa_prompt_tells_model_about_file_tools():
    text = QA_PROMPT.template
    assert "read_repo_file" in text and "list_repo_files" in text
    assert "cite" in text.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv\Scripts\python -m pytest tests/test_qa_wiring.py -v`
Expected: FAIL — `repo` not in `run_qa` signature

- [ ] **Step 3: Implement**

- `graph.py`: `build_qa_graph(retriever, repo)` — `tools = get_tools(repo)`, `ToolNode(tools)`, `get_llm_with_tools(tools)`; `run_qa(retriever, repo, question)`.
- `main.py`: `run_qa(session["retriever"], session["repo"], req.question)`.
- `prompts.py`: rewrite QA instructions — answer from context first; if insufficient, call `list_repo_files` / `read_repo_file` to open any file in any folder (multiple calls allowed); keep cite-sources and never-invent rules.

- [ ] **Step 4: Run test to verify it passes + full suite**

Run: `venv\Scripts\python -m pytest tests/ -v`
Expected: PASS (all tests, 12 total)

- [ ] **Step 5: Commit**

```bash
git add Backend/graph.py Backend/main.py Backend/prompts.py tests/test_qa_wiring.py
git commit -m "feat: wire repo file tools into QA graph, API, and prompt"
```

---

### Task 4: Live verification + push

**Files:** none modified (verification only; fix-forward if it fails)

- [ ] **Step 1: Start backend and ingest cached repo**

Run: `venv\Scripts\python -m uvicorn Backend.main:app --port 8000` (background), then POST `{"repo_url": "https://github.com/vaibhavsharma3649-netizen/WHY_CODE_LIKE__THIS"}` to `/api/ingest`
Expected: `200` with cached chunk count (Chroma already populated)

- [ ] **Step 2: Ask a deep-subfolder question**

POST `/api/qa` with that repo_url and question: `What does the file frontend/src/pages/Security.tsx do? Read it with your file tools and summarize its exports.`
Expected: answer references Security.tsx content (tool call happened server-side); no "insufficient context" refusal

- [ ] **Step 3: Regression question**

POST `/api/qa`: `What language is the backend written in and what does it use for embeddings?`
Expected: correct answer from retrieved context (no regression)

- [ ] **Step 4: Stop server, stage, commit, push**

```bash
git add Backend/ docs/superpowers/plans/2026-12-10-qa-file-tools.md
git commit -m "chore: plan doc for QA file tools"
git push origin main
```

Expected: push succeeds to `vaibhavsharma3649-netizen/OpenSourceContributor.git` (user explicitly requested push). Never stage `chroma_store/` or `__pycache__/`.
