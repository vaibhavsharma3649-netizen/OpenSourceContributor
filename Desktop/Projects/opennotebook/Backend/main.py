"""
FastAPI application — GitHub Issue Solver & Repo Q&A.

Endpoints:
  POST /api/ingest          — Index a GitHub repo
  POST /api/qa              — Ask a question about an indexed repo
  GET  /api/issues          — List open issues for an indexed repo
  POST /api/issues/analyze  — Analyze + generate patch for a specific issue
  POST /api/issues/review   — Approve / reject / revise a patch
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    IngestRequest, IngestResponse,
    QARequest, QAResponse,
    SelectIssueRequest, AnalysisResponse,
    ReviewRequest, ReviewResponse,
    IssueListResponse, IssueListItem,
)
from .ingestion import ingest_repo
from .graph import run_qa, run_issue_solver, run_revise_patch

app = FastAPI(
    title="GitHub Issue Solver",
    version="1.0.0",
    description="AI-powered GitHub repo Q&A and issue solver",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session store (repo_url → ingestion result) ─────────
_sessions: dict[str, dict] = {}


def _get_session(repo_url: str) -> dict:
    if repo_url not in _sessions:
        raise HTTPException(
            status_code=400,
            detail=f"Repo not ingested yet. POST /api/ingest first with repo_url={repo_url}",
        )
    return _sessions[repo_url]


# ── Routes ────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "GitHub AI Agent is running"}


@app.post("/api/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    """Index a GitHub repo (or return cached result)."""
    if req.repo_url in _sessions:
        s = _sessions[req.repo_url]
        return IngestResponse(
            owner_repo=s["owner_repo"],
            chunk_count=s["chunk_count"],
            message="Already indexed.",
        )
    try:
        result = ingest_repo(req.repo_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    _sessions[req.repo_url] = result
    return IngestResponse(
        owner_repo=result["owner_repo"],
        chunk_count=result["chunk_count"],
        message=f"Indexed {result['chunk_count']} chunks.",
    )


@app.post("/api/qa", response_model=QAResponse)
def qa(req: QARequest):
    """Ask a question about a repo."""
    session = _get_session(req.repo_url)
    answer = run_qa(session["retriever"], session["repo"], req.question)
    return QAResponse(answer=answer)


@app.get("/api/issues", response_model=IssueListResponse)
def list_issues(repo_url: str):
    """List open issues for an indexed repo."""
    session = _get_session(repo_url)
    repo = session["repo"]
    issues = []
    for issue in repo.get_issues(state="open"):
        if issue.pull_request:
            continue
        issues.append(IssueListItem(
            issue_id=issue.number,
            title=issue.title,
            description=issue.body or "",
        ))
    return IssueListResponse(issues=issues)


@app.post("/api/issues/analyze", response_model=AnalysisResponse)
def analyze_issue(req: SelectIssueRequest):
    """Analyze an issue, retrieve relevant code, and generate a patch."""
    session = _get_session(req.repo_url)
    result = run_issue_solver(session["retriever"], session["repo"], req.issue_id)
    return AnalysisResponse(**result)


# ── In-memory patch cache for review flow ─────────────────────────
_patch_cache: dict[str, dict] = {}


@app.post("/api/issues/review", response_model=ReviewResponse)
def review_patch(req: ReviewRequest):
    """Approve / reject / request revision on a generated patch."""
    session = _get_session(req.repo_url)
    key = f"{req.repo_url}::{req.issue_id}"

    if req.decision == "approved":
        return ReviewResponse(
            decision="approved",
            message="Patch approved. (Actual PR creation is not yet implemented.)",
            patch=_patch_cache.get(key, {}).get("patch"),
        )
    elif req.decision == "rejected":
        _patch_cache.pop(key, None)
        return ReviewResponse(
            decision="rejected",
            message="Patch rejected and discarded.",
        )
    elif req.decision == "revise":
        prev = _patch_cache.get(key, {}).get("patch", "")
        result = run_revise_patch(
            session["retriever"], session["repo"],
            req.issue_id, req.feedback, prev,
        )
        _patch_cache[key] = result
        return ReviewResponse(
            decision="revise",
            message="Patch revised with feedback.",
            patch=result["patch"],
        )
    else:
        raise HTTPException(status_code=400, detail="decision must be approved|rejected|revise")
