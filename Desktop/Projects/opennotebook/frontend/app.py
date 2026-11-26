"""
Streamlit frontend for the GitHub Issue Solver.

Run:  streamlit run frontend/app.py
Needs the FastAPI backend running on http://localhost:8000
"""
import streamlit as st
import requests

API = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(page_title="GitHub Issue Solver", page_icon="🛠️", layout="wide")

# ── Session state defaults ────────────────────────────────────────
for key, default in {
    "ingested": False,
    "repo_url": "",
    "owner_repo": "",
    "issues": [],
    "selected_issue": None,
    "analysis_result": None,
    "qa_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Sidebar: repo ingestion ──────────────────────────────────────
st.sidebar.title("🔗 Repository")
repo_url = st.sidebar.text_input(
    "GitHub repo URL",
    placeholder="https://github.com/owner/repo",
    value=st.session_state.repo_url,
)

if st.sidebar.button("📥 Index Repository", use_container_width=True):
    if not repo_url.strip():
        st.sidebar.error("Enter a repo URL first.")
    else:
        with st.sidebar.status("Indexing repo…", expanded=True) as status:
            try:
                resp = requests.post(
                    f"{API}/api/ingest",
                    json={"repo_url": repo_url},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
                st.session_state.ingested = True
                st.session_state.repo_url = repo_url
                st.session_state.owner_repo = data["owner_repo"]
                status.update(label=f"✅ Indexed {data['chunk_count']} chunks", state="complete")
            except Exception as e:
                status.update(label="❌ Failed", state="error")
                st.sidebar.error(str(e))

if st.session_state.ingested:
    st.sidebar.success(f"**{st.session_state.owner_repo}** indexed")

st.sidebar.divider()
st.sidebar.caption("Built with LangGraph + FastAPI + Streamlit")

# ── Main area: tabs ──────────────────────────────────────────────
st.title("🛠️ GitHub Issue Solver")

if not st.session_state.ingested:
    st.info("👈 Paste a GitHub repo URL in the sidebar and click **Index Repository** to get started.")
    st.stop()

tab_qa, tab_issues = st.tabs(["💬 Repo Q&A", "🐛 Issue Solver"])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 1: Repo Q&A
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_qa:
    st.subheader("Ask anything about the repository")

    # Show chat history
    for msg in st.session_state.qa_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if question := st.chat_input("Ask a question about the codebase…"):
        # Show user message
        st.session_state.qa_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    resp = requests.post(
                        f"{API}/api/qa",
                        json={"repo_url": st.session_state.repo_url, "question": question},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    answer = resp.json()["answer"]
                except Exception as e:
                    answer = f"❌ Error: {e}"
                st.markdown(answer)
                st.session_state.qa_history.append({"role": "assistant", "content": answer})

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 2: Issue Solver
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_issues:
    col_list, col_detail = st.columns([1, 2])

    # ── Left column: issue list ───────────────────────────────────
    with col_list:
        st.subheader("Open Issues")
        if st.button("🔄 Refresh Issues", use_container_width=True):
            with st.spinner("Fetching issues…"):
                try:
                    resp = requests.get(
                        f"{API}/api/issues",
                        params={"repo_url": st.session_state.repo_url},
                        timeout=60,
                    )
                    resp.raise_for_status()
                    st.session_state.issues = resp.json()["issues"]
                except Exception as e:
                    st.error(str(e))

        if not st.session_state.issues:
            st.caption("Click refresh to load issues.")
        else:
            for issue in st.session_state.issues:
                label = f"#{issue['issue_id']}  {issue['title']}"
                if st.button(label, key=f"issue-{issue['issue_id']}", use_container_width=True):
                    st.session_state.selected_issue = issue
                    st.session_state.analysis_result = None

    # ── Right column: analysis + patch ────────────────────────────
    with col_detail:
        issue = st.session_state.selected_issue
        if issue is None:
            st.caption("← Select an issue from the list.")
        else:
            st.subheader(f"#{issue['issue_id']} — {issue['title']}")
            with st.expander("Issue description", expanded=False):
                st.markdown(issue["description"] or "_No description._")

            # Analyze button
            if st.button("🔍 Analyze & Generate Patch", type="primary", use_container_width=True):
                with st.status("Running AI analysis…", expanded=True) as status:
                    st.write("Retrieving relevant code…")
                    st.write("Analyzing root cause…")
                    st.write("Generating patch…")
                    try:
                        resp = requests.post(
                            f"{API}/api/issues/analyze",
                            json={
                                "repo_url": st.session_state.repo_url,
                                "issue_id": issue["issue_id"],
                            },
                            timeout=180,
                        )
                        resp.raise_for_status()
                        st.session_state.analysis_result = resp.json()
                        status.update(label="✅ Analysis complete", state="complete")
                    except Exception as e:
                        status.update(label="❌ Failed", state="error")
                        st.error(str(e))

            # Show results
            result = st.session_state.analysis_result
            if result:
                st.divider()

                st.markdown("### 📋 Analysis")
                st.markdown(result["analysis"])

                st.markdown("### 🩹 Proposed Patch")
                st.code(result["patch"], language="diff")

                # Review buttons
                st.markdown("### ✅ Review")
                review_col1, review_col2, review_col3 = st.columns(3)

                with review_col1:
                    if st.button("✅ Approve", use_container_width=True, type="primary"):
                        resp = requests.post(
                            f"{API}/api/issues/review",
                            json={
                                "repo_url": st.session_state.repo_url,
                                "issue_id": issue["issue_id"],
                                "decision": "approved",
                            },
                            timeout=30,
                        )
                        st.success(resp.json()["message"])

                with review_col2:
                    if st.button("❌ Reject", use_container_width=True):
                        resp = requests.post(
                            f"{API}/api/issues/review",
                            json={
                                "repo_url": st.session_state.repo_url,
                                "issue_id": issue["issue_id"],
                                "decision": "rejected",
                            },
                            timeout=30,
                        )
                        st.warning(resp.json()["message"])
                        st.session_state.analysis_result = None

                with review_col3:
                    if st.button("🔄 Revise", use_container_width=True):
                        st.session_state["show_feedback"] = True

                if st.session_state.get("show_feedback"):
                    feedback = st.text_area("What should be changed?", key="feedback_input")
                    if st.button("Submit Feedback", use_container_width=True):
                        with st.spinner("Revising patch…"):
                            resp = requests.post(
                                f"{API}/api/issues/review",
                                json={
                                    "repo_url": st.session_state.repo_url,
                                    "issue_id": issue["issue_id"],
                                    "decision": "revise",
                                    "feedback": feedback,
                                },
                                timeout=180,
                            )
                            new_patch = resp.json().get("patch", "")
                            st.session_state.analysis_result["patch"] = new_patch
                            st.session_state["show_feedback"] = False
                            st.rerun()
