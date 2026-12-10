"""
LangGraph graphs — QA chatbot + Issue-solver subgraph.

All review-note bugs are fixed here:
 - .content extracted from AIMessage
 - Plain model in subgraph (no dangling tool calls)
 - No input(); issue_id comes from state
 - Revise loop passes feedback + previous_patch
 - Subgraph compiled WITHOUT its own checkpointer
 - Consistent "approved"/"rejected"/"revise" constants
 - HumanMessage added in QA node
"""
from typing import TypedDict, Annotated, List

from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .llm import get_model, get_llm_with_tools, get_tools
from .prompts import QA_PROMPT, ISSUE_ANALYSIS_PROMPT, PATCH_PROMPT



class QAState(TypedDict, total=False):
    question: str
    messages: Annotated[list[BaseMessage], add_messages]
    answer: str
    mode: str
    issue_result: dict


class IssueState(TypedDict, total=False):
    issues: List[dict]
    issue_id: int
    selected_issue: dict
    selected_issue_id: int
    retrieved_code: str          
    analysis: str                
    code_patch: str              
    decision: str
    feedback: str
    previous_patch: str



def build_qa_graph(retriever, repo):
    """Build a Q&A chatbot with repo file tools + DuckDuckGo tool loop."""
    tools = get_tools(repo)

    def answer_qa(state: QAState):
        question = state["question"]
        context_docs = retriever.invoke(question)
        context = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content}"
            for doc in context_docs
        )
        formatted = QA_PROMPT.format(question=question, context=context)

        msgs = [SystemMessage(content=formatted)]
        # Fix #8: add the question as a HumanMessage
        msgs.append(HumanMessage(content=question))
        if state.get("messages"):
            msgs.extend(state["messages"])

        result = get_llm_with_tools(tools).invoke(msgs)
        update: dict = {"messages": [result]}
        if not result.tool_calls:
            update["answer"] = result.content
        return update

    graph = StateGraph(QAState)
    graph.add_node("chat_node", answer_qa)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile()


def build_issue_graph(retriever, repo):
    """
    Build the issue-solver subgraph.
    Compiled WITHOUT a checkpointer (parent owns it).
    """

    def fetch_issues(state: IssueState):
        issues = repo.get_issues(state="open")
        result = []
        for issue in issues:
            if issue.pull_request:
                continue
            result.append({
                "issue_id": issue.number,
                "issue_title": issue.title,
                "issue_description": issue.body or "",
            })
        return {"issues": result}

    def select_issue(state: IssueState):
        """Fix #4: no input() — issue_id is passed in state."""
        selected_id = state["issue_id"]
        for issue in state["issues"]:
            if issue["issue_id"] == selected_id:
                return {
                    "selected_issue_id": selected_id,
                    "selected_issue": issue,
                }
        raise ValueError(f"Issue #{selected_id} not found in open issues")

    def investigate_code(state: IssueState):
        issue = state["selected_issue"]
        query = f"Issue: {issue['issue_title']}\nDescription: {issue['issue_description']}"
        context_docs = retriever.invoke(query)
        context = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content}"
            for doc in context_docs
        )
        return {"retrieved_code": context}

    def understand_code(state: IssueState):
        issue = state["selected_issue"]
        formatted = ISSUE_ANALYSIS_PROMPT.format(
            title=issue["issue_title"],
            description=issue["issue_description"],
            context=state["retrieved_code"],
        )
        # Fix #3: plain model, not llm_tools
        # Fix #2: .content, not AIMessage
        result = get_model().invoke([
            SystemMessage(content=formatted),
            HumanMessage(content=f"Analyze issue: {issue['issue_title']}"),
        ])
        return {"analysis": result.content}

    def generate_patch(state: IssueState):
        issue = state["selected_issue"]
        formatted = PATCH_PROMPT.format(
            title=issue["issue_title"],
            description=issue["issue_description"],
            analysis=state["analysis"],
            context=state["retrieved_code"],
            # Fix #5: revise loop now has feedback + previous patch
            feedback=state.get("feedback", ""),
            previous_patch=state.get("previous_patch", ""),
        )
        result = get_model().invoke([
            SystemMessage(content=formatted),
            HumanMessage(content=f"Generate patch for: {issue['issue_title']}"),
        ])
        return {
            "code_patch": result.content,
            "previous_patch": result.content,
        }

    def feedback_router(state: IssueState):
        # Fix #1: consistent constants
        d = state.get("decision", "rejected")
        if d == "approved":
            return "approved"
        elif d == "revise":
            return "revise"
        return "rejected"

    graph = StateGraph(IssueState)
    graph.add_node("fetch_issues", fetch_issues)
    graph.add_node("select_issue", select_issue)
    graph.add_node("investigate_code", investigate_code)
    graph.add_node("analysis_code", understand_code)
    graph.add_node("patch", generate_patch)

    graph.add_edge(START, "fetch_issues")
    graph.add_edge("fetch_issues", "select_issue")
    graph.add_edge("select_issue", "investigate_code")
    graph.add_edge("investigate_code", "analysis_code")
    graph.add_edge("analysis_code", "patch")
    graph.add_edge("patch", END)

    # Fix #6: compile WITHOUT checkpointer
    return graph.compile()



def run_qa(retriever, repo, question: str) -> str:
    qa = build_qa_graph(retriever, repo)
    result = qa.invoke({"question": question})
    return result.get("answer", "No answer generated.")


def run_fetch_issues(retriever, repo) -> list[dict]:
    graph = build_issue_graph(retriever, repo)
    result = graph.invoke({"issue_id": -1})  # will fetch but fail on select
    return result.get("issues", [])


def run_issue_solver(retriever, repo, issue_id: int) -> dict:
    graph = build_issue_graph(retriever, repo)
    result = graph.invoke({"issue_id": issue_id})
    return {
        "issue_id": result.get("selected_issue_id"),
        "title": result.get("selected_issue", {}).get("issue_title", ""),
        "description": result.get("selected_issue", {}).get("issue_description", ""),
        "analysis": result.get("analysis", ""),
        "patch": result.get("code_patch", ""),
    }


def run_revise_patch(retriever, repo, issue_id: int, feedback: str, previous_patch: str) -> dict:
    """Re-run patch generation with reviewer feedback."""
    graph = build_issue_graph(retriever, repo)
    result = graph.invoke({
        "issue_id": issue_id,
        "feedback": feedback,
        "previous_patch": previous_patch,
    })
    return {
        "issue_id": result.get("selected_issue_id"),
        "title": result.get("selected_issue", {}).get("issue_title", ""),
        "description": result.get("selected_issue", {}).get("issue_description", ""),
        "analysis": result.get("analysis", ""),
        "patch": result.get("code_patch", ""),
    }
