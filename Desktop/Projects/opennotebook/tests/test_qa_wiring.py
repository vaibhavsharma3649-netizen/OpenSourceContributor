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
