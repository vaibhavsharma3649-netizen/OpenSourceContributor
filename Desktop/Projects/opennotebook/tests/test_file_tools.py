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
    repo.get_contents = lambda p: [SimpleNamespace(path="x.py")]
    out = tool.invoke({"path": "src"})
    assert "list_repo_files" in out


def test_read_repo_file_missing_path_returns_message_not_raise():
    repo = FakeRepo({"exists.py": b"1"})
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    out = tool.invoke({"path": "missing.py"})
    assert "could not read" in out.lower()


def test_read_repo_file_unavailable_content_returns_message_not_raise():
    repo = FakeRepo({"huge.txt": b"x"})
    repo.get_contents = lambda p: SimpleNamespace(decoded_content=None)
    tool = next(t for t in get_tools(repo) if t.name == "read_repo_file")
    out = tool.invoke({"path": "huge.txt"})
    assert "unavailable" in out.lower()
