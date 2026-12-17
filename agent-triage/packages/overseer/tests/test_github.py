import pytest

from conftest import FIELD_TAGS, SINCE, FakeClient, write_config
from triage_mcp.github import GraphQLError
from triage_overseer import config, github


def page(nodes, more=True, cursor="c"):
    info = {"hasNextPage": more, "endCursor": cursor}
    return {"repository": {"pullRequests": {"pageInfo": info, "nodes": nodes}}}


def test_open_prs_reads_each_page():
    a = {"number": 1, "isDraft": False, "updatedAt": "u"}
    b = {"number": 2, "isDraft": True, "updatedAt": "u"}
    client = FakeClient(page([a], cursor="c1"), page([b], more=False))
    assert github.open_prs(client, "o/r") == [a, b]
    assert [v["after"] for _, v in client.calls] == [None, "c1"]


def test_pr_facts_reads_each_page_of_files():
    def files(paths, more, cursor="c"):
        nodes = [{"path": p, "additions": 1, "deletions": 0} for p in paths]
        return {"pageInfo": {"hasNextPage": more, "endCursor": cursor}, "nodes": nodes}

    def answer(pr):
        return {"repository": {"pullRequest": pr}}

    client = FakeClient(
        answer({"number": 1, "files": files(["a"], True, "c1")}),
        answer({"files": files(["b"], True, "c2")}),
        answer({"files": files(["c"], False)}),
    )
    pr = github.pr_facts(client, "o/r", 1)
    assert [f["path"] for f in pr["files"]["nodes"]] == ["a", "b", "c"]
    assert [v.get("after") for _, v in client.calls] == [None, "c1", "c2"]
    assert github.pr_facts(FakeClient(answer(None)), "o/r", 1) is None
    assert github.pr_facts(FakeClient(answer({"files": None})), "o/r", 1) == {"files": None}


def test_pr_state_merged_count_and_viewer():
    def state(value):
        return {"repository": {"pullRequest": value and {"state": value}}}

    client = FakeClient(state("MERGED"), state("CLOSED"), state(None))
    assert [github.pr_state(client, "o/r", 1) for _ in range(3)] == ["merged", "closed", "closed"]
    client = FakeClient({"search": {"issueCount": 4}})
    assert github.merged_count(client, "o/r", "alice") == 4
    assert client.calls[0][1] == {"q": "repo:o/r is:pr is:merged author:alice"}
    # A login goes into a search query, so it must be a plain login.
    with pytest.raises(ValueError):
        github.merged_count(FakeClient(), "o/r", "a repo:x/y")
    assert github.viewer(FakeClient({"viewer": {"login": "bot"}})) == "bot"


def test_since_in_another_zone(tmp_path):
    path = write_config(tmp_path, 'since = "2026-12-16T01:00:00.5+01:00"\n')
    assert config.load(path).since == "2026-12-16T00:00:00Z"


@pytest.mark.parametrize("since", ["since = 2026-12-16", 'since = "2026-12-16T00:00:00"'])
def test_since_needs_a_zone(tmp_path, since):
    with pytest.raises(SystemExit, match="with a zone"):
        config.load(write_config(tmp_path, since + "\n"))


def test_since_can_be_a_toml_datetime(tmp_path):
    path = write_config(tmp_path, "since = 2026-12-16T01:00:00+01:00\n")
    assert config.load(path).since == "2026-12-16T00:00:00Z"


def test_add_labels():
    client = FakeClient({"repository": {"l0": {"id": "L0"}, "l1": None, "l2": {"id": "L2"}}}, {})
    assert github.add_labels(client, "o/r", "PR_1", ["a", "b", "c"]) == ["b"]
    (query, variables), (mutation, ids) = client.calls
    assert variables == {"owner": "o", "name": "r", "n0": "a", "n1": "b", "n2": "c"}
    assert "mutation" not in query and mutation.startswith("mutation")
    assert ids == {"id": "PR_1", "labels": ["L0", "L2"]}

    client = FakeClient({"repository": {"l0": None}})
    assert github.add_labels(client, "o/r", "PR_1", ["a"]) == ["a"]
    assert len(client.calls) == 1

    client = FakeClient()
    assert github.add_labels(client, "o/r", "PR_1", []) == []
    assert client.calls == []


def test_open_pr_files_pages():
    def pr(number, author, files):
        return {"number": number, "title": "t", "isDraft": number == 2, "author": author,
                "files": files}  # fmt: skip

    def files(paths, total):
        return {"totalCount": total, "nodes": [{"path": p} for p in paths]}

    client = FakeClient(
        page([pr(1, {"login": "a"}, files(["x.rs"], 1))], cursor="c1"),
        page([pr(2, None, None), pr(3, {"login": "b"}, files(["y.rs"], 120))], more=False),
    )
    assert github.open_pr_files(client, "o/r") == [
        {"number": 1, "title": "t", "draft": False, "author": "a", "files": ["x.rs"],
         "files_complete": True},
        {"number": 2, "title": "t", "draft": True, "author": "ghost", "files": [],
         "files_complete": True},
        {"number": 3, "title": "t", "draft": False, "author": "b", "files": ["y.rs"],
         "files_complete": False},
    ]  # fmt: skip
    assert [v for _, v in client.calls] == [
        {"owner": "o", "name": "r", "after": None},
        {"owner": "o", "name": "r", "after": "c1"},
    ]


def test_pull_request_reads_each_page_of_checks():
    def rollup(oid, names, more):
        page = {"pageInfo": {"hasNextPage": more, "endCursor": f"after-{names[-1]}"}}
        nodes = [{"__typename": "StatusContext", "context": n, "state": "SUCCESS"} for n in names]
        commit = {
            "oid": oid,
            "statusCheckRollup": {"state": "SUCCESS", "contexts": page | {"nodes": nodes}},
        }
        return {"commits": {"nodes": [{"commit": commit}]}}

    def answer(pr):
        return {"repository": {"pullRequest": pr}}

    first = answer({"number": 1} | rollup("h", ["a", "b"], True))
    client = FakeClient(first, answer(rollup("h", ["c"], True)), answer(rollup("h", ["d"], False)))
    pr = github.pull_request(client, "o/r", 1)
    contexts = pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]["contexts"]
    assert [n["context"] for n in contexts["nodes"]] == ["a", "b", "c", "d"]
    assert [v.get("after") for _, v in client.calls] == [None, "after-b", "after-c"]
    client = FakeClient(
        answer({"number": 1} | rollup("h", ["a"], True)), answer(rollup("x", ["b"], False))
    )
    with pytest.raises(GraphQLError):
        github.pull_request(client, "o/r", 1)
    assert github.pull_request(FakeClient(answer(None)), "o/r", 1) is None


@pytest.mark.parametrize("name", ["base", "head", "other"])
def test_tree_names_are_unique(tmp_path, name):
    path = write_config(
        tmp_path,
        SINCE
        + f"""
[[repo]]
slug = "o/r"
{FIELD_TAGS}
[[repo.pin]]
name = "other"
slug = "o/p"
package = "p"
tag = "v{{version}}"
[[repo.pin]]
name = "{name}"
slug = "o/p"
package = "p"
tag = "v{{version}}"
""",
    )
    with pytest.raises(SystemExit, match="a pin is named"):
        config.load(path)


@pytest.mark.parametrize(
    "doc",
    [
        'repo = "o/r"',
        'pdfs = ["p"]\nrepo = "o/r"\nref = "main"',
        'repo = "o/r/x"\nref = "main"',
        "pdfs = []",
        'pdfs = ["p"]\nref = "main"',
        'pdfs = ["http://a.example/s.pdf"]',
        'pdfs = ["https://a.example/s.pdf", "https://b.example/s.pdf"]',
        'pdfs = ["https://a.example/"]',
    ],
)
def test_a_doc_needs_repo_and_ref_or_pdfs(tmp_path, doc):
    path = write_config(tmp_path, f'{SINCE}[[doc]]\nname = "d"\ndescription = "D"\n{doc}\n')
    with pytest.raises(SystemExit, match="doc d|same name"):
        config.load(path)
