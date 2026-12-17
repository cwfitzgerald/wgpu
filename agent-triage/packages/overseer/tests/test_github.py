import pytest

from conftest import FakeClient
from triage_mcp.github import GraphQLError
from triage_overseer import config, github

SINCE = "2026-12-16T00:00:00Z"


def test_ready_at():
    pr = {"createdAt": "c", "timelineItems": {"nodes": []}}
    assert github.ready_at(pr) == "c"
    pr["timelineItems"]["nodes"] = [{"createdAt": "r1"}, {"createdAt": "r2"}]
    assert github.ready_at(pr) == "r2"


def node(number, ready, updated, draft=False):
    return {
        "number": number,
        "isDraft": draft,
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": updated,
        "timelineItems": {"nodes": [{"createdAt": ready}]},
    }


def page(nodes, more=True, cursor="c"):
    info = {"hasNextPage": more, "endCursor": cursor}
    return {"repository": {"pullRequests": {"pageInfo": info, "nodes": nodes}}}


def test_ready_prs_pages_until_older_than_since():
    client = FakeClient(
        page(
            [
                node(9, "2026-12-17T00:00:00Z", "2026-12-18T00:00:00Z"),
                node(8, "2026-12-17T00:00:00Z", "2026-12-18T00:00:00Z", draft=True),
                node(3, "2026-12-15T00:00:00Z", "2026-12-17T00:00:00Z"),
            ],
            cursor="c1",
        ),
        page(
            [
                node(5, SINCE, "2026-12-16T01:00:00Z"),
                node(4, "2026-12-01T00:00:00Z", "2026-12-15T00:00:00Z"),
            ],
            cursor="c2",
        ),
    )
    assert github.ready_prs(client, "o/r", SINCE) == [5, 9]
    assert [v["after"] for _, v in client.calls] == [None, "c1"]
    client = FakeClient(page([], more=True))
    assert github.ready_prs(client, "o/r", SINCE) == []
    client = FakeClient(page([node(1, SINCE, SINCE)], more=False))
    assert github.ready_prs(client, "o/r", SINCE) == [1]


def test_ready_prs_with_a_since_in_another_zone(tmp_path):
    (tmp_path / "triage.toml").write_text('since = "2026-12-16T01:00:00.5+01:00"\n')
    since = config.load(tmp_path / "triage.toml").since
    assert since == "2026-12-16T00:00:00Z"
    client = FakeClient(page([node(1, "2026-12-16T00:30:00Z", "2026-12-16T00:30:00Z")], False))
    assert github.ready_prs(client, "o/r", since) == [1]


@pytest.mark.parametrize("since", ["since = 2026-12-16", 'since = "2026-12-16T00:00:00"'])
def test_since_needs_a_zone(tmp_path, since):
    (tmp_path / "triage.toml").write_text(since + "\n")
    with pytest.raises(SystemExit, match="with a zone"):
        config.load(tmp_path / "triage.toml")


def test_since_can_be_a_toml_datetime(tmp_path):
    (tmp_path / "triage.toml").write_text("since = 2026-12-16T01:00:00+01:00\n")
    assert config.load(tmp_path / "triage.toml").since == "2026-12-16T00:00:00Z"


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
    (tmp_path / "triage.toml").write_text(f"""
since = "2026-12-16T00:00:00Z"
[[repo]]
slug = "o/r"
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
""")
    with pytest.raises(SystemExit):
        config.load(tmp_path / "triage.toml")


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
    (tmp_path / "triage.toml").write_text(
        f'since = "2026-12-16T00:00:00Z"\n[[doc]]\nname = "d"\ndescription = "D"\n{doc}\n'
    )
    with pytest.raises(SystemExit):
        config.load(tmp_path / "triage.toml")
