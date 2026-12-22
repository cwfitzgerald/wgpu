import pytest

from conftest import FakeClient
from triage_mcp.github import GraphQLError
from triage_overseer import github


def page(nodes, more=True, cursor="c"):
    info = {"hasNextPage": more, "endCursor": cursor}
    return {"repository": {"pullRequests": {"pageInfo": info, "nodes": nodes}}}


def test_open_prs_reads_each_page():
    a = {"id": "PR_1", "number": 1, "isDraft": False, "updatedAt": "u"}
    b = {"id": "PR_2", "number": 2, "isDraft": True, "updatedAt": "u"}
    client = FakeClient(page([a], cursor="c1"), page([b], more=False))
    assert github.open_prs(client, "o/r") == [a, b]
    assert [v["after"] for _, v in client.calls] == [None, "c1"]


def test_labels_reads_each_page():
    def labels(nodes, more, cursor="c"):
        info = {"hasNextPage": more, "endCursor": cursor}
        return {"repository": {"labels": {"pageInfo": info, "nodes": nodes}}}

    a, b = {"name": "bug", "color": "d73a4a"}, {"name": "docs", "color": "0075ca"}
    client = FakeClient(labels([a], True, "c1"), labels([b], False))
    assert github.labels(client, "o/r") == [a, b]
    assert client.calls == [
        (github.LABELS, {"owner": "o", "name": "r", "after": None}),
        (github.LABELS, {"owner": "o", "name": "r", "after": "c1"}),
    ]


def files(paths, more, cursor="c"):
    nodes = [{"path": p, "additions": 1, "deletions": 0} for p in paths]
    return {"pageInfo": {"hasNextPage": more, "endCursor": cursor}, "nodes": nodes}


def answer(pr):
    return {"repository": {"pullRequest": pr}}


def test_pr_facts_reads_each_page_of_files():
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


def test_prs_facts_reads_many_prs_in_one_request():
    nodes = [
        {"number": 1, "files": files(["a"], False)},
        None,
        {"number": 3, "files": files(["b"], True, "c1")},
    ]
    client = FakeClient({"nodes": nodes}, answer({"files": files(["c"], False)}))
    out = github.prs_facts(client, "o/r", ["PR_1", "PR_2", "PR_3"])
    # A PR that does not exist is None. A PR with more files gets its next pages.
    assert out[1] is None
    assert [[f["path"] for f in pr["files"]["nodes"]] for pr in (out[0], out[2])] == [
        ["a"],
        ["b", "c"],
    ]
    assert client.calls == [
        (github.FACTS_BY_ID, {"ids": ["PR_1", "PR_2", "PR_3"]}),
        (github.FILES, {"owner": "o", "name": "r", "number": 3, "after": "c1"}),
    ]


def test_pr_state_and_viewer():
    def state(value):
        return {"repository": {"pullRequest": value and {"state": value}}}

    client = FakeClient(state("MERGED"), state("CLOSED"), state(None))
    assert [github.pr_state(client, "o/r", 1) for _ in range(3)] == ["merged", "closed", "closed"]
    client = FakeClient({"nodes": [{"state": "MERGED"}, None, {"state": "OPEN"}]})
    assert github.pr_states(client, ["a", "b", "c"]) == ["merged", "closed", "open"]
    assert client.calls == [(github.STATES, {"ids": ["a", "b", "c"]})]
    assert github.viewer(FakeClient({"viewer": {"login": "bot"}})) == "bot"


def test_merged_counts():
    client = FakeClient({"c0": {"issueCount": 4}, "c2": {"issueCount": 0}})
    # A login goes into a search query, so it must be a plain login.
    assert github.merged_counts(client, "o/r", ["alice", "a repo:x/y", "Bob-2"]) == [4, None, 0]
    # The query text is fixed. Each unused search is off.
    assert client.calls == [
        (
            github.COUNTS,
            {
                "q0": "repo:o/r is:pr is:merged author:alice",
                "u0": True,
                "q2": "repo:o/r is:pr is:merged author:Bob-2",
                "u2": True,
            },
        )
    ]
    assert github.COUNTS.count("search(") == github.COUNT_BATCH
    client = FakeClient()
    assert github.merged_counts(client, "o/r", ["a b"]) == [None]
    assert client.calls == []
    with pytest.raises(ValueError):
        github.merged_counts(client, "o/r", ["a"] * (github.COUNT_BATCH + 1))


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


def test_describe_label_sets_only_the_description():
    client = FakeClient({})
    github.describe_label(client, "L0", "Text.")
    [(mutation, variables)] = client.calls
    assert "updateLabel(input: { id: $id, description: $description })" in mutation
    assert variables == {"id": "L0", "description": "Text."}


def test_pr_labels():
    nodes = {"nodes": [{"name": "a"}, {"name": "b"}]}
    client = FakeClient({"node": {"labels": nodes}}, {"node": None})
    assert github.pr_labels(client, "PR_1") == ["a", "b"]
    assert github.pr_labels(client, "PR_1") == []
    assert client.calls[0] == (github.PR_LABELS, {"id": "PR_1"})
    assert "mutation" not in github.PR_LABELS


def test_pull_request_reads_each_page_of_checks():
    def rollup(oid, names, more):
        page = {"pageInfo": {"hasNextPage": more, "endCursor": f"after-{names[-1]}"}}
        nodes = [{"__typename": "StatusContext", "context": n, "state": "SUCCESS"} for n in names]
        commit = {
            "oid": oid,
            "statusCheckRollup": {"state": "SUCCESS", "contexts": page | {"nodes": nodes}},
        }
        return {"commits": {"nodes": [{"commit": commit}]}}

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


def test_referenced_reads_each_repository_in_one_request():
    issue = {"__typename": "Issue", "title": "A", "issueState": "CLOSED"}
    pr = {"__typename": "PullRequest", "title": "B", "prState": "OPEN", "isDraft": True}
    client = FakeClient(
        {"repository": {"i0": issue, "i1": None, "i2": pr}},
        {"repository": {"i0": issue}},
    )
    refs = [("o/r", 3), ("o/r", 4), ("o/s", 1), ("o/r", 5)]
    assert github.referenced(client, refs) == [
        {"repo": "o/r", "number": 3, "kind": "issue", "state": "closed", "title": "A"},
        {"repo": "o/s", "number": 1, "kind": "issue", "state": "closed", "title": "A"},
        {"repo": "o/r", "number": 5, "kind": "pr", "state": "open", "draft": True, "title": "B"},
    ]
    [(query, first), (_, second)] = client.calls
    assert first == {"owner": "o", "name": "r", "n0": 3, "n1": 4, "n2": 5}
    assert second == {"owner": "o", "name": "s", "n0": 1}
    assert "i2: issueOrPullRequest(number: $n2)" in query and "mutation" not in query
