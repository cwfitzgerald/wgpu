import httpx
import pytest

from conftest import FakeClient
from triage_mcp import github
from triage_overseer import config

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


LOG_API = "https://api.github.com/repos/o/r/actions/jobs/42/logs"
SIGNED = "https://logs.example.net/job?sig=s"


@pytest.fixture
def log_client(monkeypatch):
    """A client whose API requests go to `api` and whose log downloads go to `log`.

    Return `(client, answers, requests)`: set `answers["api"]` and `answers["log"]` to
    functions of the request that return a response.
    """
    answers, requests = {}, []

    def transport(kind):
        def handle(request):
            requests.append(request)
            return answers[kind](request)

        return httpx.MockTransport(handle)

    client = github.Client("secret")
    client.http = httpx.Client(headers=client.http.headers, transport=transport("api"))
    plain = httpx.Client(transport=transport("log"))
    # `job_log_tail` downloads the log with `httpx.stream`, so with a new client and no token.
    monkeypatch.setattr(httpx, "stream", lambda method, url, **kw: plain.stream(method, url, **kw))
    return client, answers, requests


def redirect(location):
    return lambda request: httpx.Response(302, headers={"location": location})


def test_job_log_tail(log_client):
    client, answers, requests = log_client
    answers["api"] = redirect(SIGNED)
    answers["log"] = lambda request: httpx.Response(200, content=iter([b"abc", b"def", b"gh"]))
    assert github.job_log_tail(client, "o/r", 42, 4) == b"efgh"
    api, log = requests
    assert str(api.url) == LOG_API and api.headers["authorization"] == "bearer secret"
    assert str(log.url) == SIGNED and "authorization" not in log.headers


@pytest.mark.parametrize(
    "answer",
    [
        lambda request: httpx.Response(200, text="log"),
        lambda request: httpx.Response(404),
        redirect("http://logs.example.net/job"),
        redirect("/relative"),
    ],
)
def test_job_log_tail_needs_an_https_redirect(log_client, answer):
    client, answers, requests = log_client
    answers["api"] = answer
    with pytest.raises(ValueError, match="no log"):
        github.job_log_tail(client, "o/r", 42, 4)
    assert len(requests) == 1


def test_job_log_tail_follows_no_redirect_and_stops_at_the_limit(log_client, monkeypatch):
    client, answers, requests = log_client
    answers["api"] = redirect(SIGNED)
    answers["log"] = redirect("https://evil.example/")
    with pytest.raises(httpx.HTTPStatusError):
        github.job_log_tail(client, "o/r", 42, 4)
    assert len(requests) == 2

    sent = []

    def chunks():
        for _ in range(100):
            sent.append(1)
            yield b"x" * 4

    monkeypatch.setattr(github, "LOG_DOWNLOAD_LIMIT", 10)
    answers["log"] = lambda request: httpx.Response(200, content=chunks())
    with pytest.raises(ValueError, match="too large"):
        github.job_log_tail(client, "o/r", 42, 4)
    assert len(sent) == 3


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
    with pytest.raises(github.GraphQLError):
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
