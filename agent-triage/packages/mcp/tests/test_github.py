import httpx
import pytest

from triage_mcp import github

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

    client = github.ReadClient("secret")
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
