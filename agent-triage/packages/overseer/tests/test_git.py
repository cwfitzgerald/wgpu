import signal
import subprocess
import threading

import pytest

from triage_overseer import claude, git


def test_a_second_holder_of_the_mirror_lock_waits(tmp_path):
    mirror = tmp_path / "git" / "o-r.git"
    got = threading.Event()

    def second():
        with git.locked(mirror):
            got.set()

    with git.locked(mirror):
        thread = threading.Thread(target=second)
        thread.start()
        assert not got.wait(0.05)
    assert got.wait(5)
    thread.join()


@pytest.mark.parametrize(
    "code,stop,error",
    [
        (-signal.SIGINT, False, claude.Stopped),
        (1, True, claude.Stopped),
        (1, False, subprocess.CalledProcessError),
    ],
)
def test_only_a_fetch_that_ctrl_c_stopped_raises_stopped(tmp_path, monkeypatch, code, stop, error):
    """A fetch that dies from SIGINT, or fails while `claude.STOP` is set, raises `Stopped`."""

    def run(git_dir, *args, **kwargs):
        if args[0] == "fetch":
            raise subprocess.CalledProcessError(code, ["git", "fetch"])

    monkeypatch.setattr(git, "run", run)
    monkeypatch.setattr(claude, "STOP", threading.Event())
    if stop:
        claude.STOP.set()
    with pytest.raises(error):
        git.fetch(tmp_path / "o-r.git", "https://github.com/o/r.git", [])
