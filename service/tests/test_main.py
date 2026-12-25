"""The command line, in processes of its own."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
from feedback_clustering.cluster_core import Assignment, Theme
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, shape_result
from feedback_clustering.store import RunStore


@pytest.fixture
def serve(database_url, env, tmp_path):
    """`serve("--no-worker")` starts the server on a free port and gives (process, url)."""
    started = []

    def start(*args: str):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        command = [sys.executable, "-m", "clustering_service", "serve", "--port", str(port), *args]
        with (tmp_path / "log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, env=dict(os.environ))
        started.append(process)
        url = f"http://localhost:{port}"
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=5).close()
                return process, url
            except OSError:
                if process.poll() is not None:
                    break
                time.sleep(0.1)
        pytest.fail((tmp_path / "log").read_text())

    yield start
    for process in started:
        process.kill()
        process.wait()


@pytest.mark.parametrize("args", [(), ("--no-worker",)])
def test_the_server_starts_and_stops(serve, args):
    process, _ = serve(*args)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=10) in (0, -signal.SIGTERM)


def test_without_a_database_it_says_what_is_missing():
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    got = subprocess.run(
        [sys.executable, "-m", "clustering_service", "migrate"], env=env, capture_output=True, text=True, check=False
    )
    assert got.returncode == 2 and "DATABASE_URL" in got.stderr


async def test_the_old_runs_come_in_once(db, tmp_path):
    items = [ClusterItem(0, "good coffee")]
    result = shape_result(
        ClusterConfig(), "hash", items, [Theme("Coffee", "")], [Assignment("Coffee", {"Coffee": 1}, 1)]
    )
    RunStore(tmp_path).save(ClusterConfig(), items, result, "Old run")
    command = [sys.executable, "-m", "clustering_service", "import-runs", str(tmp_path), "--project", "Old"]
    for _ in range(2):
        process = await asyncio.create_subprocess_exec(*command, stdout=subprocess.PIPE)
        await process.communicate()
        assert process.returncode == 0
        assert [tuple(r) for r in await db.fetch("SELECT name, status FROM runs")] == [("Old run", "done")]


@pytest.mark.skipif(not os.environ.get("RUN_BROWSER_TESTS"), reason="needs node with Playwright: RUN_BROWSER_TESTS=1")
@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_the_whole_way_in_a_browser(serve, db, size):
    _, url = serve()
    script = os.path.join(os.path.dirname(__file__), "browser.cjs")
    command = ["node", script, url, size, *filter(None, [os.environ.get("PICTURES")])]
    got = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    assert got.returncode == 0, got.stdout + got.stderr
