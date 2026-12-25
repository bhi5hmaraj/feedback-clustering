import json
import threading
import urllib.error
import urllib.request

import pytest

from feedback_clustering import __main__ as cli
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, ClusterResult, run_clustering
from feedback_clustering.server import make_server, page
from feedback_clustering.store import RunStore, record_run

TEXTS = ["add pdf export", "</script><script>alert(1)</script>", "export to csv"]


async def fetch(_selector):
    return [ClusterItem(i, t, {"app": "web"}) for i, t in enumerate(TEXTS)]


async def embed(text):
    return [float(len(text)), 1.0]


async def llm(_prompt, schema=None):
    if schema.__name__ == "ThemesSchema":
        return '{"themes": [{"label": "Export", "description": "Get data out"}]}'
    return '{"labels": [{"label": "Export", "prob": 0.9}]}'


async def test_a_run_is_saved_with_its_raw_texts_and_steps(tmp_path):
    store = RunStore(tmp_path / "runs")
    result = await store.run(ClusterConfig(k=1), name="Demo", fetch=fetch, embed=embed, llm=llm)
    plain = await run_clustering(ClusterConfig(k=1), fetch=fetch, embed=embed, llm=llm)
    assert result == plain  # the recorder changes nothing

    [head] = store.runs()
    assert (head["name"], head["status"], head["summary"]) == ("Demo", "done", plain.summary)
    assert "items" not in head
    record = store.get(head["id"])
    assert [i["text"] for i in record["items"]] == TEXTS
    assert ClusterResult.from_results(record["inputs_hash"], record["summary"], record["results"]) == plain
    assert [(s["stage"], s["llm_calls"]) for s in record["steps"]] == [
        ("fetching", 0),
        ("embedding", 0),
        ("inducing", 1),
        ("assigning", 3),
    ]
    assert [e["schema"] for e in record["examples"]] == ["ThemesSchema", "AssignmentSchema"]
    assert [p.suffix for p in (tmp_path / "runs").iterdir()] == [".json"]


async def test_a_run_can_be_read_while_it_works(tmp_path):
    store, seen = RunStore(tmp_path), []

    async def watching_llm(prompt, schema=None):
        [head] = store.runs()
        seen.append((head["status"], head["steps"][-1]["stage"], len(store.get(head["id"])["items"])))
        return await llm(prompt, schema)

    await store.run(ClusterConfig(k=1), fetch=fetch, embed=embed, llm=watching_llm)
    assert seen[0] == ("running", "inducing", 3) and seen[-1] == ("running", "assigning", 3)


async def test_a_failed_run_keeps_its_error_and_texts(tmp_path):
    async def broken(_prompt, _schema=None):
        raise RuntimeError("no credit")

    with pytest.raises(RuntimeError):
        await RunStore(tmp_path).run(ClusterConfig(k=1), fetch=fetch, embed=embed, llm=broken)
    [head] = RunStore(tmp_path).runs()
    assert (head["status"], head["error"]) == ("failed", "RuntimeError: no credit")
    assert len(RunStore(tmp_path).get(head["id"])["items"]) == 3


@pytest.fixture
async def served(tmp_path):
    store = RunStore(tmp_path / "runs")
    config = ClusterConfig(k=1, source="demo")
    run_id = store.save(config, await fetch({}), await run_clustering(config, fetch=fetch, embed=embed, llm=llm))
    (tmp_path / "secret.json").write_text("{}")
    server = make_server(store, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", run_id, store
    server.shutdown()
    server.server_close()


def _get(url, **headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as r:
        return r.read().decode()


async def test_the_server_gives_the_page_and_the_runs(served):
    url, run_id, store = served
    assert _get(url) == page()
    assert json.loads(_get(f"{url}/api/runs")) == store.runs()
    assert json.loads(_get(f"{url}/api/runs/{run_id}")) == store.get(run_id)


@pytest.mark.parametrize("path", ["/api/runs/none", "/api/runs/../secret", "/api/runs/%2e%2e%2fsecret", "/viewer.html"])
async def test_the_server_gives_nothing_else(served, path):
    with pytest.raises(urllib.error.HTTPError, match="404"):
        _get(served[0] + path)


async def test_a_local_server_refuses_another_host_name(served):
    with pytest.raises(urllib.error.HTTPError, match="403"):
        _get(f"{served[0]}/api/runs", Host="evil.example")


async def test_export_writes_one_file_that_no_text_can_break(served, tmp_path):
    _, run_id, store = served
    out = tmp_path / "out.html"
    cli.main(["export", str(out), "--runs", str(store.folder)])
    html = out.read_text()
    assert "<script>alert(1)" not in html
    data = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(data) == [store.get(run_id)]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("a.csv", "comment,stars\nGood raft,5\n ,1\n"),
        ("a.json", '[{"comment": "Good raft", "stars": 5}, {"comment": null}]'),
        ("a.jsonl", '{"comment": "Good raft", "stars": 5}\n\n{"comment": ""}\n'),
    ],
)
def test_read_items(tmp_path, name, content):
    (tmp_path / name).write_text(content)
    assert cli.read_items(tmp_path / name, "comment") == [ClusterItem(0, "Good raft", {"stars": "5"})]
    with pytest.raises(SystemExit, match="no column 'text'"):
        cli.read_items(tmp_path / name, "text")


@pytest.mark.parametrize(("split", "names"), [([], ["a.csv"]), (["--split"], ["a.csv"]), (["--split", "apart"], None)])
def test_the_command_line_makes_one_run_or_one_for_each_kind(tmp_path, monkeypatch, split, names):
    from feedback_clustering import agent_sdk, minilm

    class Llm:
        max_concurrency, calls, cost_usd = 2, 0, 0.0

        def __init__(self, model):
            pass

        async def __call__(self, prompt, schema=None):
            return '{"points": []}' if schema.__name__ == "PointsSchema" else await llm(prompt, schema)

    monkeypatch.setattr(agent_sdk, "AgentSdkLlm", Llm)
    monkeypatch.setattr(minilm, "MiniLmEmbedder", lambda: embed)
    (tmp_path / "a.csv").write_text("text\nadd pdf export\n")
    cli.main(["run", str(tmp_path / "a.csv"), "--runs", str(tmp_path / "runs"), *split])
    heads = RunStore(tmp_path / "runs").runs()
    assert {h["status"] for h in heads} == {"done"}
    assert sorted(h["name"] for h in heads) == (names or ["a.csv · complaint", "a.csv · praise", "a.csv · request"])


async def test_record_run_writes_the_same_steps_to_any_place():
    seen = []

    async def write(record):
        seen.append((record["status"], len(record["steps"])))
        last.update(record)

    last = {}
    result = await record_run(ClusterConfig(k=1), fetch=fetch, embed=embed, llm=llm, write=write, name="Demo")
    assert seen == [("running", 1), ("running", 2), ("running", 3), ("running", 4), ("done", 4)]
    assert (last["name"], last["results"]) == ("Demo", result.to_results())


async def test_record_run_stops_when_a_write_fails():
    calls = []

    async def write(record):
        if record["steps"][-1]["stage"] == "inducing":
            raise RuntimeError("the lease is gone")

    async def counting_llm(prompt, schema=None):
        calls.append(prompt)
        return await llm(prompt, schema)

    with pytest.raises(RuntimeError, match="the lease is gone"):
        await record_run(ClusterConfig(k=1), fetch=fetch, embed=embed, llm=counting_llm, write=write)
    assert calls == []
