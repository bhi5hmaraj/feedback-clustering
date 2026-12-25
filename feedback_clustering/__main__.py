"""Command line: `python -m feedback_clustering run | serve | export`."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem
from feedback_clustering.enrich import KINDS, PointSplitter
from feedback_clustering.server import make_server, page
from feedback_clustering.store import RunStore


def read_items(path: Path, text_key: str) -> list[ClusterItem]:
    """Rows of a .csv, .json (a list of objects) or .jsonl file. The other columns become metadata."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            rows = list(csv.DictReader(f))
        elif path.suffix == ".jsonl":
            rows = [json.loads(line) for line in f if line.strip()]
        else:
            rows = json.load(f)
    if rows and text_key not in rows[0]:
        raise SystemExit(f"{path} has no column {text_key!r}. It has: {', '.join(rows[0])}")
    return [
        ClusterItem(i, row[text_key], {k: str(v) for k, v in row.items() if k != text_key and v not in (None, "")})
        for i, row in enumerate(rows)
        if (row[text_key] or "").strip()
    ]


def run(args: argparse.Namespace) -> None:
    from feedback_clustering.agent_sdk import AgentSdkLlm  # these two need the optional extras
    from feedback_clustering.minilm import MiniLmEmbedder

    items = read_items(args.file, args.text)
    llm = AgentSdkLlm(model=args.model)
    config = ClusterConfig(
        source=args.file.name, domain=args.domain, strategy=args.strategy, k=args.k, steer=args.steer,
        rollup_key=args.rollup, concurrency=llm.max_concurrency,
    )  # fmt: skip

    async def fetch(_selector: dict) -> list[ClusterItem]:
        return items

    async def runs() -> None:
        embed, splitter = MiniLmEmbedder(), PointSplitter(domain=args.domain, concurrency=llm.max_concurrency)
        for kind in KINDS if args.split == "apart" else [None]:
            enrich = splitter.only(kind) if kind else splitter if args.split else None
            name = " · ".join(filter(None, [args.name or args.file.name, kind]))
            result = await RunStore(args.runs).run(config, name=name, fetch=fetch, embed=embed, llm=llm, enrich=enrich)
            print(name)
            for theme in result.themes:
                print(f"{theme['count']:5}  {theme['label']}")

    asyncio.run(runs())
    print(f"{llm.calls} LLM calls, about ${llm.cost_usd:.2f} at API prices")


def serve(args: argparse.Namespace) -> None:
    server = make_server(RunStore(args.runs), args.host, args.port)
    print(f"Open http://{args.host}:{server.server_port} (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def export(args: argparse.Namespace) -> None:
    store = RunStore(args.runs)
    ids = args.ids or [r["id"] for r in store.runs() if r["status"] == "done"]
    args.out.write_text(page([store.get(i) for i in ids]), encoding="utf-8")
    print(f"Wrote {len(ids)} runs, with their raw texts, to {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="feedback_clustering")
    commands = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs", type=Path, default=Path("runs"), help="folder of saved runs (default: runs)")

    p = commands.add_parser("run", parents=[common], help="cluster a file with Claude and MiniLM, and save the run")
    p.add_argument("file", type=Path, help=".csv, .json or .jsonl")
    p.add_argument("--text", default="text", help="column with the text (default: text)")
    p.add_argument("--name", default="")
    p.add_argument("--domain", default="user feedback", help="what the texts are, in a few words")
    p.add_argument("--k", type=int, default=12, help="number of themes")
    p.add_argument("--strategy", choices=["induce_assign", "kmeans_name"], default="induce_assign")
    p.add_argument("--steer", help="what the themes should be about")
    p.add_argument(
        "--split", nargs="?", const="together", choices=["together", "apart"],
        help="first split each text into its separate points; 'apart' makes one run each for praise, complaints and requests",
    )  # fmt: skip
    p.add_argument("--rollup", help="column to count inside each theme")
    p.add_argument("--model", default="opus")
    p.set_defaults(do=run)

    p = commands.add_parser("serve", parents=[common], help="open the saved runs in the browser")
    p.add_argument("--host", default="127.0.0.1", help="anyone who can reach it can read the raw texts")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(do=serve)

    p = commands.add_parser("export", parents=[common], help="write the viewer and the runs into one HTML file")
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="*", help="run ids (default: every finished run)")
    p.set_defaults(do=export)

    args = parser.parse_args(argv)
    args.do(args)


if __name__ == "__main__":
    main()
