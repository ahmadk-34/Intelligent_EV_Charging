"""Build a self-contained HTML view after recomputing the analysis."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from experiments.analyze_comparison import analyze, publish
from experiments.run_comparison import METHODS, OUTPUT, read


def render(data: dict) -> str:
    """Embed strict JSON without allowing a closing script tag."""
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("Expected a single data slot")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", payload.replace("<", "\\u003c"))


def report(root: Path) -> None:
    """Check every estimate and attach certified daily outcome counts."""
    data = analyze(root)
    if data != read(root / "analysis.json"):
        raise ValueError("Analysis does not reproduce")
    with gzip.open(root / "days.jsonl.gz", "rt", encoding="utf-8") as stream:
        days = [json.loads(line) for line in stream]
    for group in data["loads"]:
        group.pop("daily")
        subset = [d for d in days if d["case"]["load"] == group["load"]]
        group["matches"] = {}
        group["bounds"] = [d["bounds"] for d in subset]
        for name in METHODS:
            matches = Counter()
            for day in subset:
                runs = [r["metrics"] for r in day["traces"].values()
                        if r.get("method") == name]
                for obj in ("economic", "energy"):
                    matches[obj] += all(m[obj + "_outcome"] == "match"
                                        for m in runs)
            group["matches"][name] = matches
    publish(root / "report.html", render(data))
    print("Verified", root / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tabular_step47")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a directory name")
    report(OUTPUT / args.name)
