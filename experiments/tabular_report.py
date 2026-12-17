"""Audit a complete Step 4.6 run and publish its local interactive report."""

import argparse
import json
from pathlib import Path

from experiments.run_tabular_study import OUTPUT
from experiments.tabular_analysis import analyze


def render(data: str) -> str:
    """Embed strict JSON safely inside a non-executable script element."""
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__STUDY__") != 1:
        raise ValueError("Invalid report template")
    return template.replace("__STUDY__", data.replace("<", "\\u003c"))


def publish(root: Path, *, replay: bool = False) -> None:
    """Allow repeat verification without replacing any prior evidence."""
    data = json.dumps(analyze(root, replay=replay), allow_nan=False)
    outputs = {"analysis.json": data, "report.html": render(data)}
    for name, body in outputs.items():
        path = root / name
        if path.exists() and path.read_bytes() != body.encode():
            raise FileExistsError(f"Different existing output at {path}")
    for name, body in outputs.items():
        path = root / name
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(body)
    print("Verified", root / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tabular_step46")
    parser.add_argument("--replay", action="store_true",
                        help="Reload models and reproduce all frozen days")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a study directory name")
    publish(OUTPUT / args.name, replay=args.replay)
