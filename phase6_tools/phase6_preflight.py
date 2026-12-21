"""Read-only Phase 6 inventory and precision calibration (no reserved data)."""
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean

ROOT = Path("results/demonstrations/deep_amended")
ANCHORS = {
    "selection": "323a8a6744e8d92b6e8059fd2b01cd8812bbfe5c72dc437f7f6cde3459cb3b0a",
    "confirmation": "58fcd2fd3d2ee82b2c03a7e2f48fe466296fbf6150d1b7c8eb4431a2c0d05587",
    "outcomes": "faa8b9c5b7fad7759693d8e5ef2188cb5f5cb898dd89d8f2f673692bac3f49ce",
}
SIZES = (2, 3, 6)
DAYS = list(range(70300, 70364))  # Phase 5 nominal confirmation only
METRICS = ("return_CU", "bill_CU", "unserved_kWh", "missed_sessions")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sealed(name, expected=None):
    path = ROOT / (name + ".json")
    h = digest(path)
    require(h == (ROOT / (name + ".sha256")).read_text().strip(),
            "Checksum mismatch: " + name)
    require(expected is None or h == expected, "Historical digest mismatch: " + name)
    return load(path), h


def audit_panel(rows):
    require([r["seed"] for r in rows] == DAYS, "Wrong Phase 5 validation panel")
    for r in rows:
        require(r["capacity_violations"] == 0, "Grid violation")
        require(len(r["actions"]) == 96, "Wrong day length")
        require(math.isclose(r["cumulative_reward"],
                             -r["electricity_cost"] - 5 * r["unmet_kwh"],
                             rel_tol=1e-9, abs_tol=1e-7), "Reward mismatch")


def values(row):
    return (row["cumulative_reward"], row["electricity_cost"],
            row["offered_requested_kwh"] - row["battery_gain_kwh"],
            row["offered"] - row["completed"])


def main():
    require(ROOT.is_dir(), "Run from the project root.")
    selected, sh = sealed("selection", ANCHORS["selection"])
    require(selected["selected"] == {"dqn": "C01", "double_dqn": "C01"},
            "Unexpected selection")
    conf, ch = sealed("confirmation", ANCHORS["confirmation"])
    outcomes, oh = sealed("outcomes", ANCHORS["outcomes"])
    require(conf["parent"] == sh and outcomes["parent"] == ch, "Ledger linkage mismatch")
    jobs = {j["name"]: j for j in conf["jobs"]}
    inventory = []
    panels = {}
    failed = []
    for a in ("dqn", "double_dqn"):
        for n in (1, 2, 3, 6):
            for j in range(5):
                name = f"confirm-{a}-C01-{n}-{j}"
                record, h = sealed(name, outcomes["fits"][name])
                require(record["stage"] == ch and record["job"] == jobs[name],
                        "Assignment drift: " + name)
                path = ROOT / name
                require(set(record["files"]) == {p.name for p in path.iterdir()},
                        "File set drift: " + name)
                for file, expected in record["files"].items():
                    require(digest(path / file) == expected, "Corrupt artifact: " + name + "/" + file)
                if record["failure"]:
                    require(name in outcomes["failed"] and not (path / "nominal.json").exists(),
                            "Failure record drift: " + name)
                    failed.append(name)
                    continue
                require(name not in outcomes["failed"] and record["days"] == 768,
                        "Incomplete confirmation: " + name)
                data = load(path / "data.json")
                require(len(data["history"]) == 768, "Training record incomplete")
                panel = data["reviews"]["nominal"]
                audit_panel(panel)
                panels[a, n, j] = panel
                inventory.append({"name": name, "sha256": record["files"]["nominal.json"],
                                  "manifest": h, "evaluation_seed": record["seeds"]["evaluation"],
                                  "config": record["job"]["config"]})
    require(len(inventory) == 39 and len(failed) == 1, "Unexpected C01 completion counts")
    require(all((a,n,j) in panels for a in ("dqn","double_dqn") for n in SIZES for j in range(5)),
            "Primary or secondary shared-grid panel incomplete")
    print("Verified C01 models:", len(inventory), flush=True)
    print("Historical failure:", failed[0], flush=True)

    # Read only the 64 already evaluated nominal confirmation days.
    # Cross the same scenario and training-block resampling indices across sizes.
    diffs = [[[0.0]*4 for _ in DAYS] for _ in range(5)]
    baseline_hashes = {}
    for n in SIZES:
        baseline, bh = sealed(f"baseline_{n}_nominal")
        baseline_hashes[str(n)] = bh
        rows = baseline["LST"][0]["rows"]
        audit_panel(rows)
        for j in range(5):
            for a in ("dqn","double_dqn"):
                for i,(r,b) in enumerate(zip(panels[a,n,j],rows,strict=True)):
                    require(r["inputs"] == b["inputs"], "Unmatched validation inputs")
                    if a == "double_dqn":
                        for k,(v,w) in enumerate(zip(values(r),values(b),strict=True)):
                            diffs[j][i][k] += (v-w)/(n*len(SIZES))
    point = [fmean(d[k] for block in diffs for d in block) for k in range(4)]
    rng = random.Random(61001)
    draws = [[] for _ in METRICS]
    for _ in range(2000):
        bs = [rng.randrange(5) for _ in range(5)]
        ds = [rng.randrange(len(DAYS)) for _ in DAYS]
        totals = [0.0]*4
        for j in bs:
            for i in ds:
                row = diffs[j][i]
                for k in range(4):
                    totals[k] += row[k]
        for k in range(4):
            draws[k].append(totals[k]/(5*len(DAYS)))
    estimates = {}
    print("Development-only precision (Double DQN - LST, per charger-day):")
    for k,key in enumerate(METRICS):
        x = sorted(draws[k])
        ci = [x[49], x[1949]]
        estimates[key] = {"point":point[k],"low":ci[0],"high":ci[1]}
        print(f"  {key}: {point[k]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    report = {"scope":"Phase 5 nominal confirmation only; no reserved scenarios",
              "anchors":ANCHORS,"models":inventory,"historical_failed":failed,
              "baseline_hashes":baseline_hashes,"development_precision":estimates,
              "bootstrap_repeats":2000,"bootstrap_seed":61001}
    out = Path("phase6_preflight_report.json")
    # Never overwrite an earlier report.
    if out.exists():
        n = 1
        while Path(f"phase6_preflight_report_{n}.json").exists():
            n += 1
        out = Path(f"phase6_preflight_report_{n}.json")
    with out.open("x", encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print("Report:", out)
    print("PREFLIGHT OK - no held-out scenarios accessed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PREFLIGHT STOP:", type(exc).__name__, str(exc))
        raise SystemExit(1)
