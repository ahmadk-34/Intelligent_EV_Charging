"""Independent raw totals and scalar paired-bootstrap checks. No fits."""

from collections import defaultdict
from math import fsum, isclose
from random import Random
from statistics import fmean, stdev

from ev_charging import provenance
from experiments.amended_evidence import OUT, legacy, locked, read, require, session
from experiments.balanced_plan import ROOT

R = "cumulative_reward"
B = "electricity_cost"
RATIOS = {
    "admitted_fulfillment": ("battery_gain_kwh", "admitted_requested_kwh"),
    "all_offer_fulfillment": ("battery_gain_kwh", "offered_requested_kwh"),
    "admitted_completion_rate": ("completed", "admitted"),
    "all_offer_completion_rate": ("completed", "offered"),
    "utilization": ("active", "opportunities"),
}


def same(a, b):
    require(a == b or (a is not None and b is not None and
                       isclose(a, b, rel_tol=1e-10, abs_tol=1e-9)), f"{a} != {b}")


def scalar(rows: list, key: str):
    if key in RATIOS:
        x, y = RATIOS[key]
        den = fsum(r[y] for r in rows)
        return fsum(r[x] for r in rows)/den if den else None
    return fmean(r[key] for r in rows)


def raw(name: str) -> dict:
    if (ROOT/name).exists():
        path, = (ROOT/name).glob("*/data.json")
    else:
        path = OUT/name/"data.json"
    return read(path)


def check_selection(data: dict) -> None:
    """Recompute mean and sample SD directly across final frozen days."""
    for s, label in enumerate(("screen", "finalist")):
        for a, ranking in data["ledger"][s].items():
            for row in ranking:
                scores = []
                for j in range(s+2):
                    scores.append(fmean(
                        r[R]/n for n in (2, 3)
                        for r in raw(f"{label}-{a}-{row['code']}-{n}-{j}")["reviews"]["nominal"]
                    ))
                same(fmean(scores), row["score"])
                same(stdev(scores), row["sd"])


def quantiles(draws: list[float], ref: dict) -> None:
    draws.sort()
    same(draws[249], ref["low"])
    same(draws[9749], ref["high"])


def verify() -> None:
    legacy()
    data = locked("analysis")
    check_selection(data)
    provenance.verify(locked("analysis_source"))
    provenance.verify(locked("continuation")["source"])
    report = locked("report")
    require(report["analysis"] == provenance.digest(OUT/"analysis.json")
            and report["html"] == provenance.digest(OUT/"report.html"), "Report drift")
    provenance.verify(locked("report_source"))
    require(report["script"] == provenance.digest(OUT.parents[2]/"experiments/amended_report.js"),
            "Script drift")
    cells = defaultdict(lambda: defaultdict(dict))
    failures = set(locked("outcomes")["failed"])
    for job in locked("confirmation")["jobs"]:
        name = job["name"]
        if name in failures:
            continue
        key = ("Double " if job["algorithm"] == "double_dqn" else "DQN ")+job["code"]
        for load, rows in raw(name)["reviews"].items():
            cells[job["n"], load][key][job["j"]] = rows
    checked = comparisons = 0
    for load in ("nominal", "low", "high"):
        for n in (1, 2, 3, 6):
            cell = data["cells"][f"{n}-{load}"]
            blocks = cells[n, load]
            for method, reps in locked(f"baseline_{n}_{load}").items():
                blocks[method] = {j: r["rows"] for j, r in enumerate(reps)}
            if load == "nominal":
                for method, reps in cells[n, "half"].items():
                    blocks[method+" half"] = reps
            values = {}
            for name, stats in cell["stats"].items():
                require(sorted(blocks[name]) == stats["ids"], "Wrong blocks")
                rows = [r for p in blocks[name].values() for r in p]
                if not rows:
                    continue
                values[name] = {}
                for k, item in stats["metrics"].items():
                    point = scalar(rows, k)
                    same(point, item["ci"]["point"])
                    values[name][k] = point
                    checked += 1
            for tag, pair in cell["pairs"].items():
                a, b = tag.split(" | ")
                if not (cell["stats"][a]["complete"] and cell["stats"][b]["complete"]):
                    require(pair is None, "Incomplete inference")
                    continue
                for k, item in pair["metrics"].items():
                    left, right = values[a][k], values[b][k]
                    same(None if left is None or right is None else left-right, item["point"])
                eligible = all(pair["metrics"][k]["low"] is not None
                               and pair["metrics"][k]["low"] >= -.02
                               and pair["metrics"][k]["high"] <= .02
                               for k in ("admitted_completion_rate", "admitted_fulfillment"))
                require(pair["saving"] == (eligible and pair["metrics"][B]["high"] < 0),
                        "Service-rule drift")
                comparisons += 1
    print("Verified summary cells and paired comparisons", checked, comparisons)
    # Direct indexing and Python RNG, independent of the tensor weight routine.
    rng = Random(570709)
    matrices = {}
    for n in (1, 2, 3, 6):
        groups = cells[n, "nominal"]
        if all(len(groups[k]) == 5 for k in ("Double C00", "DQN C00")):
            matrices[n] = [[(groups["Double C00"][j][i][R]-groups["DQN C00"][j][i][R])/n
                            for i in range(64)] for j in range(5)]
    complete = all(n in matrices for n in (2, 3, 6))
    require(complete == (data["primary"] is not None), "Primary eligibility")
    if complete:
        matrices[0] = [[fmean(matrices[n][j][i] for n in (2, 3, 6))
                        for i in range(64)] for j in range(5)]
    draws = defaultdict(list)
    for _ in range(10000):
        js = [rng.randrange(5) for _ in range(5)]
        ids = [rng.randrange(64) for _ in range(64)]
        for n, mat in matrices.items():
            draws[n].append(fsum(mat[j][i] for j in js for i in ids)/320)
    for n, mat in matrices.items():
        ref = (data["cells"][f"{n}-nominal"]["pairs"]["Double C00 | DQN C00"]["metrics"][R]
               if n else data["primary"])
        same(fmean(v for row in mat for v in row)*(n or 1), ref["point"])
        quantiles([x*(n or 1) for x in draws[n]], ref)
    print("Scalar nominal bootstrap verified", sorted(matrices), data["primary"])
    secondary(cells, data)


def secondary(cells, data):
    """Independently check every complete selected vs LST interval on all loads."""
    rng = Random(570709)
    checked = 0
    for load, count in (("nominal", 64), ("low", 32), ("high", 32)):
        samples = [([rng.randrange(5) for _ in range(5)],
                    [rng.randrange(count) for _ in range(count)])
                   for _ in range(10000)]
        for n in (1, 2, 3, 6):
            cell = data["cells"][f"{n}-{load}"]
            rows = cells[n, load]
            for a in data["selected"]:
                pair = cell["pairs"][a+" | LST"]
                if pair is None:
                    continue
                for key in (R, B, "admitted_fulfillment", "admitted_completion_rate"):
                    # Matching inputs give equal denominators for both policies.
                    x, y = RATIOS.get(key, (key, None))
                    ref = rows["LST"][0]
                    numerator = []
                    for j in range(5):
                        if y:
                            require(all(r[y] == u[y] for r, u in
                                        zip(rows[a][j], ref, strict=True)), "Demand")
                        numerator.append([r[x]-u[x] for r, u in zip(rows[a][j], ref)])
                    values = []
                    for js, ids in samples:
                        den = 5*(sum(ref[i][y] for i in ids) if y else count)
                        if den:
                            values.append(fsum(numerator[j][i] for j in js
                                               for i in ids)/den)
                    bounds = pair["metrics"][key]
                    require(bounds["missing"] == 10000-len(values), "Missing draws")
                    if len(values) == 10000:
                        quantiles(values, bounds)
                    else:
                        require(bounds["low"] is bounds["high"] is None, "Undefined CI")
                    checked += 1
    print("Scalar selected vs LST interval checks", checked)


if __name__ == "__main__":
    with session():
        verify()
