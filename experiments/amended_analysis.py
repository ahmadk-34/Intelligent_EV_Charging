"""Verify and summarize every assignment, including incomplete panels."""

from collections import Counter, defaultdict
from math import isclose
from random import Random
from statistics import fmean

from ev_charging import provenance
from ev_charging.agents.network import NetworkSpec
from ev_charging.deep_episode import station
from ev_charging.evaluation.deep_frozen import FrozenPolicy
from ev_charging.evaluation.frozen import episode_record
from ev_charging.recording import run_episode
from experiments.amended_evidence import (
    OUT, ROOT, fingerprint, legacy, locked, read, require, seal, session,
)
from experiments.amended_run import JOB, LEARNERS, eligibility, verified
from experiments.balanced_analysis import (
    C00, account, audit, certificates, checked, curve,
)
from experiments.balanced_plan import BANK, LOADS, SIZES, VALID, Job, advance, jobs
from experiments.balanced_scoring import BASE, panel
from experiments.balanced_stats import (
    METRICS, REWARD, contrast, estimates, interval, mean, summary, weights,
)
from experiments.forensic_c06 import OUTPUT
from experiments.stability_v2 import records
from tests.check_torch_environment import configure, verified_manifest


def title(algo: str, code: str) -> str:
    return ("DQN " if algo == "dqn" else "Double ")+code


def forensic() -> list:
    """Summarize the single forensic trajectory without adding a fit."""
    curve_rows, batch = [], []
    for row in records(OUTPUT):
        if row["event"] == "update":
            batch.append(row)
        if row["event"] == "day":
            curve_rows.append(dict(day=row["day"], reward=row["metrics"][REWARD],
                                   q=max(b["feasible"][3] for b in batch),
                                   masked=max(b["infeasible"][3] for b in batch),
                                   norm=batch[-1]["online"][0],
                                   td=fmean(b["mean_abs_td"] for b in batch)))
            batch.clear()
    return curve_rows


def replay_sample(j: Job, rec: dict, raw: dict, clock) -> None:
    """Disjoint verification pass on last training actions and first scored days."""
    if raw["history"]:
        last = raw["history"][-1]
        recording = run_episode(station(j.n, last["seed"], "training"),
                                lambda obs, _: last["actions"][obs.step])
        for k, v in episode_record(recording, 0, 0, {}).metrics.items():
            ref = last["metrics"][k]
            require(v == ref or isclose(v, ref, abs_tol=1e-9), k)
    spec = NetworkSpec(8+j.n*10, 3**j.n, j.config.hidden, j.config.activation,
                       rec["seeds"]["initialization"])
    for key, rows in raw["reviews"].items():
        load = "nominal" if key == "half" else key
        file = "half.json" if key == "half" else "nominal.json"
        ids = VALID[j.stage] if load == "nominal" else LOADS[load][1]
        require([r["seed"] for r in rows] == list(ids), "Panel mismatch")
        policy = FrozenPolicy(spec, (OUT/j.name/file).read_text(),
                              rec["files"][file], rec["seeds"]["evaluation"])
        again, _ = panel(j.n, ids[:1], load, policy, j.j, clock.check)
        require(again == rows[:1], "Validation replay mismatch")


def collect(clock) -> tuple:
    controls = legacy()
    continuation = locked("continuation")
    provenance.verify(continuation["source"])
    selection = locked("selection")
    confirmation = locked("confirmation")
    outcomes = locked("outcomes")
    require(selection["parent"] == fingerprint(continuation) and
            confirmation["parent"] == fingerprint(selection) and
            outcomes["parent"] == fingerprint(confirmation), "Broken selection chain")
    selected = [title(a, selection["selected"][a]) for a in LEARNERS]
    fits, failures, groups, counts = [], [], defaultdict(dict), Counter()
    initial, fixtures = {}, {}
    screen = checked("screen_results")
    for stage, choices in enumerate(({a: BANK for a in LEARNERS}, controls,
                                     selection["choices"])):
        results = {}
        assigned = jobs(stage, choices)
        if stage == 2:
            require(fingerprint([j.describe() for j in assigned]) ==
                    fingerprint(confirmation["jobs"]), "Confirmation drift")
        for i, j in enumerate(assigned):
            clock.check()
            if j == JOB:
                failures.append(dict(job=j.name, stage=1, days=418, n=2, j=1,
                                     algorithm=j.algorithm, code=j.code,
                                     cause=read(OUTPUT/"failed.json"), original=True))
                results[j] = None
                counts["training"] += 418
                continue
            old = stage == 0 or (stage == 1 and i < 7)
            key = (screen, selection, outcomes)[stage]["fits"][j.name]
            if old:
                label = ("screen", "finalist")[stage]
                digest = provenance.digest(ROOT/(label+".json"))
                rec, raw = audit(j, digest, key, clock)
            else:
                digest = fingerprint(continuation if stage == 1 else confirmation)
                rec, raw = verified(j, digest, deep=True)
                require(fingerprint(rec) == key, "Fit digest drift")
                replay_sample(j, rec, raw, clock)
                rec["changed"] = rec["initial"] != rec["files"].get("nominal.json")
            group = stage, j.n, j.j, j.config.hidden
            require(initial.setdefault(group, rec["initial"]) == rec["initial"], "Init")
            for row in raw["history"]:
                account(row["metrics"])
            for rows in raw["reviews"].values():
                for row in rows:
                    account(row)
                    require(fixtures.setdefault((j.n, row["seed"]), row["inputs"]) ==
                            row["inputs"], "Input drift")
                counts["frozen"] += len(rows)
            counts["training"] += rec.get("days", len(raw["history"]))
            counts["updates_recorded"] += rec["updates"]
            if rec.get("failure"):
                failures.append(dict(job=j.name, stage=stage, days=rec["days"],
                                     n=j.n, j=j.j, algorithm=j.algorithm, code=j.code,
                                     cause=rec["failure"], seconds=rec["seconds"],
                                     train=rec["train"], original=False))
                results[j] = None
                continue
            fits.append(curve(j, rec, raw))
            results[j] = raw["reviews"]["nominal"]
            if stage == 2:
                for load, rows in raw["reviews"].items():
                    name = title(j.algorithm, j.code)
                    groups[j.n, load].setdefault(name, {})[j.j] = rows
        if stage < 2:
            decision = advance(0, results) if stage == 0 else eligibility(controls, results)
            require(all((screen if stage == 0 else selection)[k] == v
                        for k, v in decision.items()), "Selection disagreement")
        print("Verified stage", stage, clock.elapsed(), flush=True)
    counts["attempts"] = len(fits)+len(failures)
    require(counts["training"] == outcomes["days"] <= 101376 and
            counts["attempts"] == outcomes["attempts"] <= 228, "Budget mismatch")
    require([r["job"] for r in failures if r["stage"] == 2] == outcomes["failed"],
            "Confirmation failure ledger")
    return (fits, failures, groups, counts, selected,
            [screen["ledger"], selection["ledger"]])


def cell_stats(by_method: dict, matrix, n: int) -> tuple:
    """Never manufacture a matched contrast by dropping failed blocks."""
    stats, vectors = {}, {}
    for name, grouped in by_method.items():
        ids = sorted(grouped)
        blocks = [grouped[j] for j in ids]
        complete = ids == ([0] if name in BASE else list(range(5)))
        if not ids:
            stats[name] = dict(ids=[], complete=False)
            continue
        item = summary(blocks, n)
        item["actions"] = {str(k): v for k, v in item["actions"].items()}
        stats[name] = dict(**item, ids=ids, complete=complete)
        if complete:
            vectors[name] = estimates(blocks, matrix)
        for key, result in item["metrics"].items():
            point = result.get("pooled", result["mean"])
            ci = (interval(vectors[name][key]) if complete else
                  dict(point=point, low=None, high=None, missing=None))
            require(point == ci["point"] or isclose(point, ci["point"], abs_tol=1e-9),
                    "Wrong summary")
            result["ci"] = ci
    return stats, vectors


def analyze(clock) -> dict:
    fits, failures, groups, counts, selected, ledger = collect(clock)
    rng = Random(570709)
    learned = list(dict.fromkeys([*C00, *selected]))
    cells, primary, sources = {}, [], {}
    for load, (_, ids) in LOADS.items():
        matrix = weights(rng, len(ids))
        for n in SIZES:
            clock.boundary()
            data = {m: groups[n, load].get(m, {}) for m in learned}
            reference = f"baseline_{n}_{load}"
            baseline = locked(reference)
            sources[reference] = fingerprint(baseline)
            inference = {m: mean(f["inference"][load]/len(ids) for f in fits
                                 if f["stage"] == 2 and f["n"] == n
                                 and title(f["agent"], f["code"]) == m) for m in learned}
            for method in [*BASE, "Random"]:
                blocks = baseline[method]
                require(len(blocks) == (5 if method == "Random" else 1), "Baseline count")
                data[method] = {}
                for j, block in enumerate(blocks):
                    rows = block["rows"]
                    require(panel(n, ids[:1], load, method, j, clock.check)[0] ==
                            rows[:1], "Baseline replay")
                    for r in rows:
                        account(r)
                    data[method][j] = rows
                    counts["baseline"] += len(rows)
                inference[method] = fmean(b["seconds"] for b in blocks)/len(ids)
            first = {m: [g[0]] for m, g in data.items() if 0 in g}
            hindsight = certificates(n, load, first)
            if load == "nominal":
                for name in learned:
                    data[name+" half"] = groups[n, "half"].get(name, {})
            fixtures = {tuple((r["seed"], r["inputs"]) for r in rows)
                        for g in data.values() for rows in g.values()}
            require(len(fixtures) == 1 and [s for s, _ in next(iter(fixtures))] ==
                    list(ids), "Unmatched comparison")
            stats, vectors = cell_stats(data, matrix, n)
            if load == "nominal" and n > 1 and all(m in vectors for m in C00):
                primary.append((vectors[C00[1]][REWARD]-vectors[C00[0]][REWARD])/n)
            pairs = {}
            for a in learned:
                for b in data:
                    if a == b or (b.endswith(" half") and b != a+" half"):
                        continue
                    pairs[a+" | "+b] = (contrast(vectors[a], vectors[b])
                                         if a in vectors and b in vectors else None)
            cells[f"{n}-{load}"] = dict(
                stats=stats, pairs=pairs, hindsight=hindsight, inference=inference,
                profiles={k: v[0][0]["profile"] for k, v in data.items() if 0 in v})
            print(n, load, hindsight["status"], clock.elapsed(), flush=True)
    require(counts["baseline"] == 5120, "Missing baseline episodes")
    result = interval(sum(primary)/3) if len(primary) == 3 else None
    return dict(fits=fits, failures=failures, counts=counts, cells=cells,
                primary=result, selected=selected, ledger=ledger,
                forensic=forensic(), sources=sources, learned=learned)


if __name__ == "__main__":
    configure()
    with session() as meter:
        source = verified_manifest("experiments.amended_analysis")
        payload = analyze(meter)
        print("PRIMARY", payload["primary"], payload["selected"], payload["counts"])
        print("ANALYSIS", seal("analysis", payload))
        if not (OUT/"analysis_source.json").exists():
            seal("analysis_source", source)
        provenance.verify(locked("analysis_source"))
