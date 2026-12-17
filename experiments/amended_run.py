"""Serial post-observation continuation, with an immutable selection barrier."""

from dataclasses import asdict, replace
from hashlib import sha256
from statistics import fmean
from time import monotonic

from ev_charging import provenance
from ev_charging.deep_episode import station
from ev_charging.deep_training import LEARNERS, canonical, save
from ev_charging.evaluation.deep_frozen import FrozenPolicy
from experiments.amended_evidence import (
    APPROVED, DIGESTS, OUT, ROOT, V1, Compressed, fingerprint, inspect_trace,
    legacy, locked, read, require, rss, seal, session,
)
from experiments.balanced_analysis import account
from experiments.balanced_plan import LOADS, SIZES, VALID, Job, advance, jobs
from experiments.balanced_run import identity
from experiments.balanced_scoring import BASE, panel
from experiments.forensic_c06 import ATTEMPT, JOB, ORIGINAL
from experiments.stability_v2 import (
    ObservedDQN, ObservedDouble, recorded_day, stop_if_unstable,
)
from tests.check_torch_environment import configure, verified_manifest

ENTRY = "experiments.amended_run"
METHODS = {"dqn": ObservedDQN, "double_dqn": ObservedDouble}


def dispatch(choices: dict) -> list[Job]:
    """The attempted prefix includes the original numerical failure."""
    full = jobs(1, choices)
    require(len(full) == 36 and full[7] == JOB and len(set(full)) == 36,
            "Unexpected original assignment")
    return full[8:]


def eligibility(choices: dict, results: dict) -> dict:
    """Exclude an entire pair on a failed assignment, before scoring."""
    eligible, exclusions = {}, {}
    require(set(results) == set(jobs(1, choices)), "Missing finalist slots")
    for a, codes in choices.items():
        for c in codes:
            group = {j: rows for j, rows in results.items()
                     if j.algorithm == a and j.code == c}
            failed = [j.name for j, rows in group.items() if rows is None]
            if (a, c) == ("double_dqn", "C06"):
                require(JOB.name in failed, "Original failure lost")
            if failed:
                exclusions[a+" "+c] = failed
                continue
            for rows in group.values():
                require([r["seed"] for r in rows] == list(VALID[1]), "Incomplete panel")
                canonical(rows)
                require(not any(r["capacity_violations"] for r in rows), "Grid")
            eligible.update(group)
    for a in LEARNERS:
        if not any(j.algorithm == a for j in eligible):
            raise ArithmeticError(f"No eligible configurations for {a}")
    result = advance(1, eligible)
    result["failures"] = exclusions
    result["selected"] = {a: next(r["code"] for r in result["ledger"][a]
                                  if r["eligible"]) for a in LEARNERS}
    return result


def checkpoint(agent, job: Job, path, key: str, clock) -> tuple:
    """Save once. Verify independent full-panel replay and learner isolation."""
    before = identity(agent)
    file = path/(key+".json")
    digest = save(file, before[0])
    policy = FrozenPolicy(agent.online.spec, before[0], digest, agent.seeds["evaluation"])
    groups = {key: VALID[job.stage]}
    if key == "nominal" and job.stage == 2:
        groups.update(low=LOADS["low"][1], high=LOADS["high"][1])
    reviews, timing = {}, {}
    for label, ids in groups.items():
        load = "nominal" if label == "half" else label
        rows, elapsed = panel(job.n, ids, load, policy, job.j, clock.check)
        replica = replace(policy, text=file.read_text())
        again, _ = panel(job.n, ids, load, replica, job.j, clock.check)
        require(rows == again and before == identity(agent), "Frozen replay")
        require([r["seed"] for r in rows] == list(ids), "Wrong panel")
        for row in rows:
            account(row)
        reviews[label], timing[label] = rows, elapsed
    return reviews, timing


def fit(j: Job, stage: str, clock) -> dict:
    """Record both numerical and complete outcomes. Other exceptions halt."""
    start = monotonic()
    path = OUT/j.name
    header = dict(job=j.describe(), stage=stage)
    history, reviews, inference = [], {}, {}
    with Compressed(path, header) as log:
        agent = METHODS[j.algorithm](j.config)
        agent.attach(log)
        initial = sha256(agent.online.to_json().encode()).hexdigest()
        for i, seed in enumerate(j.block, 1):
            clock.check()
            t = monotonic()
            try:
                ep, steps = recorded_day(agent, station(j.n, seed, "training"),
                                         clock.check)
            except ArithmeticError as error:
                if "nonfinite" not in str(error).lower() or not agent.failure:
                    raise
                log.fail("nonfinite", seed=seed, error=agent.failure)
                break
            duration = monotonic()-t
            account(ep.metrics)
            history.append(dict(
                seed=seed, metrics=ep.metrics, seconds=duration, actions=ep.actions,
                updates=agent.updates, copies=agent.updates//j.config.sync,
                replay=len(agent.replay), epsilon=agent.epsilon,
                loss=fmean(x.loss for x in steps) if steps else None,
                td=fmean(x.mean_td for x in steps) if steps else None,
                abs_td=fmean(x.mean_abs_td for x in steps) if steps else None,
                **{k: max((getattr(x, k) for x in steps), default=None)
                   for k in ("max_abs_q", "max_abs_target", "max_abs_td", "gradient_norm")}))
            if stop_if_unstable(log, seed, steps):
                break
            if i in (len(j.block)//2, len(j.block)):
                key = "nominal" if i == len(j.block) else "half"
                rows, elapsed = checkpoint(agent, j, path, key, clock)
                reviews.update(rows)
                inference.update(elapsed)
        save(path/"data.json", canonical(dict(history=history, reviews=reviews,
                                              inference=inference)))
    failure = read(path/"failed.json") if (path/"failed.json").exists() else None
    plain = log.plain.hexdigest()
    days, updates = inspect_trace(path, plain, log.chain)
    require(days == len(history) and updates == log.update, "Missing records")
    if not failure:
        require(days == len(j.block) and "nominal" in reviews, "Incomplete fit")
    record = dict(**header, failure=failure, initial=initial, plain=plain, chain=log.chain,
                  seconds=monotonic()-start, train=sum(x["seconds"] for x in history),
                  rss=rss(), seeds=agent.seeds, updates=updates, days=log.day,
                  files={p.name: provenance.digest(p) for p in path.iterdir()})
    seal(j.name, record)
    return record


def verified(j: Job, stage: str, deep: bool = False) -> tuple:
    """Require the child ledger and each named artifact, including partial fits."""
    r = locked(j.name)
    path = OUT/j.name
    require(r["stage"] == stage and canonical(r["job"]) == canonical(j.describe()),
            "Job drift")
    require(set(r["files"]) == {p.name for p in path.iterdir()}, "File set drift")
    for k, h in r["files"].items():
        require(provenance.digest(path/k) == h, "Corrupt "+k)
    data = read(path/"data.json")
    require([row["seed"] for row in data["history"]] ==
            list(j.block[:len(data["history"])]), "Wrong training prefix")
    if r["failure"]:
        require(read(path/"failed.json") == r["failure"] and
                r["failure"]["category"] in ("numerical", "nonfinite")
                and "nominal" not in data["reviews"], "Invalid failure")
    else:
        require(len(data["history"]) == len(j.block) and
                all(k in r["files"] for k in ("half.json", "nominal.json"))
                and "failed.json" not in r["files"], "Invalid success")
    if deep:
        require(inspect_trace(path, r["plain"], r["chain"]) ==
                (len(data["history"]), r["updates"]), "Trace count")
    return r, data


def execute(planned: list[Job], stage: str, clock, fixtures: dict,
            initials: dict, counters: list) -> tuple:
    outcomes, hashes = {}, {}
    for index, j in enumerate(planned, 1):
        require(j != JOB and not (ROOT/j.name).exists(), "Attempted job")
        clock.boundary(650 if j.n == 6 else 300)
        require(counters[0]+1 <= 228 and counters[1]+len(j.block) <= 101376,
                "Attempt or day cap")
        if not (OUT/(j.name+".sha256")).exists():
            require(not (OUT/j.name).exists(), "Interrupted evidence requires review")
            fit(j, stage, clock)
        record, data = verified(j, stage)
        counters[0] += 1
        counters[1] += record["days"]
        key = j.stage, j.n, j.j, j.config.hidden
        require(initials.setdefault(key, record["initial"]) == record["initial"],
                "Mismatched initialization")
        for rows in data["reviews"].values():
            for row in rows:
                k = j.n, row["seed"]
                require(fixtures.setdefault(k, row["inputs"]) == row["inputs"],
                        "Unpaired fixtures")
        outcomes[j] = None if record["failure"] else data["reviews"]["nominal"]
        hashes[j.name] = fingerprint(record)
        print("FIT", index, j.name, record["days"], round(record["seconds"], 2),
              round(clock.elapsed(), 1), clock.used, record["failure"] or "OK",
              flush=True)
    return outcomes, hashes


def baseline_panels(clock, fixtures: dict) -> None:
    for n in SIZES:
        for load, (_, ids) in LOADS.items():
            name = f"baseline_{n}_{load}"
            clock.boundary()
            if (OUT/(name+".sha256")).exists():
                locked(name)
                continue
            data = {}
            for key in [*BASE, "Random"]:
                data[key] = []
                for j in range(5 if key == "Random" else 1):
                    rows, seconds = panel(n, ids, load, key, j, clock.check)
                    for row in rows:
                        k = n, row["seed"]
                        require(fixtures.setdefault(k, row["inputs"]) == row["inputs"],
                                "Baseline input drift")
                        account(row)
                    data[key].append(dict(rows=rows, seconds=seconds))
            print(name, seal(name, data), flush=True)


def main() -> None:
    configure()
    with session() as clock:
        choices = legacy()
        source = (locked("continuation")["source"] if (OUT/"continuation.json").exists()
                  else verified_manifest(ENTRY))
        provenance.verify(source)
        pending = dispatch(choices)
        parent = seal("continuation", dict(
            source=source, approval=APPROVED, original=V1, forensic=DIGESTS,
            jobs=[j.describe() for j in pending]))
        print("LOCK", parent, flush=True)
        prior, hashes, fixtures, initials = {JOB: None}, {JOB.name: ORIGINAL}, {}, {}
        for j in jobs(1, choices)[:7]:
            marker, = (ROOT/j.name).glob("*/complete.json")
            hashes[j.name] = provenance.digest(marker)
            initials[1, j.n, j.j, j.config.hidden] = read(marker)["initial"]
            rows = read(marker.parent/"data.json")["reviews"]["nominal"]
            prior[j] = rows
            for r in rows:
                fixtures[j.n, r["seed"]] = r["inputs"]
        counters = [120, 25506]
        results, new = execute(pending, parent, clock, fixtures, initials, counters)
        decision = eligibility(choices, {**prior, **results})
        selection = seal("selection", dict(parent=parent, fits={**hashes, **new},
                                         **decision))
        print("SELECTED", selection, decision["selected"], decision["failures"], flush=True)
        confirmation = jobs(2, decision["choices"])
        require(len(confirmation) in (60, 80), "Confirmation count")
        lock = seal("confirmation", dict(parent=selection,
                                         jobs=[j.describe() for j in confirmation]))
        print("CONFIRMATION", lock, flush=True)
        final, hashes = execute(confirmation, lock, clock, fixtures, initials, counters)
        print("OUTCOMES", seal("outcomes", dict(parent=lock, fits=hashes,
              failed=[j.name for j, rows in final.items() if rows is None],
              attempts=counters[0], days=counters[1])), counters, flush=True)
        baseline_panels(clock, fixtures)


if __name__ == "__main__":
    main()
