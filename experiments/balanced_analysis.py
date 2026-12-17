"""Read-only scientific analysis of the locked, completed balanced panel."""

from collections import Counter, defaultdict
from math import isclose
from random import Random
from statistics import fmean

from ev_charging import provenance
from ev_charging.agents.network import NetworkSpec
from ev_charging.deep_episode import station
from ev_charging.deep_training import LEARNERS, canonical
from ev_charging.evaluation.deep_frozen import FrozenPolicy
from ev_charging.evaluation.frozen import episode_record
from ev_charging.optimization.exact import Status, search
from ev_charging.optimization.problem import build_problem
from ev_charging.optimization.relaxation import network, relax
from ev_charging.optimization.schedule import evaluate, replay
from ev_charging.recording import run_episode
from experiments.balanced_plan import (
    BANK, DAYS, LOADS, REPS, ROOT, SIZES, STAGES, VALID, Job, advance, jobs, plan,
)
from experiments.balanced_run import lock, read, session, verify
from experiments.balanced_scoring import BASE, inputs, panel
from experiments.balanced_stats import (
    BILL, METRICS, RATE, REWARD, contrast, estimates, interval, mean, summary, weights,
)
from tests.check_torch_environment import configure, verified_manifest

DQN, DOUBLE = "DQN", "Double"
C00 = ("DQN C00", "Double C00")


def checked(name: str):
    path = ROOT/(name+".json")
    if provenance.digest(path) != (ROOT/(name+".sha256")).read_text():
        raise ValueError(f"Lock mismatch {name}")
    return read(path)


def account(row: dict) -> None:
    """Independently check stored totals for every training and scored day."""
    g, b = row["grid_energy_kwh"], row["battery_gain_kwh"]
    pairs = [(g, b+row["loss_kwh"]), (g*.95, b),
             (row[REWARD], -row[BILL]-5*row["unmet_kwh"]),
             (row["admitted_requested_kwh"], b+row["unmet_kwh"]),
             (row["offered_requested_kwh"], b+row["all_offer_unmet_kwh"])]
    if (row["capacity_violations"] or row["admitted"]+row["rejected"] != row["offered"]
            or any(not isclose(a, b, abs_tol=1e-9, rel_tol=1e-10) for a, b in pairs)):
        raise ArithmeticError("Daily conservation or capacity error")


def audit(job: Job, stage_hash: str, digest: str, clock) -> tuple:
    """Verify all payloads and independently replay a training and frozen sample."""
    paths = list((ROOT/job.name).glob("*/complete.json"))
    if (len(paths) != 1 or provenance.digest(paths[0]) != digest or
            (ROOT/(job.name+".sha256")).read_text() != digest):
        raise ValueError("Manifest mismatch")
    path = paths[0].parent
    record = verify(job, path, stage_hash)
    raw = read(path/"data.json")
    history, reviews = raw["history"], raw["reviews"]
    if [d["seed"] for d in history] != list(job.block):
        raise ValueError("Unexpected training block")
    for d in history:
        account(d["metrics"])
    row = history[-1]
    trace = run_episode(station(job.n, row["seed"], "training"),
                        lambda obs, _: row["actions"][obs.step])
    replayed = episode_record(trace, 0, 0, {})
    for key, value in replayed.metrics.items():
        stored = row["metrics"][key]
        if value != stored and not isclose(value, stored, abs_tol=1e-10):
            raise ArithmeticError("Training command replay failed")
    cfg = job.config
    spec = NetworkSpec(8+10*job.n, 3**job.n, cfg.hidden, cfg.activation,
                       record["seeds"]["initialization"])
    expected = {"half": VALID[job.stage], "nominal": VALID[job.stage]}
    if job.stage == 2:
        expected.update(low=LOADS["low"][1], high=LOADS["high"][1])
    if set(reviews) != set(expected):
        raise ValueError("Unexpected reviews")
    for key, ids in expected.items():
        data = reviews[key]
        if list(ids) != [x["seed"] for x in data]:
            raise ValueError("Unpaired days")
        for x in data:
            account(x)
        file = "half.json" if key == "half" else "nominal.json"
        policy = FrozenPolicy(spec, (path/file).read_text(), record["hashes"][file],
                              record["seeds"]["evaluation"])
        load = "nominal" if key == "half" else key
        sample, _ = panel(job.n, ids[:1], load, policy, job.j, clock.check)
        if sample != data[:1]:
            raise ArithmeticError("Restored panel differs")
    return record, raw


def curve(job: Job, record: dict, raw: dict) -> dict:
    """Keep 24 chronological blocks and both actual validation measurements."""
    history = raw["history"]
    points = []
    step = len(history)//24
    for start in range(0, len(history), step):
        chunk = history[start:start+step]
        points.append(dict(day=start+len(chunk),
                           reward=fmean(x["metrics"][REWARD] for x in chunk),
                           bill=fmean(x["metrics"][BILL] for x in chunk),
                           loss=mean(x["loss"] for x in chunk),
                           td=mean(x["abs_td"] for x in chunk)))
    return dict(job=job.name, agent=job.algorithm, n=job.n, j=job.j, code=job.code,
                stage=job.stage, points=points, seconds=record["seconds"],
                train=record["train"], rss=record["rss"], updates=record["updates"],
                copies=history[-1]["copies"], changed=record["changed"],
                inference=raw["inference"],
                peak={k: max(x[k] for x in history if x[k] is not None) for k in
                      ("gradient_norm", "max_abs_td", "max_abs_q", "max_abs_target")},
                frozen={k: {m: mean(x[m] for x in rows) for m in METRICS}
                        for k, rows in raw["reviews"].items()})


def certificates(n: int, load: str, groups: dict) -> dict:
    """Contrast executable schedules and exact objectives on the first day only."""
    seed = LOADS[load][1].start
    problem = build_problem(*inputs(n, seed, load))
    lo = relax(network(problem, energy_only=False)).flow.objective
    hi = relax(network(problem, energy_only=True)).delivery
    exact = search(problem)
    if exact.status == Status.FAILURE:
        raise ArithmeticError(exact.reason)
    scores = {}
    for name, group in groups.items():
        row = group[0][0]
        cost, energy = evaluate(problem, replay(problem, tuple(row["actions"])))
        if (cost < lo or energy > hi or not isclose(float(cost), -row[REWARD], abs_tol=1e-8)
                or not isclose(float(energy), row["battery_gain_kwh"], abs_tol=1e-8)):
            raise ArithmeticError("Invalid hindsight bracket")
        scores[name] = [cost, energy]
    best = min(x[0] for x in scores.values())
    most = max(x[1] for x in scores.values())
    cost = exact.economic.cost if exact.economic else (lo if best == lo else None)
    gain = exact.energy.delivery if exact.energy else (hi if most == hi else None)
    if (cost is not None and not lo <= cost <= best or
            gain is not None and not most <= gain <= hi):
        raise ArithmeticError("Exact optimum conflicts with bounds")
    return dict(seed=seed, status=exact.status.value, states=exact.states,
                transitions=exact.transitions, lower=float(lo), upper=float(hi),
                best=float(best), most=float(most),
                cost=float(cost) if cost is not None else None,
                delivery=float(gain) if gain is not None else None,
                rational=[str(v) for v in (lo, hi, best, most, cost, gain)],
                scores={k: list(map(str, v)) for k, v in scores.items()})


def assemble(clock) -> tuple:
    """Verify locks in order. No advancement is changed by this analysis."""
    proto = checked("protocol")
    provenance.verify(proto["source"])
    if canonical(proto["plan"]) != canonical(plan()):
        raise ValueError("Plan drift")
    parent = provenance.digest(ROOT/"protocol.json")
    choices = {a: list(BANK) for a in LEARNERS}
    fits, selection, panels, counts = [], [], defaultdict(dict), Counter()
    for s, label in enumerate(STAGES):
        planned = jobs(s, choices)
        spec = checked(label)
        if canonical(spec) != canonical(dict(parent=parent, jobs=[j.describe() for j in planned])):
            raise ValueError("Stage drift")
        stage_hash = provenance.digest(ROOT/(label+".json"))
        ledger = checked(label+"_results")
        if ledger["parent"] != stage_hash or set(ledger["fits"]) != {j.name for j in planned}:
            raise ValueError("Broken fit ledger")
        outcomes = {}
        for job in planned:
            clock.check()
            rec, raw = audit(job, stage_hash, ledger["fits"][job.name], clock)
            fits.append(curve(job, rec, raw))
            counts["training"] += len(raw["history"])
            counts["updates"] += rec["updates"]
            counts["frozen"] += sum(map(len, raw["reviews"].values()))
            outcomes[job] = raw["reviews"]["nominal"]
            if s == 2:
                algo = DQN if job.algorithm == "dqn" else DOUBLE
                for load, rows in raw["reviews"].items():
                    name = f"{algo} {job.code}"
                    panels[job.n, load].setdefault(name, []).append(rows)
        if s < 2:
            decisions = advance(s, outcomes)
            if any(ledger[k] != v for k, v in decisions.items()):
                raise ArithmeticError("Unreproducible selection")
            choices = ledger["choices"]
            selection.append(ledger["ledger"])
        parent = provenance.digest(ROOT/(label+"_results.json"))
    if counts["training"] > 101376 or len(fits) > 228:
        raise ValueError("Exceeded study envelope")
    selected = [f"{a} {next(r['code'] for r in selection[-1][k] if r['eligible'])}"
                for a, k in zip((DQN, DOUBLE), LEARNERS)]
    return fits, selection, panels, counts, selected

def analyze(clock) -> dict:
    """Apply common resamples across sizes and algorithms, one stream per study."""
    fits, ledger, panels, counts, selected = assemble(clock)
    rng = Random(570709)
    cells, components = {}, []
    for load, (_, ids) in LOADS.items():
        matrix = weights(rng, len(ids))
        for n in SIZES:
            clock.boundary()
            groups = dict(panels[n, load])
            learned = list(groups)
            if any(len(p) != 5 for p in groups.values()):
                raise ArithmeticError("Incomplete confirmation")
            baseline = checked(f"baseline_{n}_{load}")
            inference = {}
            for method in learned:
                tag, code = method.split()
                algo = "dqn" if tag == DQN else "double_dqn"
                inference[method] = fmean(
                    f["inference"][load] for f in fits
                    if f["stage"] == 2 and f["agent"] == algo
                    and f["code"] == code and f["n"] == n)/len(ids)
            for key in [*BASE, "Random"]:
                groups[key] = [x["rows"] for x in baseline[key]]
                inference[key] = fmean(x["seconds"] for x in baseline[key])/len(ids)
                counts["baseline"] += len(groups[key])*len(ids)
                if len(groups[key]) != (5 if key == "Random" else 1):
                    raise ArithmeticError("Baseline repetition count")
                for j, block in enumerate(groups[key]):
                    for row in block:
                        account(row)
                    if panel(n, ids[:1], load, key, j, clock.check)[0] != block[:1]:
                        raise ValueError("Baseline replay failed")
            cases = certificates(n, load, groups)
            if load == "nominal":
                for key, block in panels[n, "half"].items():
                    groups[key+" half"] = block
            fixtures = {tuple((r["seed"], r["inputs"]) for r in block)
                        for group in groups.values() for block in group}
            if len(fixtures) != 1:
                raise ArithmeticError("Changed offers, tariffs or stations")
            stats, values = {}, {}
            for name, group in groups.items():
                stats[name] = summary(group, n)
                values[name] = estimates(group, matrix)
                for key, draws in values[name].items():
                    item = stats[name]["metrics"][key]
                    item["ci"] = interval(draws)
                    point = item.get("pooled", item["mean"])
                    if point is not None and not isclose(
                            point, item["ci"]["point"], abs_tol=1e-10):
                        raise ArithmeticError("Wrong bootstrap estimand")
            if load == "nominal" and n > 1:
                components.append((values[C00[1]][REWARD]-values[C00[0]][REWARD])/n)
            pairs = [(C00[1], C00[0]), (selected[1], selected[0])]
            pairs.extend(zip(selected, C00))
            pairs.extend((a, b) for a in learned for b in baseline)
            if load == "nominal":
                pairs.extend((k, k+" half") for k in learned)
            comparisons = {a+" | "+b: contrast(values[a], values[b])
                           for a, b in dict.fromkeys(pairs) if a != b}
            cells[f"{n}-{load}"] = dict(
                stats=stats, pairs=comparisons, hindsight=cases, inference=inference,
                profiles={k: v[0][0]["profile"] for k, v in groups.items()})
            print(n, load, cases["status"], clock.elapsed(), flush=True)
    if counts["baseline"] != 5120 or len(components) != 3:
        raise ValueError("Missing primary evidence")
    primary = interval(sum(components)/3)
    return dict(fits=fits, ledger=ledger, cells=cells, counts=counts,
                primary=primary, selected=selected)


if __name__ == "__main__":
    configure()
    with session() as budget:
        source = verified_manifest("experiments.balanced_analysis")
        result = analyze(budget)
        print("Primary", result["primary"], result["selected"], result["counts"])
        budget.boundary()
        print("Analysis SHA", lock("analysis", result))
        if not (ROOT/"analysis_source.json").exists():
            lock("analysis_source", source)
        else:
            provenance.verify(checked("analysis_source"))
