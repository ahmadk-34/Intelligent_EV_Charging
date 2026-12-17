"""Serial fit-level execution with explicit resource and scientific stops."""

import fcntl
import json
import math
import os
import resource
import signal
import sys
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import monotonic, time
from uuid import uuid4

from ev_charging import provenance
from ev_charging.deep_episode import train_day
from ev_charging.deep_training import LEARNERS, canonical, save
from ev_charging.evaluation.deep_frozen import FrozenPolicy
from experiments.balanced_plan import (
    BANK, LOADS, ROOT, SIZES, STAGES, VALID, Job, advance, jobs, plan,
)
from experiments.balanced_scoring import BASE, panel
from tests.check_torch_environment import configure, verified_manifest

ENTRY = "experiments.balanced_run"
LIMIT = 5_000_000_000
SECONDS = 25200


def read(path: Path):
    return json.loads(path.read_bytes())


def publish(path: Path, text: str) -> str:
    """Publish complete files exclusively by hard link, retaining no partial name."""
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    checksum = save(temporary, text)
    os.link(temporary, path)
    temporary.unlink()
    return checksum


def lock(name: str, obj: object) -> str:
    """Write once and compare on restart, including the external checksum."""
    path = ROOT / (name+".json")
    sha = ROOT / (name+".sha256")
    text = canonical(obj)
    checksum = sha256(text.encode()).hexdigest()
    if not path.exists():
        publish(path, text)
    if provenance.digest(path) != checksum:
        raise ValueError(f"Changed lock {name}")
    if not sha.exists():
        publish(sha, checksum)
    if sha.read_text() != checksum:
        raise ValueError(f"Broken digest {name}")
    return checksum


def rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024)


def storage() -> int:
    return sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())


class Budget:
    """Elapsed session ledger. Charge unfinished sessions through next start."""

    def __init__(self):
        self.start = monotonic()
        self.prior = 0.0
        for p in ROOT.glob("clock-*.start"):
            end = p.with_suffix(".end")
            if not end.exists():
                publish(end, str(max(0, time()-float(p.read_text()))))
            self.prior += float(end.read_text())
        self.path = ROOT / f"clock-{uuid4().hex}.start"
        publish(self.path, str(time()))
        self.used = storage()

    def elapsed(self) -> float:
        return self.prior + monotonic()-self.start

    def check(self, reserve: int = 60) -> None:
        if (self.elapsed() >= SECONDS-reserve or self.used >= LIMIT-100_000_000
                or rss() >= 4*1024**3):
            raise TimeoutError("Balanced budget stop")

    def boundary(self, reserve: int = 60) -> None:
        self.used = storage()
        self.check(reserve)


@contextmanager
def session():
    """One writer including across invocations. Leave time for orderly exit."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"serial.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clock = Budget()

        def expire(*_):
            raise TimeoutError("Hard elapsed limit")

        signal.signal(signal.SIGALRM, expire)
        try:
            clock.check()
            signal.setitimer(signal.ITIMER_REAL, SECONDS-clock.elapsed()-20)
            yield clock
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            publish(clock.path.with_suffix(".end"), str(monotonic()-clock.start))
            print("Cumulative seconds, bytes, RSS", clock.elapsed(), storage(), rss(),
                  flush=True)


def identity(agent) -> tuple:
    """Compare model text, counters, replay occupancy and all active tie streams."""
    return (agent.online.to_json(), agent.target.to_json(), agent.decisions,
            agent.updates, agent.replay.added, agent.explore.getstate(),
            agent.ties.getstate(), agent.bootstrap.getstate()
            if hasattr(agent, "bootstrap") else None)


def fit(job: Job, path: Path, clock: Budget) -> dict:
    """Keep learning continuous and restore both checkpoints for exact replay."""
    start = monotonic()
    cfg = job.config
    agent = LEARNERS[job.algorithm](cfg)
    initial = sha256(agent.online.to_json().encode()).hexdigest()
    history, reviews, hashes, selection = [], {}, {}, {}
    counter = path/"days.log"
    for i, seed in enumerate(job.block, 1):
        clock.check()
        with counter.open("a") as ledger:
            ledger.write(f"{seed}\n")
        day = train_day(agent, seed)
        updates = day.updates
        peak = {k: max((getattr(u, k) for u in updates), default=None) for k in
                ("max_abs_q", "max_abs_td", "max_abs_target", "gradient_norm")}
        if updates and any(peak[k] > 1e5 for k in ("max_abs_q", "max_abs_td", "gradient_norm")):
            raise ArithmeticError(f"Stability threshold at {seed} {peak}")
        history.append(dict(seed=seed, metrics=day.episode.metrics,
                            actions=day.episode.actions, seconds=day.episode.runtime_seconds,
                            updates=agent.updates, replay=len(agent.replay),
                            copies=agent.updates//cfg.sync, near=day.near_ties,
                            epsilon=day.final_epsilon, **peak,
                            loss=fmean(u.loss for u in updates) if updates else None,
                            td=fmean(u.mean_td for u in updates) if updates else None,
                            abs_td=fmean(u.mean_abs_td for u in updates) if updates else None))
        if i not in (len(job.block)//2, len(job.block)):
            continue
        label = "half" if i < len(job.block) else "nominal"
        before = identity(agent)
        name = label+".json"
        hashes[name] = save(path/name, before[0])
        frozen = FrozenPolicy(agent.online.spec, before[0], hashes[name],
                              agent.seeds["evaluation"])
        groups = {label: VALID[job.stage]}
        if job.stage == 2 and label == "nominal":
            groups.update(low=LOADS["low"][1], high=LOADS["high"][1])
        for key, seeds in groups.items():
            load = "nominal" if key == "half" else key
            rows, elapsed = panel(job.n, seeds, load, frozen, job.j, clock.check)
            restored = replace(frozen, text=(path/name).read_text())
            again, _ = panel(job.n, seeds, load, restored, job.j, clock.check)
            if rows != again or before != identity(agent):
                raise ArithmeticError("Frozen policy mismatch or mutation")
            reviews[key], selection[key] = rows, elapsed
    expected = agent.decisions//cfg.frequency - math.ceil(
        max(cfg.batch, cfg.warmup)/cfg.frequency)+1
    if agent.updates != expected or agent.decisions != 96*len(job.block):
        raise ArithmeticError("Optimizer clock drift")
    hashes["data.json"] = save(path/"data.json", canonical(
        dict(history=history, reviews=reviews, inference=selection)))
    hashes["days.log"] = provenance.digest(counter)
    return dict(hashes=hashes, initial=initial, changed=initial != hashes["nominal.json"],
                seconds=monotonic()-start, train=sum(d["seconds"] for d in history),
                rss=rss(), seeds=agent.seeds, updates=agent.updates)


def verify(job: Job, path: Path, stage_hash: str) -> dict:
    """Require the entire expected artifact set and a verified job binding."""
    record = read(path/"complete.json")
    expected = {"days.log", "data.json", "half.json", "nominal.json"}
    if (canonical(record["job"]) != canonical(job.describe())
            or record["stage"] != stage_hash or set(record["hashes"]) != expected
            or any(provenance.digest(path/k) != v for k, v in record["hashes"].items())
            or list(map(int, (path/"days.log").read_text().split())) != list(job.block)):
        raise ValueError(f"Fit verification failed {job.name}")
    return record


def run(job: Job, stage_hash: str, clock: Budget) -> tuple[dict, dict]:
    """Allow a single identical retry only for an interrupted attempt."""
    base = ROOT/job.name
    attempts = sorted(base.glob("*/started.json"))
    if list(base.glob("*/failed.json")):
        raise RuntimeError("Scientific or technical failure requires review")
    anchor = ROOT/(job.name+".sha256")
    markers = list(base.glob("*/complete.json"))
    if markers:
        if len(markers) != 1:
            raise ValueError("Ambiguous completion")
        path = markers[0].parent
    else:
        if anchor.exists() or len(attempts) >= 2:
            raise RuntimeError("Lost marker or retry exhausted")
        used = list(ROOT.glob("*/*/started.json"))
        days = sum(len(p.read_text().splitlines()) for p in ROOT.glob("*/*/days.log"))
        if len(used) >= 228 or days+len(job.block) > 101376:
            raise TimeoutError("Fit or day ceiling")
        clock.boundary(600 if job.n == 6 else 300)
        path = base/uuid4().hex
        path.mkdir(parents=True)
        save(path/"started.json", canonical(job.describe()))
        try:
            record = fit(job, path, clock)
            record.update(job=job.describe(), stage=stage_hash)
            for name, value in record["hashes"].items():
                if provenance.digest(path/name) != value:
                    raise ArithmeticError("Artifact changed")
            publish(path/"complete.json", canonical(record))
        except Exception as exc:
            save(path/"failed.json", canonical(dict(error=repr(exc))))
            raise
    record = verify(job, path, stage_hash)
    checksum = provenance.digest(path/"complete.json")
    if not anchor.exists():
        publish(anchor, checksum)
    if anchor.read_text() != checksum:
        raise ArithmeticError("Manifest drift")
    return record, read(path/"data.json")["reviews"]


def source_lock() -> str:
    """Verify the recorded closure, allowing only informational Git drift."""
    name = ROOT/"protocol.json"
    manifest = (read(name)["source"] if name.exists()
                else verified_manifest(ENTRY))
    provenance.verify(manifest)
    return lock("protocol", dict(source=manifest, plan=plan()))


def main() -> None:
    configure()
    with session() as clock:
        parent = source_lock()
        print("Study lock", parent, flush=True)
        choices = {a: list(BANK) for a in LEARNERS}
        for stage, label in enumerate(STAGES):
            planned = jobs(stage, choices)
            stage_hash = lock(label, dict(parent=parent,
                                          jobs=[j.describe() for j in planned]))
            results, fixtures, initials, times = {}, {}, {}, {}
            for index, job in enumerate(planned, 1):
                record, reviews = run(job, stage_hash, clock)
                key = job.n, job.j, job.config.hidden
                if initials.setdefault(key, record["initial"]) != record["initial"]:
                    raise ArithmeticError("Unpaired initialization")
                for rows in reviews.values():
                    for row in rows:
                        k = job.n, row["seed"]
                        if fixtures.setdefault(k, row["inputs"]) != row["inputs"]:
                            raise ArithmeticError("Unpaired inputs")
                results[job] = reviews["nominal"]
                times.setdefault(job.n, []).append(record["seconds"])
                if len(times[job.n]) == 2:
                    left = sum(x.n == job.n for x in planned[index:])
                    print("First pair, estimated remaining seconds at size",
                          job.n, fmean(times[job.n])*left, flush=True)
                print(label, index, job.name, round(record["seconds"], 2),
                      round(clock.elapsed(), 1), clock.used, flush=True)
            summary = advance(stage, results) if stage < 2 else {}
            summary.update(parent=stage_hash, fits={
                j.name: (ROOT/(j.name+".sha256")).read_text() for j in planned})
            parent = lock(label+"_results", summary)
            if stage < 2:
                choices = summary["choices"]
            print(label, parent, choices, flush=True)
        for n in SIZES:
            for load, (_, ids) in LOADS.items():
                label = f"baseline_{n}_{load}"
                if (ROOT/(label+".json")).exists():
                    lock(label, read(ROOT/(label+".json")))
                    continue
                clock.boundary()
                data = {}
                for key in [*BASE, "Random"]:
                    data[key] = []
                    for j in range(5 if key == "Random" else 1):
                        rows, seconds = panel(n, ids, load, key, j, clock.check)
                        if any(fixtures[n, r["seed"]] != r["inputs"] for r in rows):
                            raise ArithmeticError("Baseline mismatch")
                        data[key].append(dict(rows=rows, seconds=seconds))
                print(label, lock(label, data), flush=True)


if __name__ == "__main__":
    main()
