"""Immutable assignments and advancement for the approved balanced study."""

from dataclasses import asdict, dataclass
from math import fsum
from pathlib import Path
from statistics import fmean, stdev

from ev_charging.agents.dqn import DQNConfig
from ev_charging.deep_training import LEARNERS, contract
from ev_charging.provenance import digest, phase5_seeds
from ev_charging.training import Exploration

ROOT = Path("results/demonstrations/deep_balanced")
PROTOCOL = Path("docs/DEEP_RL_STUDY.md")
SIZES = (1, 2, 3, 6)
STAGES = ("screen", "finalist", "confirm")
DAYS = (192, 512, 768)
REPS = (2, 3, 5)
START = (60120, 60700, 62750)
STRIDE = (192, 512, 896)
VALID = (range(70120, 70136), range(70200, 70232), range(70300, 70364))
LOADS = {"nominal": (1.0, VALID[2]), "low": (0.5, range(70400, 70432)),
         "high": (3.0, range(70500, 70532))}
BANK = tuple(f"C{i:02}" for i in range(14))


def settings(code: str, days: int) -> dict:
    """Each change starts from the approved reference."""
    return dict(zip(BANK, [
        {}, dict(learning_rate=0.0003), dict(decay_decisions=days*96*2//5),
        dict(exploration=Exploration("constant", 0.3)),
        dict(huber_delta=10.0), dict(capacity=4096, warmup=128),
        dict(batch=32), dict(sync=32), dict(hidden=(64, 64)),
        dict(huber_delta=None), dict(frequency=8), dict(optimizer="sgd"),
        dict(learning_rate=0.003), dict(warmup=128)
    ], strict=True))[code]


@dataclass(frozen=True)
class Job:
    """One fit with a freshly initialized learner and paired block."""

    stage: int
    algorithm: str
    code: str
    n: int
    j: int

    @property
    def name(self) -> str:
        return f"{STAGES[self.stage]}-{self.algorithm}-{self.code}-{self.n}-{self.j}"

    @property
    def config(self) -> DQNConfig:
        return DQNConfig(chargers=self.n, master=5707, run=self.stage*100+self.j,
                         **settings(self.code, DAYS[self.stage]))

    @property
    def block(self) -> range:
        first = START[self.stage]+STRIDE[self.stage]*self.j
        return range(first, first+DAYS[self.stage])

    def describe(self) -> dict:
        cfg = self.config
        return dict(**asdict(self), name=self.name, config=asdict(cfg),
                    first=self.block.start, days=len(self.block),
                    seeds=phase5_seeds(cfg.master, cfg.run))


def jobs(stage: int, choices: dict) -> list[Job]:
    """Resolve a conditional stage in matched pairs, deduplicating C00."""
    sizes = SIZES if stage == 2 else (2, 3)
    return [Job(stage, a, c, n, j) for n in sizes for j in range(REPS[stage])
            for k in range(max(map(len, choices.values()))) for a in LEARNERS
            for c in choices[a][k:k+1]]


def plan() -> dict:
    """Check the ledger and upper envelope without constructing any days."""
    blocks = [Job(s, "dqn", "C00", 2, j).block
              for s in range(3) for j in range(REPS[s])]
    tests = [*VALID, LOADS["low"][1], LOADS["high"][1]]
    used = {60000, 60001, 60002, 60003, 60101, 70000, 70001, 70100}
    for group, lower in ((blocks, 60000), (tests, 70000)):
        for ids in group:
            if not (lower <= ids.start < ids.stop <= lower+10000) or used.intersection(ids):
                raise ValueError("Scenario ledger conflict")
            used.update(ids)
    counts = [len(jobs(s, {a: BANK[:k] for a in LEARNERS}))
              for s, k in enumerate((14, 3, 2))]
    if (counts != [112, 36, 80] or sum(x*y for x, y in zip(counts, DAYS)) != 101376
            or sum(x*y for x, y in zip(counts, (32, 64, 192))) != 21248):
        raise ValueError("Budget drift")
    return dict(protocol=digest(PROTOCOL), counts=counts, days=DAYS,
                blocks=list(map(list, blocks)), validation=list(map(list, tests)),
                stations=[contract(n) for n in SIZES],
                bank=[{c: asdict(Job(s, "dqn", c, 2, 0).config)
                       for c in BANK} for s in range(3)])


def advance(stage: int, results: dict[Job, list]) -> dict:
    """Use final nominal data only. One row per job, with both sizes required."""
    ledger, choices = {}, {}
    for algo in LEARNERS:
        ranks = []
        for code in sorted({x.code for x in results if x.algorithm == algo}):
            reps, energy, demand = [], [], []
            for n in (2, 3):
                panels = [results[Job(stage, algo, code, n, j)]
                          for j in range(REPS[stage])]
                if any(len(p) != len(VALID[stage]) for p in panels):
                    raise ValueError("Missing validation day")
                reps.append([fmean(d["cumulative_reward"] for d in p)/n
                             for p in panels])
                energy.append(fsum(d["battery_gain_kwh"] for p in panels for d in p))
                demand.append(fsum(d["admitted_requested_kwh"] for p in panels for d in p))
            scores = list(map(fmean, zip(*reps)))
            ranks.append(dict(code=code, score=fmean(map(fmean, reps)),
                              sd=stdev(scores), blocks=scores, eligible=min(energy)>0,
                              pooled=fsum(energy)/fsum(demand) if sum(demand) else None))
        ranks.sort(key=lambda r: (-r["score"], -(r["pooled"] or 0), r["code"]))
        k = (3, 1)[stage]
        selected = [r["code"] for r in ranks if r["eligible"]][:k]
        if len(selected) != k:
            raise ArithmeticError("Insufficient eligible configurations")
        ledger[algo] = ranks
        choices[algo] = (selected if not stage else
                         list(dict.fromkeys(["C00", *selected])))
    return dict(ledger=ledger, choices=choices)
