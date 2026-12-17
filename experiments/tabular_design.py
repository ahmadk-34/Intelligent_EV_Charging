"""Predeclared Step 4.6 splits, controlled comparisons and selection rules."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from random import Random
from statistics import fmean, stdev

from ev_charging.agents.tabular import TabularEncoder
from ev_charging.scenarios import Scenarios, SeedPartitions
from ev_charging.training import Exploration


ALGORITHMS = ("q_learning", "sarsa")
SPLIT_SEED = 46017
TIE_SEED = 460001
SCHEDULES = {
    "constant": Exploration("constant", 0.3),
    "linear": Exploration("linear", 0.6, 0.1),
    "exponential": Exploration("exponential", 0.6, 0.1, 0.995),
}
BUDGETS = {"replay": 24, "budget": 5000, "rates": 500,
           "bins": 500, "confirm": 2000}
LOADS = (1, 0.5, 3)


def partitions() -> SeedPartitions:
    """Allocate IDs without generating any simulation inputs."""
    ids = list(range(10000, 35400))
    Random(SPLIT_SEED).shuffle(ids)
    return SeedPartitions(training=tuple(ids[:25000]),
                          validation=tuple(ids[25000:25144]),
                          test=tuple(ids[25144:]))


@dataclass(frozen=True)
class Candidate:
    """One matched setting within an algorithm and stage."""

    alpha: float
    schedule: str
    bins: str = "current"
    initial: int = 0

    def __post_init__(self) -> None:
        if self.alpha not in (0.05, 0.2, 0.5) or (
            self.schedule not in SCHEDULES
        ):
            raise ValueError("Unexpected rate or schedule")
        if self.bins not in ("current", "coarse", "fine") or (
            type(self.initial) is not int or self.initial not in (0, -25)
        ):
            raise ValueError("Unexpected partition or initialization")

    @property
    def name(self) -> str:
        """Stable cell identifier and exact-tie ordering."""
        return f"{self.alpha}-{self.schedule}-{self.bins}-{self.initial}"

    def encoder(self, days: Scenarios) -> TabularEncoder:
        """Implement the three Step 4.1 candidate resolutions."""
        info = days.public_info
        if self.bins == "coarse":
            return TabularEncoder(
                info, time_bin_steps=4, remaining_edges=(1, 4, 16),
                energy_edges_kwh=(2.6125, 10.45, 20.9),
            )
        if self.bins == "fine":
            return TabularEncoder(info, remaining_edges=tuple(range(1, 96)))
        return TabularEncoder(info)


@dataclass(frozen=True)
class Trial:
    """An independent fit with a matched scenario block."""

    index: int
    stage: str
    algorithm: str
    candidate: Candidate
    rep: int

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS or self.stage not in BUDGETS:
            raise ValueError("Unknown algorithm or stage")
        n = {"replay": 1, "confirm": 5}.get(self.stage, 3)
        if type(self.rep) is not int or not 0 <= self.rep < n:
            raise ValueError("Invalid repetition")
        if type(self.index) is not int or self.index < 0:
            raise ValueError("Invalid trial ID")

    @property
    def policy_seed(self) -> int:
        return 7 if self.stage == "replay" else 600000 + self.index

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return {
            "replay": (0, 8, 16, 24),
            "budget": (0, 100, 500, 2000, 5000),
            "confirm": (0, 2000),
        }.get(self.stage, (500,))

    def days(self, split: SeedPartitions) -> tuple[Scenarios, Scenarios]:
        """Only development, training and validation roles can be built."""
        if self.stage == "replay":
            return Scenarios(tuple(range(100, 108)) * 3), Scenarios(
                tuple(range(108, 112)),
            )
        confirm = self.stage == "confirm"
        start = 15000 + 2000 * self.rep if confirm else 5000 * self.rep
        train = split.training[start:start + BUDGETS[self.stage]]
        val = split.validation[48:] if confirm else split.validation[:48]
        expected = 96 if confirm else 48
        if len(train) != BUDGETS[self.stage] or len(val) != expected:
            raise ValueError("Incomplete split")
        return Scenarios(train, "training", split), Scenarios(
            val, "validation", split,
        )


def candidates(stage: str, ranked: list[Candidate]) -> list[Candidate]:
    """Advance only the prescribed cells after scoring both algorithms."""
    if stage == "replay":
        return [Candidate(0.2, "linear", initial=x) for x in (0, -25)]
    if stage == "budget":
        return [Candidate(0.2, "constant")]
    if stage == "rates":
        return [Candidate(a, s)
                for a, s in product((0.05, 0.2, 0.5), SCHEDULES)]
    if stage == "bins" and len(ranked) == 9:
        best = ranked[0]
        return [Candidate(best.alpha, best.schedule, b, q)
                for b, q in product(("current", "coarse", "fine"), (0, -25))]
    if stage == "confirm" and len(ranked) == 6:
        return ranked[:2]
    raise ValueError("Incomplete previous stage")


def rank(scores: dict[Candidate, list[float]], n: int) -> list[Candidate]:
    """Maximize unrounded nominal mean reward with a reproducible tie rule."""
    if not scores or any(len(v) != n or not all(map(isfinite, v))
                         for v in scores.values()):
        raise ValueError("Missing or invalid scores")
    return sorted(scores, key=lambda c: (-fmean(scores[c]), c.name))


def interval(values: list[float]) -> dict:
    """Conditional t interval over independent training blocks."""
    n = len(values)
    if n not in (1, 3, 5) or not all(map(isfinite, values)):
        raise ValueError("Unexpected block scores")
    avg = fmean(values)
    sd = stdev(values) if n > 1 else None
    margin = {1: 0, 3: 4.303, 5: 2.776}[n] * (sd or 0) / n**0.5
    return dict(mean=avg, sd=sd, low=avg - margin, high=avg + margin,
                values=values)
