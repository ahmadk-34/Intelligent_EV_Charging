"""Paired day and block descriptions, with shared crossed bootstrap weights."""

from collections import Counter
from math import fsum
from random import Random
from statistics import fmean, median, stdev

from ev_charging.agents.dqn import torch
from ev_charging.evaluation.aggregation import RATIOS

REWARD = "cumulative_reward"
BILL = "electricity_cost"
RATE = {k: RATIOS[k] for k in ("admitted_fulfillment", "admitted_completion_rate",
                               "all_offer_fulfillment", "all_offer_completion_rate")}
RAW = (REWARD, BILL, "grid_energy_kwh", "battery_gain_kwh", "loss_kwh",
       "admitted_requested_kwh", "offered_requested_kwh", "unmet_kwh", "admitted",
       "offered", "rejected", "completed", "capacity_violations", "contention",
       "opportunities", "active", "grid_use", "peak_instantaneous_kw",
       "peak_average_kw", "all_offer_unmet_kwh")
METRICS = (*RAW, *RATE, "utilization")
NUM = 10000


def ratio(a, b):
    return a/b if b else None


def mean(values):
    """Drop only genuinely undefined values."""
    data = [x for x in values if x is not None]
    return fmean(data) if data else None


def describe(values: list) -> dict:
    valid = [v for v in values if v is not None]
    return dict(mean=mean(valid), median=median(valid) if valid else None,
                sd=stdev(valid) if len(valid) > 1 else None,
                undefined=len(values)-len(valid))


def summary(panel: list[list], n: int) -> dict:
    """One observation per day after averaging over the trained policies."""
    rows = [row for block in panel for row in block]
    days = list(zip(*panel, strict=True))
    metrics = {}
    for key in METRICS:
        by_day = [mean(x[key] for x in col) for col in days]
        blocks = [mean(x[key] for x in p) for p in panel]
        metrics[key] = dict(**describe(by_day), blocks=blocks,
                            block_sd=describe(blocks)["sd"],
                            missing_rows=sum(x[key] is None for x in rows))
    for key, (top, bottom) in {**RATE, "utilization": ("active", "opportunities")}.items():
        metrics[key]["pooled"] = ratio(fsum(x[top] for x in rows),
                                       fsum(x[bottom] for x in rows))
    split = median(d[0]["offered_requested_kwh"]/n for d in days)
    groups = {}
    for high in (False, True):
        group = [d for d in days if (d[0]["offered_requested_kwh"]/n >= split) == high]
        groups["high" if high else "low"] = dict(
            count=len(group), reward=mean(mean(x[REWARD] for x in d) for d in group),
            contention=mean(mean(x["contention"] for x in d) for d in group))
    return dict(metrics=metrics, split=split, strata=groups,
                worst=min((fmean(x[REWARD] for x in d), d[0]["seed"]) for d in days),
                actions=dict(Counter(a for row in rows for a in row["actions"])))


def weights(rng: Random, count: int, repeats: int = NUM):
    """Flatten outer products of resampled multiplicities in block-major order."""
    blocks, days = [], []
    for _ in range(repeats):
        b = [0]*5
        d = [0]*count
        for _ in range(5):
            b[rng.randrange(5)] += 1
        for _ in range(count):
            d[rng.randrange(count)] += 1
        blocks.append(b)
        days.append(d)
    x = torch.tensor(blocks, dtype=torch.float64)
    y = torch.tensor(days, dtype=torch.float64)
    return (x[:, :, None]*y[:, None, :]).flatten(1)


def estimates(panel: list[list], matrix) -> dict:
    """Append the original estimate after all draws. Ratios use weighted sums."""
    if len(panel) not in (1, 5):
        raise ValueError("Incomplete matched panel")
    rows = [d for block in (panel*5 if len(panel) == 1 else panel) for d in block]
    x = torch.tensor([[r[k] for k in RAW] for r in rows], dtype=torch.float64)
    z = torch.cat([matrix @ x, x.sum(0, keepdim=True)], dim=0)
    values = dict(zip(RAW, (z/len(rows)).T, strict=True))
    for key, (a, b) in {**RATE, "utilization": ("active", "opportunities")}.items():
        values[key] = z[:, RAW.index(a)]/z[:, RAW.index(b)]
    return values


def interval(vector) -> dict:
    """Nearest ranks for exactly 10,000 draws. Withhold on any undefined draw."""
    if len(vector) != NUM+1:
        raise ValueError("Wrong resample count")
    draws = vector[:-1]
    missing = int((~draws.isfinite()).sum().item())
    point = vector[-1].item() if vector[-1].isfinite().item() else None
    bounds = [None, None] if missing else draws.sort().values[[249, 9749]].tolist()
    return dict(point=point, low=bounds[0], high=bounds[1], missing=missing)


def contrast(a: dict, b: dict) -> dict:
    """Direction is always first minus second. Apply the historical margin only."""
    out = {key: interval(a[key]-b[key]) for key in METRICS}
    service = [out[key] for key in list(RATE)[:2]]
    if any(v["low"] is None for v in service):
        label = "Undefined"
    elif all(v["low"] >= -.02 and v["high"] <= .02 for v in service):
        label = "Comparable"
    elif any(v["high"] < -.02 for v in service):
        label = "Deficit"
    elif any(v["low"] > .02 for v in service):
        label = "Higher on at least one measure"
    else:
        label = "Unresolved"
    return dict(metrics=out, service=label,
                saving=label == "Comparable" and out[BILL]["high"] < 0)
