"""Bounded, timed Step 5.4F integration diagnostic on development days."""

import json
import resource
import sys
from collections import Counter
from dataclasses import asdict
from time import perf_counter

from ev_charging.agents.dqn import DQN, DQNConfig
from ev_charging.deep_episode import train_day
from tests.check_torch_environment import configure, verified_manifest


def measure(n: int) -> dict:
    """Verify clock boundaries, learning, terminal counts and replay sizes."""
    start = perf_counter()
    agent = DQN(DQNConfig(chargers=n, run=n))
    setup = perf_counter() - start
    initial = agent.online.to_json()
    times, rows = Counter(), []
    for seed in (42, 117, 731):
        day = train_day(agent, seed, "development")
        times.update(day.seconds)
        rows.append(asdict(day))
    updates = [u for row in rows for u in row["updates"]]
    checks = (
        agent.online.to_json() != initial, agent.target.to_json() != initial,
        len(agent.replay) == agent.decisions == 288,
        sum(t.terminal for t in agent.replay) == 3,
        all(t.mask.allows(t.action) for t in agent.replay),
        [u["decision"] for u in updates] == list(range(32, 289, 4)),
        all(u["synced"] == (u["update"] % 8 == 0) for u in updates),
        any(u["gradient_norm"] > 0 for u in updates),
    )
    if not all(checks):
        raise AssertionError((n, checks))
    serialize = perf_counter()
    json.dumps(rows, allow_nan=False)
    dump_seconds = perf_counter() - serialize
    wall = sum(row["episode"]["runtime_seconds"] for row in rows)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(config=asdict(agent.config), days=rows, setup_s=setup,
                update_count=len(updates), seconds=times, elapsed_s=wall,
                residual_s=wall - sum(times.values()), json_s=dump_seconds,
                peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024))


def main() -> None:
    """Keep measured wall times distinct from budget projections."""
    configure()
    manifest = verified_manifest("tests.check_deep_integration")
    results = [measure(n) for n in (1, 2, 3, 6)]
    print(json.dumps(dict(provenance=manifest, results=results),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
