"""One consumed-prefix reproduction. Never dispatch any study jobs."""

import signal
from hashlib import sha256
from pathlib import Path
from time import monotonic

from ev_charging import provenance
from ev_charging.deep_episode import station
from ev_charging.deep_training import canonical
from experiments.balanced_plan import PROTOCOL, ROOT, Job
from experiments.balanced_run import LIMIT, SECONDS, read, rss, storage
from experiments.stability_v2 import (
    Journal, ObservedDouble, durable, recorded_day, stop_if_unstable,
)
from tests.check_torch_environment import configure, verified_manifest

OUTPUT = ROOT.parent/"deep_stability_v2"
JOB = Job(1, "double_dqn", "C06", 2, 1)
ATTEMPT = ROOT/JOB.name/"8c8ffe63ee0345ad891cf05196ca3d49"
ORIGINAL = {
    "started.json": "2489573ce528a2343908a27226bc7eb5ad92b079781bc298b2c5f23ec7f1d87f",
    "days.log": "0ad7b3feb5140bb781297f1b72fa2b83bd7194e805730e4069a31d02c3b1f0ca",
    "half.json": "8b61311d56e7768a84804a2ba3e133ce25052f066a17597e44fcdc746328cffc",
    "failed.json": "f867bbde3cb5480a8673127a45763a2f7fce29587af0847984ba31c1e090909e",
}
PROTOCOL_SHA = "aa1ac96cb449b08d0a8804ca22bed9af03d5600b2cd11fca93a06947957609ac"
SOURCE_SHA = "11db14690aab8370ebb78f490f58d830997df831f07a0737e34015fc795e7777"
MAX_SECONDS = 420


def consumed() -> tuple[int, ...]:
    """Read authenticated input IDs without enumerating future study days."""
    if (provenance.digest(PROTOCOL) != PROTOCOL_SHA
            or provenance.digest(ROOT/"protocol.json") != SOURCE_SHA
            or any(provenance.digest(ATTEMPT/k) != v for k, v in ORIGINAL.items())
            or canonical(read(ATTEMPT/"started.json")) != canonical(JOB.describe())):
        raise ValueError("Original evidence mismatch")
    provenance.verify(read(ROOT/"protocol.json")["source"])
    ids = tuple(map(int, (ATTEMPT/"days.log").read_text().split()))
    if ids != tuple(range(61212, 61630)):
        raise ValueError("Unexpected consumed prefix")
    return ids


def main() -> None:
    start = monotonic()
    if OUTPUT.exists():
        raise FileExistsError("One forensic attempt only")
    configure()
    seeds = consumed()
    prior = sum(float(f.with_suffix(".end").read_text())
                for f in ROOT.glob("clock-*.start"))
    used = storage()
    if prior+600 >= SECONDS or used+100_000_000 >= LIMIT:
        raise TimeoutError("Insufficient cumulative headroom")
    header = dict(role="forensic only", original=ORIGINAL,
                  source=verified_manifest("experiments.forensic_c06"),
                  job=JOB.describe(), seconds_before=prior, bytes_before=used)

    def check(*alarm) -> None:
        if (alarm or monotonic()-start >= MAX_SECONDS-2 or rss() >= 4*1024**3
                or (OUTPUT/"trace.jsonl").stat().st_size >= 95_000_000):
            raise TimeoutError("Forensic budget")

    signal.signal(signal.SIGALRM, check)
    with Journal(OUTPUT, header) as journal:
        signal.setitimer(signal.ITIMER_REAL, MAX_SECONDS-(monotonic()-start))
        try:
            learner = ObservedDouble(JOB.config)
            learner.attach(journal)
            for seed in seeds:
                check()
                env = station(JOB.n, seed, "training")
                _, updates = recorded_day(learner, env, check)
                if stop_if_unstable(journal, seed, updates):
                    break
                if journal.day == 256:
                    model = learner.online.to_json().encode()
                    if model != (ATTEMPT/"half.json").read_bytes():
                        raise ArithmeticError("Midpoint mismatch")
                    journal.emit("midpoint", sha256=sha256(model).hexdigest())
            else:
                journal.fail("no crossing in consumed prefix")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            durable(OUTPUT/"usage.json", dict(seconds=monotonic()-start, peak_rss=rss(),
                                              days=journal.day, updates=journal.update))
    print(read(OUTPUT/"failed.json"))
    print(read(OUTPUT/"usage.json"))


if __name__ == "__main__":
    main()
