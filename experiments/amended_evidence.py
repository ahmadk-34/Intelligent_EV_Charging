"""Phase 5 cross-version evidence, resource meter and durable gzip journal."""

import fcntl
import gzip
import json
import os
import signal
import zlib
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic, time
from uuid import uuid4

from ev_charging import provenance
from ev_charging.deep_training import canonical
from experiments.balanced_analysis import checked
from experiments.balanced_plan import BANK, PROTOCOL, ROOT, jobs, plan
from experiments.balanced_run import (
    LEARNERS, LIMIT, SECONDS, publish, read, rss, verify,
)
from experiments.forensic_c06 import OUTPUT, consumed
from experiments.stability_v2 import Journal
from experiments.verify_stability import DIGESTS, require

OUT = ROOT.parent/"deep_amended"
APPROVAL = Path("docs/DEEP_AMENDMENT_APPROVAL.md")
APPROVED = "fdeed68bdffda4b799178bd27f5277bdcbb33e436535873c3a820b87664a358a"
V1 = "5b428fc4c6316e1c44246d96605085991ee0e35e0a5672c4a31038b4eda56aa6"
PRIOR = 1821.57 + 120  # Includes conservative diagnostic and preflight debits.


def fingerprint(obj: object) -> str:
    return sha256(canonical(obj).encode()).hexdigest()


def locked(name: str):
    path = OUT/(name+".json")
    require(provenance.digest(path) == (OUT/(name+".sha256")).read_text(), name)
    return read(path)


def seal(name: str, obj: object) -> str:
    """Idempotent publication. Never accept partially anchored evidence."""
    path = OUT/(name+".json")
    digest = OUT/(name+".sha256")
    if not path.exists() and not digest.exists():
        publish(digest, publish(path, canonical(obj)))
    require(canonical(locked(name)) == canonical(obj), f"Changed {name}")
    return digest.read_text()


def legacy() -> dict:
    """Check the pre-amendment tree, provenance closures and original jobs."""
    require(provenance.digest(APPROVAL) == APPROVED, "Approval drift")
    require(provenance.digest(Path("docs/DEEP_RL_AMENDMENT.md")) ==
            "fdf986c7d846c4b84a3d115a9e1815e040c5ffc93874c7dce02f3bf2306951aa",
            "Draft drift")
    require(fingerprint({str(p): provenance.digest(p) for p in ROOT.rglob("*")
                         if p.is_file()}) == V1, "Original study drift")
    require(len(consumed()) == 418, "Invalid forensic prefix")
    for name, digest in DIGESTS.items():
        require(provenance.digest(OUTPUT/name) == digest, name)
    with (OUTPUT/"trace.jsonl").open("rb") as stream:
        provenance.verify(json.loads(stream.readline().split(b" ", 1)[1])["source"])
    require(canonical(checked("protocol")["plan"]) == canonical(plan()), "Plan drift")
    choices = checked("screen_results")["choices"]
    for s, label in enumerate(("screen", "finalist")):
        assigned = jobs(s, choices if s else {a: BANK for a in LEARNERS})
        require(canonical(checked(label)["jobs"]) ==
                canonical([j.describe() for j in assigned]), "Assignment drift")
        for j in assigned[:7 if s else 112]:
            path, = (ROOT/j.name).glob("*/complete.json")
            require(provenance.digest(path) == (ROOT/(j.name+".sha256")).read_text(),
                    "Original manifest")
            verify(j, path.parent, provenance.digest(ROOT/(label+".json")))
    return choices


def usage() -> int:
    """Aggregate bytes over all three study roots, including incomplete files."""
    return sum(p.stat().st_size for base in (ROOT, OUTPUT, OUT)
               for p in base.rglob("*") if p.is_file())


class Meter:
    def __init__(self):
        self.start = monotonic()
        self.prior = PRIOR
        for p in OUT.glob("session-*.start"):
            end = p.with_suffix(".end")
            if not end.exists():
                publish(end, str(max(0, time()-float(p.read_text()))))
            self.prior += float(end.read_text())
        self.path = OUT/f"session-{uuid4().hex}.start"
        publish(self.path, str(time()))
        self.used = usage()
        self.scan = self.start

    def elapsed(self) -> float:
        return self.prior + monotonic()-self.start

    def check(self, reserve: int = 60) -> None:
        if monotonic()-self.scan >= 10:
            self.used = usage()
            self.scan = monotonic()
        if (self.elapsed() >= SECONDS-reserve or rss() >= 4*1024**3
                or self.used >= LIMIT-100_000_000):
            raise TimeoutError("Aggregate resource guard")

    def boundary(self, reserve: int = 60) -> None:
        self.used = usage()
        self.scan = monotonic()
        self.check(reserve)


@contextmanager
def session():
    OUT.mkdir(exist_ok=True)
    with (OUT/"writer.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter()

        def stop(*_):
            raise TimeoutError("Hard elapsed deadline")

        signal.signal(signal.SIGALRM, stop)
        try:
            meter.check()
            signal.setitimer(signal.ITIMER_REAL, SECONDS-meter.elapsed()-20)
            yield meter
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            publish(meter.path.with_suffix(".end"), str(monotonic()-meter.start))
            print("charged seconds/bytes/peak RSS", meter.elapsed(), usage(), rss(),
                  flush=True)


class Compressed(Journal):
    """A gzip stream with independently readable, synced event prefixes."""

    def __init__(self, root: Path, header: dict):
        self.codec = zlib.compressobj(3, zlib.DEFLATED, 31)
        self.plain = sha256()
        super().__init__(root, header)

    def emit(self, event: str, **data) -> None:
        if self.closed:
            raise RuntimeError("Journal closed")
        self.log = self.root/"trace.jsonl.gz"
        body = canonical(dict(event=event, day=self.day, update=self.update, **data))
        digest = sha256((self.chain+body).encode()).hexdigest()
        line = (digest+" "+body+"\n").encode()
        self.plain.update(line)
        with self.log.open("ab") as out:
            out.write(self.codec.compress(line)+self.codec.flush(zlib.Z_SYNC_FLUSH))
            out.flush()
            os.fsync(out.fileno())
        self.chain = digest

    def __exit__(self, kind, exc, traceback):
        super().__exit__(kind, exc, traceback)
        with self.log.open("ab") as out:
            out.write(self.codec.flush())
            out.flush()
            os.fsync(out.fileno())
        self.closed = True


def inspect_trace(path: Path, plain: str, chain: str) -> tuple[int, int]:
    """Independently reconstitute every line and verify order and final root."""
    last = "0"*64
    digest = sha256()
    days = updates = 0
    with gzip.open(path/"trace.jsonl.gz", "rb") as stream:
        for line in stream:
            digest.update(line)
            tag, body = line.rstrip(b"\n").split(b" ", 1)
            last = sha256(last.encode()+body).hexdigest()
            require(tag.decode() == last, "Broken trace")
            item = json.loads(body)
            if item["event"] == "day":
                days += 1
                require(item["day"] == days, "Missing day")
            if item["event"] == "update":
                updates += 1
                require(item["update"] == updates, "Missing update")
    require(digest.hexdigest() == plain and last == chain, "Raw trace drift")
    return days, updates
