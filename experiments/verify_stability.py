"""Read-only C06 evidence checks. No station construction, sampling or fitting."""

from collections import Counter
from math import isclose

from ev_charging import provenance
from experiments.balanced_plan import ROOT
from experiments.balanced_run import read
from experiments.forensic_c06 import ATTEMPT, ORIGINAL, OUTPUT, consumed
from experiments.stability_v2 import GUARDS, LIMIT, records

DIGESTS = {
    "trace.jsonl": "97e6f22536d3735edb36d37a505db06909bc8fba1599c7ec14a324bb80bd039e",
    "failed.json": "6739cf0be0881a58e9dc70df8fb6d154ea3a010da1e13128e6c43bb0b00e7f1c",
    "usage.json": "f5e824943b07e2f43ae7717884f968bc8463a23e375ad4318d8dfc89a1a24157",
}


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def main() -> None:
    """Reconcile the original alarm, transition identities and signed extrema."""
    seeds = consumed()
    require(not (OUTPUT/"complete.json").exists(), "Misclassified evidence")
    for name, value in DIGESTS.items():
        require(provenance.digest(OUTPUT/name) == value, name)
    failure = read(OUTPUT/"failed.json")
    journal = list(records(OUTPUT))
    provenance.verify(journal[0]["source"])
    days = [r for r in journal if r["event"] == "day"]
    batches = [r for r in journal if r["event"] == "update"]
    mid = [r for r in journal if r["event"] == "midpoint"]
    require(tuple(r["seed"] for r in days) == seeds, "Unexpected day")
    require(len(mid) == 1 and mid[0]["day"] == 256
            and mid[0]["sha256"] == ORIGINAL["half.json"], "Midpoint")
    require(len(batches) == 10025 and failure["day"] == 418, "Clock mismatch")
    penalties = set()
    actions = []
    for day in days:
        m = day["metrics"]
        require(not m["capacity_violations"] and len(day["actions"]) == 96
                and isclose(m["grid_energy_kwh"]*.95, m["battery_gain_kwh"],
                            abs_tol=1e-10)
                and isclose(m["cumulative_reward"], -m["electricity_cost"]-5*m["unmet_kwh"],
                            abs_tol=1e-10), "Physical audit")
        penalties.update(day["penalty_rows"])
        actions.extend(day["actions"])
    hits = Counter()
    crossed = []
    for index, row in enumerate(batches, 1):
        decision = 28+4*index
        require((row["update"], row["decision"], row["synced"], row["lr"])
                == (index, decision, index % 8 == 0, .001), "Optimizer clocks")
        ids = row["insertions"]
        require(len(ids) == len(set(ids)) == 32 and
                all(max(1, decision-511) <= i <= decision for i in ids),
                "Sampling outside current buffer")
        hits.update(ids)
        require(row["penalties"] == sum(i in penalties for i in ids)
                and row["terminal_count"] == sum(i % 96 == 0 for i in ids),
                "Replay label mismatch")
        w = row["witness"]
        require(w["sampled"] == actions[w["insertion"]-1]
                and w["feasible"] == bool(w["mask"] >> w["action"] & 1)
                and w["mask"] >> w["sampled"] & 1
                and w["insertion"] == ids[w["row"]]
                and abs(w["q"]) == row["max_abs_q"]
                and w["td"] == w["target"]-w["sampled_q"], "Peak row mismatch")
        if any(row[k] > LIMIT for k in GUARDS):
            crossed.append(index)
    peaks = {k: max(r[k] for r in batches if r["day"] == 418)
             for k in ("max_abs_q", "max_abs_td", "max_abs_target", "gradient_norm")}
    require(peaks == failure["peaks"] and
            read(ATTEMPT/"failed.json")["error"] ==
            repr(ArithmeticError(f"Stability threshold at {seeds[-1]} {peaks}")),
            "Original alarm mismatch")
    require(crossed == [10017, 10021, 10024], "Guard mismatch")
    print("Verified updates, days, crossings", len(batches), len(days), crossed)
    print("Penalty insertions, touched, draws", len(penalties),
          len(penalties.intersection(hits)), sum(hits[i] for i in penalties))
    for i in crossed:
        print(i, batches[i-1]["witness"])
    print("Original logged seconds + forensic seconds",
          sum(float(p.read_text()) for p in ROOT.glob("clock-*.end"))
          + read(OUTPUT/"usage.json")["seconds"])


if __name__ == "__main__":
    main()
