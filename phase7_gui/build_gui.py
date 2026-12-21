"""Generate a standalone, interactive development-day replay from existing EV code.

No server, training, new dependency, held-out scenario or historical output write.
The catalogue selects block zero before looking at any scores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import (
    EDFPolicy, FCFSPolicy, ImmediateChargingPolicy, LSTPolicy,
    PriceAwarePolicy, RandomPolicy,
)
from ev_charging.recording import checks, outcome, run_episode, summarize

SIZES = (1, 2, 3, 6)
# Sealed evaluation days are never enumerated or constructed.
SCENARIOS = {
    "nominal108": ("Nominal · seed 108", 108, 1.0),
    "nominal109": ("Nominal · seed 109", 109, 1.0),
    "stress42": ("High demand · seed 42", 42, 3.0),
}
BASELINES = {
    "Immediate": ImmediateChargingPolicy, "FCFS": FCFSPolicy,
    "EDF": EDFPolicy, "LST": LSTPolicy, "Price-Aware": PriceAwarePolicy,
}
LOCK_HASH = "8306a5a7bbe2e9378ff540f3cd2dce9529218fb692128d52e8bbe2f84e220884"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def development_inputs(size: int, scenario: str):
    """Only the three explicitly supported development scenarios are accepted."""
    require(type(size) is int and size in SIZES, "Unsupported station size")
    require(scenario in SCENARIOS, "Unapproved development scenario")
    _, seed, multiplier = SCENARIOS[scenario]
    require(0 <= seed < 10000, "Development guard")
    cfg = replace(SimulationConfig.for_station(size), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=multiplier).generate(cfg)
    return cfg, offers, generate_prices(cfg)


def verified_catalogue():
    """Verify the six demo checkpoints against the approved Phase 6 metadata.

    Reads only the lock (metadata), model manifests and frozen model files.
    Does not read final episode records, scores or reserved scenario IDs.
    """
    cat = read_json(HERE / "catalogue.json")
    lockpath = ROOT / "results/demonstrations/phase6_final/lock.json"
    require(cat["approved_phase6_lock"] == LOCK_HASH and
            digest(lockpath) == LOCK_HASH, "Phase 6 lock digest mismatch")
    locked = read_json(lockpath)
    models = [m for m in locked["models"] if m["block"] == 0]
    require(cat["models"] == models and len(models) == 6,
            "GUI model catalogue mismatch")
    return models


def restore_models():
    """Use the same detached CPU PyTorch inference as Phase 6."""
    from ev_charging.agents.dqn import torch, features_tensor
    from ev_charging.agents.features import StationFeatureEncoder
    from ev_charging.agents.network import NetworkSpec
    from ev_charging.evaluation.deep_frozen import FrozenPolicy
    from ev_charging.provenance import phase5_seeds

    require(torch is not None, "Use the previously tested ev-venv with PyTorch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(71000)
    root = ROOT / "results/demonstrations/deep_amended"
    result = {}
    for m in verified_catalogue():
        size, algorithm = m["size"], m["algorithm"]
        expected = f"confirm-{algorithm}-C01-{size}-0"
        require(size in (2, 3, 6) and algorithm in ("dqn", "double_dqn")
                and m["name"] == expected, "Invalid demo model")
        cfg = m["config"]
        require(cfg["chargers"] == size and cfg["learning_rate"] == 0.0003,
                "Wrong frozen configuration")
        manifest = root / (expected + ".json")
        require(digest(manifest) == m["manifest"], f"Manifest changed: {expected}")
        record = read_json(manifest)
        require(not record["failure"] and record["job"]["config"] == cfg
                and record["files"]["nominal.json"] == m["sha256"]
                and record["seeds"]["evaluation"] == m["evaluation_seed"],
                "Frozen manifest identity mismatch")
        path = root / expected / "nominal.json"
        require(digest(path) == m["sha256"], f"Checkpoint changed: {expected}")
        spec = NetworkSpec(8 + 10 * size, 3 ** size, tuple(cfg["hidden"]),
                           cfg["activation"],
                           seed=phase5_seeds(cfg["master"], cfg["run"])["initialization"])
        policy = FrozenPolicy(spec, path.read_text(encoding="utf-8"),
                              m["sha256"], m["evaluation_seed"])
        result[size, algorithm] = (policy, policy.restore())
    return result, torch, features_tensor, StationFeatureEncoder


def json_identity(cfg, offers, prices):
    """Fingerprint the same actual private inputs, not policy-dependent data."""
    raw = json.dumps([asdict(cfg), [asdict(v) for v in offers], prices],
                     sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def serialize_recording(day):
    """Expose recorded meters and events; no alternative physics in the UI."""
    result = []
    violations = 0
    for i in day.intervals:
        info = i.info
        violations += int(i.excess_kw > 1e-12)
        require(i.before.action_mask[i.action_index], "Infeasible recorded action")
        slots = []
        for v, s in zip(i.before.slots, info.slots, strict=True):
            slots.append({
                "id": s.vehicle_id, "soc": v.current_soc if v else None,
                "target": v.target_soc if v else None,
                "remaining_before": v.remaining_demand_kwh if v else None,
                "remaining_after": s.remaining_demand_kwh if v else None,
                "departure_step": i.before.step + v.remaining_steps if v else None,
                "limit": v.power_limit_kw if v else 0,
                "requested": s.requested_power_kw,
                "gain": s.charge.battery_gain_kwh,
                "grid": s.charge.grid_energy_kwh,
                "average": s.charge.grid_energy_kwh / day.config.step_hours,
                "departed": s.departed,
            })
        m = i.totals
        # Current totals after the ending boundary, including newly admitted cars.
        offered = m.admitted + m.rejected
        demand = m.admitted_requested_kwh + m.rejected_requested_kwh
        result.append({
            "step": i.before.step, "price": info.price_per_kwh,
            "feasible": sum(i.before.action_mask), "action": i.action_index,
            "feasible_ids": [k for k, valid in enumerate(i.before.action_mask) if valid],
            "commands": list(i.action_kw), "requested": i.requested_kw,
            "instantaneous": info.instantaneous_kw, "average": info.average_kw,
            "grid": info.grid_energy_kwh, "gain": info.battery_gain_kwh,
            "bill_interval": info.electricity_cost,
            "reward_interval": i.reward, "shortage_interval": info.departure_shortage_kwh,
            "slots": slots, "arrivals_next": list(info.admissions),
            "rejected_next": list(info.rejected_ids),
            "totals": {
                "bill": m.electricity_cost, "reward": m.cumulative_reward,
                "delivered": m.battery_gain_kwh, "shortage": m.unmet_kwh,
                "rejected_demand": m.rejected_requested_kwh,
                "offered": offered, "admitted": m.admitted, "completed": m.completed,
                "departed": m.departed, "rejected": m.rejected, "demand": demand,
                "violations": violations,
            },
        })
    summary = summarize(day)
    # Cross-check every headline exported to the UI against the original recorder.
    t = result[-1]["totals"]
    pairs = {"bill": "electricity_cost", "reward": "cumulative_reward",
             "delivered": "battery_gain_kwh", "shortage": "unmet_kwh",
             "rejected_demand": "rejected_requested_kwh", "offered": "offered",
             "admitted": "admitted", "completed": "completed",
             "departed": "departed", "rejected": "rejected",
             "demand": "offered_requested_kwh", "violations": "capacity_violations"}
    for key, original in pairs.items():
        require(math.isclose(t[key], summary[original], abs_tol=1e-12,
                             rel_tol=1e-12), f"Display mismatch: {key}")
    return {
        "intervals": result, "summary": summary,
        "sessions": [{**asdict(s), "outcome": outcome(s)} for s in day.sessions],
        "checks": checks(day),
    }


def simulate(cfg, offers, prices, name, frozen=None, backend=None):
    """Select only through the public interfaces and record the real episode."""
    env = ChargingStationEnv(cfg, offers, prices)
    if frozen is None:
        rng = Random(f"phase7-random-v1/{cfg.random_seed}")
        obj = RandomPolicy(rng.getrandbits(64)) if name == "Random" else BASELINES[name]()
        obj.reset()
        day = run_episode(env, obj.select_action)
        identity = {"type": "baseline", "stream": "phase7-random-v1" if name == "Random" else None}
    else:
        policy, model = frozen
        torch, features_tensor, encoder_class = backend
        encoder = encoder_class(env.public_info)
        rng = Random(f"ev-eval-v1/{policy.evaluation_seed}/phase7-development/{cfg.random_seed}")

        def choose(obs, info):
            require(info == encoder.public_info, "Public station changed")
            d = model.select(features_tensor(encoder.encode(obs)),
                             torch.tensor(obs.action_mask), rng)
            return d.action

        with torch.no_grad():
            day = run_episode(env, choose)
        require(model.to_json() == policy.text and
                all(not p.requires_grad and p.grad is None for p in model.parameters()),
                "Frozen model changed")
        identity = {"type": "frozen C01", "block": 0, "sha256": policy.digest,
                    "evaluation_seed": str(policy.evaluation_seed)}
    require(all(checks(day).values()), f"Recording verification failed: {name}")
    require(len(day.intervals) == cfg.intervals_per_episode == 96,
            "Incomplete recording")
    return {**serialize_recording(day), "identity": identity}


def generate(baselines_only=False):
    """Build the bounded, matched development replay catalogue."""
    models, backend = {}, None
    if not baselines_only:
        models, *backend = restore_models()
    data = {"schema": "phase7-replay/1", "mode": "development only",
            "baselines_only": baselines_only, "scenarios": {}, "sizes": list(SIZES),
            "environment": {"python": platform.python_version(), "system": platform.system(),
                            "torch": str(backend[0].__version__) if backend else None},
            "approved_model_lock": None if baselines_only else LOCK_HASH}
    count = 0
    for scenario, (label, seed, multiplier) in SCENARIOS.items():
        data["scenarios"][scenario] = {"label": label, "seed": seed,
                                       "multiplier": multiplier, "stations": {}}
        for size in SIZES:
            cfg, offers, prices = development_inputs(size, scenario)
            group = {"config": asdict(cfg), "inputs_sha256": json_identity(cfg, offers, prices),
                     "policies": {}}
            names = list(BASELINES) + ["Random"]
            if size != 1 and not baselines_only:
                names += ["dqn", "double_dqn"]
            reference = None
            for name in names:
                result = simulate(cfg, offers, prices, name,
                                  models.get((size, name)), backend)
                # Admission and rejection must match across scheduling decisions.
                ids = [(s["vehicle_id"], s["slot"], s["arrival_step"], s["departure_step"],
                        s["requested_kwh"]) for s in result["sessions"]]
                if reference is None:
                    reference = ids
                require(ids == reference, "Matched admission/session identity mismatch")
                group["policies"][name] = result
                count += 1
            data["scenarios"][scenario]["stations"][str(size)] = group
            print(f"{label} | {size} points | {len(names)} policies verified", flush=True)
    data["policy_days"] = count
    return data


def render(data):
    """Embed immutable JSON in a local HTML file; never fetch external assets."""
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    require(template.count("__REPLAY_DATA__") == 1, "Invalid GUI template")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return template.replace("__REPLAY_DATA__", payload.replace("<", "\\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines-only", action="store_true",
                   help="Explicit fallback for environments without the frozen Torch backend")
    args = p.parse_args()
    dataset = generate(args.baselines_only)
    out = HERE / "output"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = out / f"phase7_dashboard_{stamp}.html"
    with path.open("x", encoding="utf-8") as f:
        f.write(render(dataset))
    print(f"PHASE 7 REPLAY READY: {dataset['policy_days']} development policy-days.")
    print("All recorder checks passed; historical evidence was not written.")
    print("OPEN:", path)
    if sys.platform.startswith("linux") and str(path).startswith("/mnt/c/"):
        print("WINDOWS:", "C:" + str(path)[6:].replace("/", chr(92)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"PHASE 7 STOP: {type(exc).__name__}: {exc}")
