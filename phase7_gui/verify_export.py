"""Independent audit of an exported Phase 7 replay (standard-library only)."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_gui as gui
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.recording import run_episode, checks
from ev_charging.agents.features import StationFeatureEncoder


def compare(a, b, label=""):
    if isinstance(a, dict):
        gui.require(a.keys() == b.keys(), label + ": different fields")
        for k, v in a.items():
            compare(v, b[k], label + "/" + k)
    elif isinstance(a, (list, tuple)):
        gui.require(len(a) == len(b), label + ": different length")
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, label + f"/{j}")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        gui.require(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12),
                    label + ": different value")
    else:
        gui.require(a == b, label + ": different value")


def verify_export(path: Path):
    d = gui.read_json(path)
    gui.require(d["schema"] == "phase7-replay/1", "Unexpected replay schema")
    size, scene = d["config"]["num_chargers"], d["scenario"]
    cfg, offers, prices = gui.development_inputs(size, scene)
    gui.require(gui.json_identity(cfg, offers, prices) == d["inputs_sha256"],
                "Scenario input fingerprint mismatch")
    models = {}
    if any(d[k]["name"] in ("dqn", "double_dqn") for k in ("controller_a", "controller_b")):
        gui.require(d["approved_model_lock"] == gui.LOCK_HASH, "Wrong approved lock")
        models = {(m["size"], m["algorithm"]): m for m in gui.verified_catalogue()}
    for key in ("controller_a", "controller_b"):
        r = d[key]
        actions = [i["action"] for i in r["intervals"]]
        env = ChargingStationEnv(cfg, offers, prices)
        recorded = run_episode(env, lambda obs, info: actions[obs.step])
        gui.require(all(checks(recorded).values()), "Replay invariants failed")
        reference = gui.serialize_recording(recorded)
        for k, value in reference.items():
            compare(value, r[k], key + "/" + k)
        print(f"{r['name']}: all 96 recorded actions and displayed measurements verified.")
        if r["name"] in ("dqn", "double_dqn"):
            m = models[size, r["name"]]
            gui.require(r["identity"]["sha256"] == m["sha256"], "Export checkpoint identity mismatch")
            file = gui.ROOT / "results/demonstrations/deep_amended" / m["name"] / "nominal.json"
            gui.require(gui.digest(file) == m["sha256"], "Frozen checkpoint digest mismatch")
            model = gui.read_json(file)
            layers = model["layers"]
            env = ChargingStationEnv(cfg, offers, prices)
            enc = StationFeatureEncoder(env.public_info)
            unique, tied = 0, 0

            def choose(obs, info):
                nonlocal unique, tied
                values = enc.encode(obs)
                for j, layer in enumerate(layers):
                    values = [math.fsum(w * x for w, x in zip(row, values, strict=True)) + bias
                              for row, bias in zip(layer["weights"], layer["bias"], strict=True)]
                    if j < len(layers) - 1:
                        values = ([max(0.0, v) for v in values]
                                  if m["config"]["activation"] == "relu"
                                  else [math.tanh(v) for v in values])
                legal = [j for j, ok in enumerate(obs.action_mask) if ok]
                best = max(values[j] for j in legal)
                maxima = [j for j in legal if math.isclose(values[j], best,
                                                            rel_tol=1e-12, abs_tol=1e-12)]
                actual = actions[obs.step]
                gui.require(actual in maxima, f"Independent Q-value mismatch at step {obs.step}")
                if len(maxima) == 1:
                    unique += 1
                else:
                    tied += 1
                return actual

            run_episode(env, choose)
            exact = str(m["evaluation_seed"])
            if str(r["identity"]["evaluation_seed"]) != exact:
                print("Old export: browser rounded the 64-bit seed; exact value from locked catalogue:", exact)
            print(f"Independent masked Q-value check: {unique} unique maxima; {tied} numerical ties.")
        else:
            fresh = gui.simulate(cfg, offers, prices, r["name"])
            for k in fresh:
                compare(fresh[k], r[k], key + "/" + k)
            print(f"{r['name']}: independently reselected the same 96 actions.")
    print("PHASE 7 EXPORT AUDIT PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    verify_export(parser.parse_args().export)
