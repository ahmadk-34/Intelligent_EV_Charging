"""Run and export one local simulator verification demonstration."""

import argparse
import csv
import json
import platform
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import asdict, replace
from itertools import chain
from pathlib import Path

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    ChargingStationEnv,
    PublicStationInfo,
    StationObservation,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import RandomPolicy
from ev_charging.recording import (
    Recording, checks, outcome, run_episode, summarize,
)
from ev_charging.report import render_report


class VerificationInputs:
    """Keep the original callable interface for verification runs."""

    def __init__(self, seed: int) -> None:
        self._policy = RandomPolicy(seed)

    def __call__(
        self, state: StationObservation, public: PublicStationInfo,
    ) -> int:
        """Select from the public action order using only the current mask."""
        return self._policy.select_action(state, public)


def _revision() -> dict[str, str | bool | None]:
    """Read local provenance without contacting a remote or recording paths."""
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}


def _station_rows(day: Recording) -> Iterator[dict[str, object]]:
    """Group all admissions and rejections at start, departures at end."""
    minutes = day.config.step_minutes
    arrivals = {}
    for session in day.sessions:
        arrivals.setdefault(session.arrival_step, []).append(session)
    for row in day.intervals:
        info = row.info
        t = info.step
        batch = arrivals.get(t, ())
        yield {
            "step": t, "start_minute": t * minutes,
            "end_minute": (t + 1) * minutes,
            "price_cu_per_kwh": info.price_per_kwh,
            "action_index": row.action_index,
            "action_kw": json.dumps(row.action_kw),
            "requested_kw": row.requested_kw,
            "instantaneous_kw": info.instantaneous_kw,
            "average_kw": info.average_kw,
            "grid_capacity_kw": row.before.grid_capacity_kw,
            "grid_energy_kwh": info.grid_energy_kwh,
            "battery_gain_kwh": info.battery_gain_kwh,
            "loss_kwh": info.loss_kwh,
            "electricity_cost_cu": info.electricity_cost,
            "departure_shortage_kwh": info.departure_shortage_kwh,
            "shortage_penalty_cu": info.shortage_penalty,
            "reward_cu": row.reward,
            "cumulative_cost_cu": row.totals.electricity_cost,
            "cumulative_reward_cu": row.totals.cumulative_reward,
            "occupied_start": sum(v is not None for v in row.before.slots),
            "admitted_start": json.dumps(
                [[s.slot, s.vehicle_id] for s in batch if s.slot is not None]
            ),
            "rejected_start": json.dumps(
                [s.vehicle_id for s in batch if s.slot is None]
            ),
            "departed_end": json.dumps(
                [s.vehicle_id for s in info.slots if s.departed]
            ),
        }


def _charger_rows(day: Recording) -> Iterator[dict[str, object]]:
    """Join old occupants to their meters before looking up next occupants."""
    outcomes = {s.vehicle_id: outcome(s) for s in day.sessions}
    for t, row in enumerate(day.intervals):
        following = (day.intervals[t + 1]
                     if t + 1 < len(day.intervals) else None)
        for slot, meter in enumerate(row.info.slots):
            v = row.before.slots[slot]
            charge = meter.charge
            yield {
                "step": t, "slot": slot, "vehicle_id": meter.vehicle_id,
                "occupied": v is not None,
                "capacity_kwh": v.capacity_kwh if v else None,
                "soc_before": v.current_soc if v else None,
                "target_soc": v.target_soc if v else None,
                "demand_before_kwh": v.remaining_demand_kwh if v else None,
                "remaining_steps_before": v.remaining_steps if v else None,
                "power_limit_kw": v.power_limit_kw if v else None,
                "requested_kw": meter.requested_power_kw,
                "grid_energy_kwh": charge.grid_energy_kwh,
                "battery_gain_kwh": charge.battery_gain_kwh,
                "loss_kwh": charge.loss_kwh,
                "charging_hours": charge.charging_hours,
                "demand_after_kwh": meter.remaining_demand_kwh if v else None,
                "departure_outcome": (
                    outcomes[meter.vehicle_id] if meter.departed else None
                ),
                "next_vehicle_id": (
                    following.info.slots[slot].vehicle_id
                    if following else None
                ),
            }


def _csv(
    path: Path, rows: Iterator[dict[str, object]],
    columns: Sequence[str] = (),
) -> None:
    """Write full-precision values with explicit N/A for missing readings."""
    first = next(rows, None)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(first) if first else columns)
        writer.writeheader()
        if first:
            for row in chain((first,), rows):
                writer.writerow({k: "N/A" if v is None else v
                                 for k, v in row.items()})


def export(
    day: Recording, output: Path, *, action_seed: int | None = None,
    model: ArrivalModel | None = None, policy_name: str | None = None,
) -> None:
    """Write a verification trace into a new or empty results directory."""
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    summary = summarize(day)
    # Keep whole-minute boundaries integral without truncating custom steps.
    minutes = day.config.step_minutes
    if minutes == int(minutes):
        minutes = int(minutes)
    metadata = {
        "schema_version": 1,
        "config": asdict(day.config),
        "python": platform.python_version(), "git": _revision(),
        "action_seed": action_seed,
        "selector": policy_name or (
            "Uniform legal permanent ID via random.Random.choice"
            if action_seed is not None else "Manual verification commands"
        ),
        "prices_cu_per_kwh": [i.info.price_per_kwh for i in day.intervals],
        "arrival_model": asdict(model) if model else None,
        "tariff_periods_cu_per_kwh": [
            {"start_minute": start * minutes, "end_minute": end * minutes,
             "value": price}
            for start, end, price in day.tariff_bands()
        ],
        "generation": (
            "Independent Poisson counts per step at rates per charger-hour. "
            "Uniform capacity choice, uniform initial SoC, fixed target, "
            "uniform integer stay in steps clipped at the horizon."
            if model else "Manual inputs"
        ),
    }
    html = render_report(day, summary, action_seed,
                         model.demand_multiplier if model else None,
                         policy_name=policy_name)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("metadata", metadata), ("summary", summary)):
        with (output / f"{name}.json").open("x", encoding="utf-8") as stream:
            json.dump(values, stream, allow_nan=False, indent=2)
            stream.write("\n")
    _csv(output / "intervals.csv", _station_rows(day))
    _csv(output / "charger_intervals.csv", _charger_rows(day))
    _csv(output / "sessions.csv", (
        {**asdict(s), "admitted": s.slot is not None, "outcome": outcome(s)}
        for s in day.sessions
    ), ("vehicle_id", "slot", "arrival_step", "departure_step",
        "requested_kwh", "delivered_kwh", "unmet_kwh", "admitted", "outcome"))
    with (output / "report.html").open("x", encoding="utf-8") as stream:
        stream.write(html)


def generate(
    output: Path, *, chargers: int, seed: int = 42,
    demand_multiplier: float = 1.0, action_seed: int = 7,
) -> Recording:
    """Generate the synthetic inputs, run the station and export one day."""
    config = replace(SimulationConfig.for_station(chargers), random_seed=seed)
    model = ArrivalModel(demand_multiplier=demand_multiplier)
    env = ChargingStationEnv(config, model.generate(config),
                             generate_prices(config))
    day = run_episode(env, VerificationInputs(action_seed))
    export(day, output, action_seed=action_seed, model=model)
    return day


def main() -> None:
    """Parse the demonstration options and report verification failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chargers", type=int, choices=(1, 2, 3, 6),
                        required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demand-multiplier", type=float, default=1.0)
    parser.add_argument("--action-seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        day = generate(**vars(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output / "report.html")
    failed = [name for name, passed in checks(day).items() if not passed]
    if failed:
        parser.exit(1, f"Failed checks: {failed}\n")


if __name__ == "__main__":
    main()
