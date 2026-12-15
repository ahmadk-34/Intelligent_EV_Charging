"""Price and capacity diagnostics kept outside the online decision path."""

import json
from collections import defaultdict
from dataclasses import replace
from math import fsum, isclose

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo,
)
from ev_charging.environment.tariffs import DEFAULT_TARIFF
from ev_charging.environment.vehicle import Vehicle
from ev_charging.policies import (
    EDFPolicy, ImmediateChargingPolicy, LSTPolicy, PriceAwarePolicy,
)
from ev_charging.policies._shared import battery_gains
from ev_charging.policies.price_aware import future_windows
from ev_charging.recording import Recording, checks, run_episode


def fixture(
    prices: tuple[float, ...], *demands: float,
    limit: float = 11, end: int | None = None,
    config: SimulationConfig | None = None,
) -> ChargingStationEnv:
    """Use exact binary scaling for initial demands, all admitted at zero."""
    cfg = config or SimulationConfig.for_station(max(1, len(demands)))
    cfg = replace(cfg, duration_hours=cfg.step_hours * len(prices))
    offers = [
        Vehicle(vehicle_id=str(i), capacity_kwh=64, initial_soc=0,
                target_soc=d / 64, max_power_kw=limit, arrival_step=0,
                departure_step=end or len(prices),
                episode_intervals=len(prices))
        for i, d in enumerate(demands)
    ]
    return ChargingStationEnv(cfg, offers, prices)


def tariff_rows(day: Recording) -> list[dict[str, object]]:
    """Aggregate actual interval meters by distinct grid price."""
    defaults = sorted({period.value for period in DEFAULT_TARIFF})
    names = dict(zip(defaults, ("off_peak", "standard", "peak"), strict=True))
    groups = defaultdict(list)
    for row in day.intervals:
        groups[row.info.price_per_kwh].append(row.info)
    rows = []
    for price, meters in sorted(groups.items()):
        grid = fsum(m.grid_energy_kwh for m in meters)
        gain = fsum(m.battery_gain_kwh for m in meters)
        bill = fsum(m.electricity_cost for m in meters)
        total = day.metrics.grid_energy_kwh
        rows.append({
            "category": names.get(price, "custom"), "grid_price": price,
            "intervals": len(meters), "grid_kwh": grid,
            "grid_fraction": grid / total if total else None,
            "battery_kwh": gain, "bill_cu": bill,
            "cu_per_grid_kwh": bill / grid if grid else None,
            "cu_per_battery_kwh": bill / gain if gain else None,
        })
    for key, expected in (
        ("grid_kwh", day.metrics.grid_energy_kwh),
        ("battery_kwh", day.metrics.battery_gain_kwh),
        ("bill_cu", day.metrics.electricity_cost),
    ):
        if not isclose(fsum(r[key] for r in rows), expected,
                       abs_tol=1e-12, rel_tol=1e-12):
            raise AssertionError(f"Tariff totals disagree for {key}")
    return rows


def decision_rows(
    day: Recording, public: PublicStationInfo,
) -> list[dict[str, object]]:
    """Reconstruct individual plans for active boundaries after recording."""
    rows = []
    capacity = (public.grid_capacity_kw * public.step_hours
                * public.charging_efficiency)
    for row in day.intervals:
        state = row.before
        windows = future_windows(state, public)
        if not windows:
            continue
        gains = battery_gains(state, public, row.action_kw)
        projected = defaultdict(float)
        details = []
        estimates = []
        for slot, window in windows.items():
            v = state.slots[slot]
            residual = v.remaining_demand_kwh - gains[slot]
            end = state.step + v.remaining_steps
            plan = {}
            for k, amount, _ in window.allocations(residual):
                projected[k] += amount
                plan[k] = amount
            estimates.append(window.estimate(residual))
            details.append({
                "slot": slot, "demand_kwh": v.remaining_demand_kwh,
                "remaining_steps": v.remaining_steps, "departure": end,
                "future_prices": public.prices_per_kwh[state.step + 1:end],
                "future_cu": estimates[-1], "relaxed_battery_kwh": plan,
            })
        overloaded = sorted(k for k, x in projected.items()
                            if x > capacity + 1e-12)
        best_now = max(fsum(battery_gains(state, public, action))
                       for action in state.feasible_actions)
        rows.append({
            "step": state.step, "price": state.price_per_kwh,
            "action_id": row.action_index,
            "action_kw": json.dumps(row.action_kw),
            "unused_reserved_kw": state.grid_capacity_kw - row.requested_kw,
            "unused_average_kw": state.grid_capacity_kw - row.info.average_kw,
            "extra_gain_possible_kwh": best_now - fsum(gains),
            "current_cu": row.info.electricity_cost,
            "estimated_cu": row.info.electricity_cost + fsum(estimates),
            "overloaded_future_steps": json.dumps(overloaded),
            "slots": json.dumps(details, allow_nan=False),
        })
    return rows


def economic_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run matched short tariff fixtures, including the competing pair."""
    cases = (
        ("shift", (2.6125,), 2),
        ("both_needed", (5.225,), 2),
        ("early_departure", (2.6125,), 1),
        ("infeasible", (6,), 2),
        ("competition", (2.6125, 2.6125), 2),
    )
    results = []
    decisions = []
    for case, demands, end in cases:
        env = fixture((1.20, 0.30), *demands, end=end)
        for policy in (ImmediateChargingPolicy(), EDFPolicy(), LSTPolicy(),
                       PriceAwarePolicy()):
            day = run_episode(env, policy.select_action)
            if not all(checks(day).values()):
                raise AssertionError(f"Economic fixture failed: {case}")
            metrics = day.metrics
            results.append({
                "case": case, "policy": type(policy).__name__,
                "demand_kwh": json.dumps(demands), "departure": end,
                "prices": json.dumps(env.public_info.prices_per_kwh),
                "action_ids": json.dumps(
                    [r.action_index for r in day.intervals]
                ),
                "battery_kwh": metrics.battery_gain_kwh,
                "completed": metrics.completed,
                "bill_cu": metrics.electricity_cost,
                "shortage_kwh": metrics.unmet_kwh,
                "reward_cu": metrics.cumulative_reward,
            })
            if isinstance(policy, PriceAwarePolicy):
                decisions.extend({"case": case, **r}
                                 for r in decision_rows(day, env.public_info))
    return results, decisions
