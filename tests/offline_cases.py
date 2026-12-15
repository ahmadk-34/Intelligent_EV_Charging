"""Controlled offline fixtures shared by tests and local result exports."""

from dataclasses import replace

from ev_charging.config import SimulationConfig
from ev_charging.environment.vehicle import Vehicle
from ev_charging.optimization.problem import Problem, build_problem
from ev_charging.policies import (
    EDFPolicy, FCFSPolicy, ImmediateChargingPolicy, LSTPolicy,
    PriceAwarePolicy, RandomPolicy,
)
from ev_charging.recording import Recording, run_episode


def online(problem: Problem, seed: int = 7) -> dict[str, Recording]:
    """Replay all six unmodified online methods using only public inputs."""
    env = problem.station()
    results = {}
    for policy in (RandomPolicy(seed), ImmediateChargingPolicy(), FCFSPolicy(),
                   EDFPolicy(), LSTPolicy(), PriceAwarePolicy()):
        day = run_episode(env, policy.select_action)
        problem.verify(day)
        results[type(policy).__name__] = day
    return results


def small(
    prices: tuple[float, ...], demands: tuple[float, ...], *,
    config: SimulationConfig | None = None, rating: float = 11,
    windows: tuple[tuple[int, int], ...] = (),
) -> Problem:
    """Construct exact requested kWh via power-of-two battery capacity."""
    cfg = config or SimulationConfig.for_station(max(1, len(demands)))
    cfg = replace(cfg, duration_hours=len(prices) * cfg.step_hours)
    offers = []
    for i, demand in enumerate(demands):
        start, end = windows[i] if windows else (0, len(prices))
        offers.append(Vehicle(
            vehicle_id=str(i), capacity_kwh=64, initial_soc=0,
            target_soc=demand / 64, max_power_kw=rating, arrival_step=start,
            departure_step=end, episode_intervals=len(prices),
        ))
    return build_problem(cfg, offers, prices)


def fixtures() -> dict[str, Problem]:
    """Supply cases A–N. The driver limits case M to one search state."""
    pair = (2.6125, 2.6125)
    falling = (1.2, 0.3)
    single = SimulationConfig()
    custom = SimulationConfig(
        step_minutes=30, charging_efficiency=0.8, power_levels_kw=(0, 2, 4),
        charger_power_limit_kw=4, grid_capacity_kw=4, shortage_penalty=0.75,
        discount_factor=0.8,
    )
    return {
        "A": small((0.6,), pair[:1]),
        "B": small(falling, pair[:1]),
        "C": small(falling, (5.225,)),
        "D": small(falling, (6,)),
        "E": small(falling, pair),
        "F": small((0.6,), (0.1, 2.5)),
        "G": small((6,), pair[:1]),
        "H": small((0.3, 0.6), pair, windows=((0, 2), (0, 1))),
        "I": small((0.6, 0.3, 1.2), (4, 4), windows=((0, 2), (1, 3))),
        "J": small((0.6,), (2,), rating=7),
        "K": small((0.6,), (0, 5), config=single),
        "L": small((0.8, 0.4), (2.4,), config=custom),
        "M": small(falling, (4,)),
        "N": small(falling, (2, 4, 1), config=single,
                   windows=((0, 1), (0, 2), (1, 2))),
    }
