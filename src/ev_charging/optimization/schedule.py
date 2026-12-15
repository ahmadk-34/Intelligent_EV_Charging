"""Project fractional plans onto legal IDs and verify realized schedules."""

from fractions import Fraction
from math import fsum

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import battery_gains, best_index
from ev_charging.recording import Recording, run_episode

from .problem import Problem, rational, reconcile
from .relaxation import Relaxation


def project(plan: Relaxation) -> tuple[int, ...]:
    """Track cumulative planned delivery using feasible simulator commands."""
    problem = plan.problem
    env = problem.station()
    admitted = problem.admitted
    balance = [Fraction()] * len(admitted)
    delivered = [Fraction()] * len(admitted)
    factor = problem.conversion
    indices = []
    while not env.terminated:
        state = env.observation
        due = [0.0] * problem.config.num_chargers
        urgent = due.copy()
        for i, v in enumerate(admitted):
            if state.step in v.window:
                balance[i] += plan.allocations[i][state.step]
                future = v.maximum_kw * factor * (v.departure - state.step - 1)
                needed = v.demand - plan.shortages[i] - delivered[i] - future
                urgent[v.slot] = max(0.0, float(needed))
                due[v.slot] = max(0.0, float(balance[i]))
        scores = {}
        for j, allowed in enumerate(state.action_mask):
            if allowed:
                action = env.action_space[j]
                gains = battery_gains(state, env.public_info, action)
                covered = fsum(min(b, d) for b, d in zip(gains, due))
                saved = fsum(min(b, d) for b, d in zip(gains, urgent))
                scores[j] = (saved, covered, -fsum(gains), -fsum(action))
        index = best_index(scores)
        env.step_index(index)
        for i, v in enumerate(admitted):
            if state.step in v.window:
                command = rational(env.action_space[index][v.slot])
                gain = min(v.demand - delivered[i], command * factor)
                delivered[i] += gain
                balance[i] -= gain
        indices.append(index)
    return tuple(indices)


def replay(problem: Problem, ids: tuple[int, ...]) -> Recording:
    """Record permanent commands on an independent, reset simulator."""
    if len(ids) != len(problem.prices):
        raise ValueError("Expected one command per interval")

    def select(state: StationObservation, public: PublicStationInfo) -> int:
        return ids[state.step]

    day = run_episode(problem.station(), select)
    problem.verify(day)
    return day


def evaluate(problem: Problem, day: Recording) -> tuple[Fraction, Fraction]:
    """Independently price an executed schedule in the rational model."""
    problem.verify(day)
    eta = rational(problem.config.charging_efficiency)
    weight = rational(problem.config.shortage_penalty)
    cap = rational(problem.config.grid_capacity_kw)
    factor = problem.conversion
    remaining = {v.vehicle_id: v.demand for v in problem.admitted}
    requests = {v.vehicle_id: v for v in problem.admitted}
    bill = Fraction()
    for t, row in enumerate(day.intervals):
        power = tuple(map(rational, row.action_kw))
        if sum(power) > cap:
            raise ArithmeticError("Requested power exceeds rational grid cap")
        for slot, meter in enumerate(row.info.slots):
            if not power[slot]:
                continue
            v = requests[meter.vehicle_id]
            if (v.slot != slot or t not in v.window
                    or power[slot] > v.maximum_kw
                    or not remaining[v.vehicle_id]):
                raise ArithmeticError("Inconsistent rational action")
            gain = min(remaining[v.vehicle_id], factor * power[slot])
            remaining[v.vehicle_id] -= gain
            bill += gain * rational(problem.prices[t]) / eta
            reconcile(meter.charge.battery_gain_kwh, gain)
    unmet = sum(remaining.values(), Fraction())
    delivery = problem.demand - unmet
    cost = bill + weight * unmet
    reconcile(day.metrics.electricity_cost, bill)
    reconcile(day.metrics.unmet_kwh, unmet)
    reconcile(day.metrics.battery_gain_kwh, delivery)
    reconcile(-day.metrics.cumulative_reward, cost)
    return cost, delivery
