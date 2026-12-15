"""Seeded simulator verification and paired admission checks."""

from dataclasses import replace
from itertools import product
from math import fsum, isclose
from random import Random
from time import perf_counter

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    COMPLETION_TOLERANCE_KWH,
    ChargingStationEnv,
    JointAction,
    StationObservation,
    StationStepInfo,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle


SIZES = (1, 2, 3, 6)
MULTIPLIERS = (0.5, 1.0, 3.0)
SEEDS = range(20)
TOL = 1e-12


def close(actual: float, expected: float) -> None:
    """Allow roundoff near zero and proportional error on cumulative sums."""
    assert isclose(actual, expected, rel_tol=TOL, abs_tol=TOL), (
        actual, expected
    )


def scenario(
    size: int, multiplier: float, seed: int,
) -> tuple[ChargingStationEnv, tuple[Vehicle, ...]]:
    """Build one seeded episode and retain the independent input offers."""
    config = replace(SimulationConfig.for_station(size), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=multiplier).generate(config)
    env = ChargingStationEnv(config, offers, generate_prices(config))
    return env, offers


def check_interval(
    cfg: SimulationConfig, before: StationObservation,
    action: JointAction, after: StationObservation, reward: float,
    info: StationStepInfo,
) -> None:
    """Check the selected command, physical bounds, meters and reward."""
    assert info.step == before.step == after.step - 1
    assert info.price_per_kwh == before.price_per_kwh
    assert len(action) == cfg.num_chargers
    assert fsum(action) <= cfg.grid_capacity_kw
    assert 0 <= info.average_kw <= info.instantaneous_kw + TOL
    assert info.instantaneous_kw <= fsum(action)
    close(info.average_kw * cfg.step_hours, info.grid_energy_kwh)
    close(info.instantaneous_kw, fsum(
        s.requested_power_kw for s in info.slots
        if s.charge.grid_energy_kwh > 0
    ))
    close(info.grid_energy_kwh, info.battery_gain_kwh + info.loss_kwh)
    close(info.grid_energy_kwh, fsum(s.charge.grid_energy_kwh
                                    for s in info.slots))
    close(info.battery_gain_kwh, fsum(s.charge.battery_gain_kwh
                                     for s in info.slots))
    close(info.electricity_cost, info.price_per_kwh * info.grid_energy_kwh)
    close(info.departure_shortage_kwh, fsum(
        s.remaining_demand_kwh for s in info.slots if s.departed
    ))
    close(info.shortage_penalty,
          cfg.shortage_penalty * info.departure_shortage_kwh)
    close(reward, -info.electricity_cost - info.shortage_penalty)

    for old, power, meter, new in zip(
        before.slots, action, info.slots, after.slots, strict=True
    ):
        assert power in cfg.power_levels_kw
        assert power == meter.requested_power_kw
        charge = meter.charge
        assert 0 <= charge.grid_energy_kwh <= power * cfg.step_hours + TOL
        assert 0 <= charge.battery_gain_kwh <= charge.grid_energy_kwh + TOL
        close(charge.grid_energy_kwh,
              charge.battery_gain_kwh + charge.loss_kwh)
        close(charge.battery_gain_kwh,
              cfg.charging_efficiency * charge.grid_energy_kwh)
        if old is None:
            assert meter.vehicle_id is None and power == 0
            assert not meter.departed
            continue
        assert meter.vehicle_id is not None
        assert 0 <= power <= old.power_limit_kw <= cfg.charger_power_limit_kw
        assert old.remaining_demand_kwh > 0 or power == 0
        assert old.remaining_demand_kwh >= 0
        assert meter.remaining_demand_kwh >= 0
        assert meter.departed == (old.remaining_steps == 1)
        capacity = old.capacity_kwh
        stored = old.current_soc * capacity
        target = old.target_soc * capacity
        final = stored + charge.battery_gain_kwh
        assert 0 <= stored <= final <= capacity + TOL
        assert final <= max(stored, target) + TOL
        close(meter.remaining_demand_kwh, max(0.0, target - final))
        if not meter.departed:
            assert new is not None
            close(new.current_soc * capacity, final)
            close(new.remaining_demand_kwh, meter.remaining_demand_kwh)
            assert new.remaining_steps == old.remaining_steps - 1


def check_boundary(
    env: ChargingStationEnv, offers: tuple[Vehicle, ...],
) -> None:
    """Balance all offers seen so far, including unfinished occupants."""
    m = env.metrics
    active = [v for v in env.observation.slots if v is not None]
    seen = [v for v in offers if v.arrival_step <= env.current_step]
    assert len(seen) == m.admitted + m.rejected
    assert m.admitted == m.departed + len(active)
    assert len(env.session_results) == m.rejected + m.departed
    pending = fsum(v.remaining_demand_kwh for v in active)
    total = fsum(v.requested_energy_kwh for v in seen)
    close(m.grid_energy_kwh, m.battery_gain_kwh + m.loss_kwh)
    close(m.admitted_requested_kwh, m.battery_gain_kwh + m.unmet_kwh + pending)
    close(total, m.admitted_requested_kwh + m.rejected_requested_kwh)
    close(total, m.battery_gain_kwh + m.unmet_kwh + pending
          + m.rejected_requested_kwh)
    close(m.cumulative_reward,
          -m.electricity_cost - env.config.shortage_penalty * m.unmet_kwh)


def check_final(
    env: ChargingStationEnv, offers: tuple[Vehicle, ...],
    departures: dict[str, tuple[int, int, float]],
    delivered: dict[str, float], rewards: list[float],
) -> None:
    """Match every offer, observed departure and finalized service record."""
    m = env.metrics
    assert env.terminated and not any(env.observation.slots)
    assert not any(env.action_mask) and env.feasible_actions == ()
    assert env.observation.price_per_kwh is None
    assert m.departed == m.admitted == len(departures)
    assert len(offers) == len(env.session_results)
    results = {r.vehicle_id: r for r in env.session_results}
    assert len(results) == len(offers)
    incomplete = 0
    for v in offers:
        key = v.vehicle_id
        r = results[key]
        assert (r.arrival_step, r.departure_step) == (
            v.arrival_step, v.departure_step
        )
        close(r.requested_kwh, v.requested_energy_kwh)
        close(r.delivered_kwh, delivered.get(key, 0.0))
        close(r.requested_kwh, r.delivered_kwh + r.unmet_kwh)
        if r.slot is None:
            assert key not in departures and key not in delivered
            close(r.unmet_kwh, r.requested_kwh)
        else:
            slot, boundary, shortage = departures[key]
            assert (slot, boundary) == (r.slot, v.departure_step)
            close(shortage, r.unmet_kwh)
            incomplete += r.unmet_kwh > COMPLETION_TOLERANCE_KWH
    assert m.departed == m.completed + incomplete
    close(m.rejected_requested_kwh, fsum(
        r.requested_kwh for r in results.values() if r.slot is None
    ))
    close(m.unmet_kwh, fsum(d[2] for d in departures.values()))
    close(m.battery_gain_kwh, fsum(delivered.values()))
    close(m.cumulative_reward, fsum(rewards))
    try:
        env.step_index(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Terminal idle command accepted")


def verify_day(
    env: ChargingStationEnv, offers: tuple[Vehicle, ...], rng: Random,
    previous: list[int] | None = None,
) -> list[int]:
    """Exercise all boundaries and return the permanent IDs actually used."""
    state = env.reset()
    check_boundary(env, offers)
    indices = []
    rewards = []
    departures = {}
    delivered = {}
    horizon = env.config.intervals_per_episode
    for t in range(horizon):
        try:
            legal = [i for i, flag in enumerate(state.action_mask) if flag]
            vectors = tuple(env.action_space[i] for i in legal)
            assert vectors == state.feasible_actions
            if previous is not None and len(legal) > 1:
                legal = [i for i in legal if i != previous[t]]
            index = rng.choice(legal)
            indices.append(index)
            before = state
            state, reward, done, info = env.step_index(index)
            assert done == env.terminated == (t == horizon - 1)
            check_interval(env.config, before, env.action_space[index],
                           state, reward, info)
            for slot, reading in enumerate(info.slots):
                key = reading.vehicle_id
                if key is not None:
                    assert key not in departures
                    delivered[key] = (delivered.get(key, 0.0)
                                      + reading.charge.battery_gain_kwh)
                    if reading.departed:
                        departures[key] = (
                            slot, t + 1, reading.remaining_demand_kwh
                        )
            rewards.append(reward)
            check_boundary(env, offers)
        except Exception as error:
            error.add_note(f"interval={t}")
            raise
    check_final(env, offers, departures, delivered, rewards)
    return indices


def main() -> None:
    """Run the full matrix, then compare admissions under alternate actions."""
    if not __debug__:
        raise RuntimeError("Run without -O so all invariant checks execute")
    primary_time = paired_time = 0.0
    episodes = intervals = distinct = rejected = admitted = 0
    for size, multiplier, seed in product(SIZES, MULTIPLIERS, SEEDS):
        label = f"N={size} multiplier={multiplier} seed={seed}"
        env = None
        run = "primary"
        try:
            start = perf_counter()
            env, offers = scenario(size, multiplier, seed)
            ids = verify_day(env, offers, Random("verify " + label))
            primary_time += perf_counter() - start
            episodes += 1
            intervals += len(ids)
            rejected += env.metrics.rejected
            admitted += env.metrics.admitted
            first = {r.vehicle_id: (r.slot, r.departure_step)
                     for r in env.session_results}
            run = "paired"
            start = perf_counter()
            other = verify_day(env, offers, Random("paired " + label), ids)
            second = {r.vehicle_id: (r.slot, r.departure_step)
                      for r in env.session_results}
            assert first == second, (first, second)
            assert ids != other or not offers
            distinct += ids != other
            paired_time += perf_counter() - start
        except Exception as error:
            boundary = env.current_step if env is not None else "setup"
            error.add_note(f"{label} run={run} boundary={boundary}")
            raise
    print(f"Primary: {episodes} episodes, {intervals} steps, "
          f"{primary_time:.3f} s, admitted={admitted}, rejected={rejected}")
    print(f"Paired: {episodes} episodes, {intervals} steps, "
          f"{paired_time:.3f} s, distinct={distinct}, "
          f"idle-only={episodes - distinct}, admission mismatches=0")


if __name__ == "__main__":
    main()
