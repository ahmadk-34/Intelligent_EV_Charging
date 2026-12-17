"""Deterministic numerical features for multi-charger value approximation.

Phase 5.1 representation only. This module maps a public
:class:`~ev_charging.environment.station.StationObservation` to a fixed
length vector of finite floats and decomposes the permanent joint action
catalogue into per-vehicle and shared-grid feasibility. It implements no
learning rule and imports no neural-network dependency.

Every quantity is derived from the current observation and the published
station settings. The encoder never reads scenario seeds, future
realized arrivals, offline schedules or session bookkeeping.
"""

from dataclasses import dataclass, field
from itertools import product
from math import cos, floor, fsum, isfinite, pi, sin, ulp

from ev_charging.environment.station import (
    JointAction,
    PublicStationInfo,
    StationObservation,
    VehicleObservation,
)


MAX_CHARGERS = 6
# Clipping sacrifices resolution for requests far beyond their deadline.
FEATURE_VERSION = "station/2"
URGENCY_CAP = 2.0
Layout = str

GLOBAL_FEATURES: tuple[str, ...] = (
    "time_fraction",
    "time_sin",
    "time_cos",
    "price_norm",
    "price_rank_remaining",
    "grid_capacity_ratio",
    "grid_full_power_slots",
    "terminal",
)
CHARGER_FEATURES: tuple[str, ...] = (
    "occupied",
    "satisfied",
    "state_of_charge",
    "demand_fraction",
    "demand_steps_norm",
    "steps_left_norm",
    "power_limit_norm",
    "urgency",
    "infeasible",
    "must_charge",
)
GLOBAL_WIDTH = len(GLOBAL_FEATURES)
CHARGER_WIDTH = len(CHARGER_FEATURES)


def _finite(value: float) -> bool:
    """Reject booleans, non-numeric inputs and non-finite readings."""
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class FeasibilityBreakdown:
    """Per-action feasibility split into its two independent causes.

    ``vehicle_ok`` holds where every component respects that point's own
    limit, which is zero on a vacant or satisfied point. ``grid_ok``
    holds where the requested total respects the shared cap. ``feasible``
    is their conjunction outside the terminal boundary and must equal the
    simulator's own mask.
    """

    vehicle_ok: tuple[bool, ...]
    grid_ok: tuple[bool, ...]
    feasible: tuple[bool, ...]

    def __post_init__(self) -> None:
        """Keep the three vectors aligned and the conjunction exact."""
        n = len(self.feasible)
        if len(self.vehicle_ok) != n or len(self.grid_ok) != n or n == 0:
            raise ValueError("Expected three equal nonempty mask vectors")
        if any(f and not (v and g) for f, v, g in zip(
            self.feasible, self.vehicle_ok, self.grid_ok, strict=True,
        )):
            raise ValueError("A feasible action violated a stated limit")

    @property
    def count(self) -> int:
        """Number of commands the simulator would currently accept."""
        return sum(self.feasible)

    @property
    def grid_binding(self) -> int:
        """Commands excluded only by the shared cap, not by any vehicle."""
        return sum(v and not g for v, g in zip(
            self.vehicle_ok, self.grid_ok, strict=True,
        ))


@dataclass(frozen=True, slots=True)
class StationFeatureEncoder:
    """Bind a published station configuration to one feature layout.

    ``layout`` selects ``"exact"``, giving one block per physical point,
    or ``"padded"``, giving :data:`MAX_CHARGERS` blocks with zero tails
    so every approved station size shares one input width.
    """

    public_info: PublicStationInfo
    layout: Layout = "exact"
    _levels: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the published settings this encoder normalizes by."""
        info = self.public_info
        if self.layout not in ("exact", "padded"):
            raise ValueError("layout must be 'exact' or 'padded'")
        if not isinstance(info, PublicStationInfo):
            raise ValueError("Expected published station settings")
        if not (isinstance(info.action_space, tuple) and info.action_space
                and isinstance(info.prices_per_kwh, tuple)
                and info.prices_per_kwh):
            raise ValueError("Expected a tariff and an action catalogue")
        if any(not _finite(c) or c < 0 for c in info.prices_per_kwh):
            raise ValueError("Expected finite nonnegative published prices")
        if max(info.prices_per_kwh) <= 0:
            raise ValueError("Expected at least one positive published price")
        for value in (info.step_hours, info.charging_efficiency,
                      info.charger_power_limit_kw, info.grid_capacity_kw):
            if not _finite(value) or value <= 0:
                raise ValueError("Expected positive published station limits")
        if info.charging_efficiency > 1:
            raise ValueError("Efficiency exceeds one")
        actions = info.action_space
        if not all(isinstance(a, tuple) and a and all(
            _finite(p) and 0 <= p <= info.charger_power_limit_kw for p in a
        ) for a in actions):
            raise ValueError("Invalid power catalogue")
        levels = tuple(sorted({a[0] for a in actions}))
        if (levels[0] != 0 or len(levels) ** self.chargers != len(actions)
                or tuple(product(levels, repeat=self.chargers)) != actions):
            raise ValueError("Expected the ordered station product catalogue")
        object.__setattr__(self, "_levels", levels)
        if self.chargers > MAX_CHARGERS and self.layout == "padded":
            raise ValueError("Padded layout supports at most six points")

    # ---------------------------------------------------------------- shape

    @property
    def chargers(self) -> int:
        """Number of physical points, taken from the action catalogue."""
        return len(self.public_info.action_space[0])

    @property
    def horizon(self) -> int:
        """Decision epochs per episode, taken from the published tariff."""
        return len(self.public_info.prices_per_kwh)

    @property
    def blocks(self) -> int:
        """Charger blocks emitted, including zero padding."""
        return MAX_CHARGERS if self.layout == "padded" else self.chargers

    @property
    def dimension(self) -> int:
        """Total feature count, fixed for the lifetime of the encoder."""
        return GLOBAL_WIDTH + CHARGER_WIDTH * self.blocks

    @property
    def names(self) -> tuple[str, ...]:
        """Stable feature names in emission order, for tests and reports."""
        return (*GLOBAL_FEATURES, *(
            f"slot{i}_{name}"
            for i in range(self.blocks) for name in CHARGER_FEATURES
        ))

    @property
    def step_energy_kwh(self) -> float:
        """Battery kWh one point gains in a full-power interval."""
        info = self.public_info
        return (info.charging_efficiency * info.charger_power_limit_kw
                * info.step_hours)

    # -------------------------------------------------------------- encoding

    def _global_block(self, obs: StationObservation) -> list[float]:
        """Clock, published tariff position and shared-capacity shape."""
        info = self.public_info
        horizon, n = self.horizon, self.chargers
        ceiling = max(info.prices_per_kwh)
        capacity = info.grid_capacity_kw / (n * info.charger_power_limit_kw)
        slots = floor(
            info.grid_capacity_kw / info.charger_power_limit_kw
        ) / n
        if obs.step >= horizon:
            # A terminal observation carries no decision. Emit the flag
            # alone so no downstream layer sees a live-looking clock.
            return [0.0] * (GLOBAL_WIDTH - 1) + [1.0]
        price = info.prices_per_kwh[obs.step]
        rest = info.prices_per_kwh[obs.step:]
        angle = 2 * pi * obs.step / horizon
        return [
            obs.step / horizon,
            (sin(angle) + 1) / 2,
            (cos(angle) + 1) / 2,
            price / ceiling,
            sum(c >= price for c in rest) / len(rest),
            capacity,
            slots,
            0.0,
        ]

    def _charger_block(self, vehicle: VehicleObservation | None) -> list[float]:
        """Zero for a vacant point; physical state for an occupied one."""
        if vehicle is None:
            return [0.0] * CHARGER_WIDTH
        info = self.public_info
        demand = vehicle.remaining_demand_kwh
        left = vehicle.remaining_steps
        # Test this point alone. Other vehicles still compete for the
        # shared cap when a joint command is chosen.
        ceiling = min(vehicle.power_limit_kw, info.charger_power_limit_kw,
                      info.grid_capacity_kw)
        limit = max(p for p in self._levels if p <= ceiling)
        gain = info.charging_efficiency * (limit * info.step_hours)
        blocked = demand > 0 and gain == 0
        needed = demand / gain if gain else 0.0
        urgency = URGENCY_CAP if blocked else min(needed / left, URGENCY_CAP)
        # Match Phase 4's strict energy comparisons, without rounding n.
        infeasible = not blocked and demand > left * gain
        must_charge = (not blocked and not infeasible
                       and demand > (left - 1) * gain)
        return [
            1.0,
            float(demand <= 0),
            vehicle.current_soc,
            demand / vehicle.capacity_kwh,
            min(needed / self.horizon, 1.0),
            left / self.horizon,
            limit / info.charger_power_limit_kw,
            urgency / URGENCY_CAP,
            float(infeasible),
            float(must_charge),
        ]

    def encode(self, observation: StationObservation) -> tuple[float, ...]:
        """Map one public observation to a fixed-length finite vector."""
        self._check(observation)
        values = self._global_block(observation)
        slots = observation.slots
        for i in range(self.blocks):
            values += self._charger_block(
                slots[i] if i < len(slots) else None
            )
        if len(values) != self.dimension or not all(map(_finite, values)):
            raise AssertionError("Encoder produced an invalid vector")
        return tuple(values)

    def _check(self, observation: StationObservation) -> None:
        """Reject observations from another station or an invalid source."""
        info = self.public_info
        if not isinstance(observation, StationObservation):
            raise ValueError("Expected a station observation")
        if (not isinstance(observation.slots, tuple)
                or len(observation.slots) != self.chargers):
            raise ValueError("Observation does not match this station")
        if type(observation.step) is not int or not 0 <= observation.step <= (
            self.horizon
        ):
            raise ValueError("Observation step outside the episode")
        if (not _finite(observation.grid_capacity_kw)
                or observation.grid_capacity_kw != info.grid_capacity_kw):
            raise ValueError("Grid capacity disagrees with station")
        left = self.horizon - observation.step
        price = observation.price_per_kwh
        if left == 0:
            if price is not None or any(
                v is not None for v in observation.slots
            ):
                raise ValueError("Terminal station must be empty and unpriced")
        elif (not _finite(price)
              or price != info.prices_per_kwh[observation.step]):
            raise ValueError("Observation disagrees with published price")
        for vehicle in observation.slots:
            if vehicle is not None:
                self._check_vehicle(vehicle, left)
        mask = observation.action_mask
        commands = observation.feasible_actions
        if (not isinstance(mask, tuple)
                or mask != feasibility(observation, info).feasible
                or feasible_actions(info, mask) != commands
                or any(not _finite(p) for a in commands for p in a)):
            raise ValueError("Mask or command list disagrees with station")

    def _check_vehicle(self, vehicle: VehicleObservation, left: int) -> None:
        """Keep every normalized ratio inside its documented range."""
        info = self.public_info
        if not isinstance(vehicle, VehicleObservation):
            raise ValueError("Expected a vehicle observation")
        if not (_finite(vehicle.capacity_kwh) and vehicle.capacity_kwh > 0):
            raise ValueError("Expected a positive battery capacity")
        if not (_finite(vehicle.remaining_demand_kwh)
                and 0 <= vehicle.remaining_demand_kwh <= vehicle.capacity_kwh):
            raise ValueError("Remaining demand outside the battery")
        if type(vehicle.remaining_steps) is not int or not (
            1 <= vehicle.remaining_steps <= left
        ):
            raise ValueError("Remaining steps outside the episode")
        if not (_finite(vehicle.power_limit_kw) and 0 <= vehicle.power_limit_kw
                <= info.charger_power_limit_kw):
            raise ValueError("Power limit outside the point rating")
        for value in (vehicle.current_soc, vehicle.target_soc):
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError("State of charge outside [0, 1]")
        # Reconstructing stored energy from the reported SoC can round.
        capacity = vehicle.capacity_kwh
        expected = max(0.0, vehicle.target_soc * capacity
                       - vehicle.current_soc * capacity)
        if abs(expected - vehicle.remaining_demand_kwh) > 8 * ulp(capacity):
            raise ValueError("Demand disagrees with capacity and SoC")


# ------------------------------------------------------------- feasibility


def vehicle_limits(
    observation: StationObservation, info: PublicStationInfo,
) -> tuple[float, ...]:
    """Reproduce the simulator's per-point kW ceiling from public fields.

    A vacant point and a point whose vehicle has no remaining demand both
    accept zero, which is what forbids charging a satisfied vehicle.
    """
    return tuple(
        0.0 if v is None or v.remaining_demand_kwh <= 0
        else min(v.power_limit_kw, info.charger_power_limit_kw)
        for v in observation.slots
    )


def feasibility(
    observation: StationObservation, info: PublicStationInfo,
) -> FeasibilityBreakdown:
    """Split the permanent catalogue into per-vehicle and grid causes."""
    limits = vehicle_limits(observation, info)
    terminal = observation.price_per_kwh is None
    vehicle_ok, grid_ok, feasible = [], [], []
    for action in info.action_space:
        if len(action) != len(limits):
            raise ValueError("Action width does not match the station")
        ok_v = all(power <= limit for power, limit in zip(
            action, limits, strict=True,
        ))
        ok_g = fsum(action) <= info.grid_capacity_kw
        vehicle_ok.append(ok_v)
        grid_ok.append(ok_g)
        feasible.append(ok_v and ok_g and not terminal)
    return FeasibilityBreakdown(
        tuple(vehicle_ok), tuple(grid_ok), tuple(feasible),
    )


def masked_scores(
    scores: tuple[float, ...] | list[float], mask: tuple[bool, ...],
) -> tuple[float, ...]:
    """Drive every infeasible command to minus infinity before selection.

    A future network emits one score per permanent action. Applying this
    function makes an infeasible command unselectable by any maximizing
    rule, independently of what the network predicts.
    """
    if len(scores) != len(mask) or not mask:
        raise ValueError("Expected one score per permanent action")
    if any(type(flag) is not bool for flag in mask):
        raise ValueError("Mask entries must be Boolean")
    if not any(mask):
        raise ValueError("No feasible action; the idle vector must be legal")
    if not all(map(_finite, scores)):
        raise ValueError("Expected finite scores")
    return tuple(
        value if allowed else float("-inf")
        for value, allowed in zip(scores, mask, strict=True)
    )


def best_feasible_index(
    scores: tuple[float, ...] | list[float], mask: tuple[bool, ...],
) -> int:
    """Return the highest-scoring feasible action, lowest index on ties."""
    masked = masked_scores(scores, mask)
    best = max(masked)
    return masked.index(best)


def feasible_actions(
    info: PublicStationInfo, mask: tuple[bool, ...],
) -> tuple[JointAction, ...]:
    """List the permitted commands in permanent catalogue order."""
    if (len(mask) != len(info.action_space)
            or any(type(flag) is not bool for flag in mask)):
        raise ValueError("Mask does not match the action catalogue")
    return tuple(
        action for action, allowed in zip(
            info.action_space, mask, strict=True,
        ) if allowed
    )
