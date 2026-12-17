"""Ordered one-point scenarios and disjoint experimental seed manifests."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.profiles import Period
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo,
)
from ev_charging.environment.tariffs import DEFAULT_TARIFF, generate_prices


Role = Literal["development", "training", "validation", "test"]
DEVELOPMENT = range(10_000)  # Includes the Phase 2 arrival-count checks.


def _check_seeds(seeds: tuple[int, ...]) -> None:
    """Reject negative aliases, Booleans and mutable seed sequences."""
    if not isinstance(seeds, tuple) or any(
        type(seed) is not int or seed < 0 for seed in seeds
    ):
        raise ValueError("Use a tuple of nonnegative integer seeds")


@dataclass(frozen=True, slots=True, kw_only=True)
class SeedPartitions:
    """Disjoint scenario pools. All experimental assignments start empty."""

    training: tuple[int, ...] = ()
    validation: tuple[int, ...] = ()
    test: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Enforce unique assignments across all declared roles."""
        seen = set()
        for pool in (self.training, self.validation, self.test):
            _check_seeds(pool)
            for seed in pool:
                if seed in DEVELOPMENT or seed in seen:
                    raise ValueError("Reserved or repeated scenario seed")
                seen.add(seed)

    def check(self, seeds: tuple[int, ...], role: Role) -> None:
        """Allow revisits within an ordered sequence from one pool."""
        _check_seeds(seeds)
        if role not in ("development", "training", "validation", "test"):
            raise ValueError("Unknown scenario role")
        allowed = DEVELOPMENT if role == "development" else set(
            getattr(self, role)
        )
        if not seeds or any(seed not in allowed for seed in seeds):
            raise ValueError("Missing or out-of-partition scenario seeds")


@dataclass(frozen=True, slots=True)
class Scenarios:
    """Regenerate identical exogenous days for any online policy."""

    seeds: tuple[int, ...]
    role: Role = "development"
    partitions: SeedPartitions = SeedPartitions()
    config: SimulationConfig = SimulationConfig()
    arrivals: ArrivalModel = ArrivalModel()
    tariff: tuple[Period, ...] = DEFAULT_TARIFF

    def __post_init__(self) -> None:
        """Validate the seed list and the one-point generator inputs."""
        if not isinstance(self.partitions, SeedPartitions):
            raise ValueError("Expected a seed manifest")
        self.partitions.check(self.seeds, self.role)
        if not (
            isinstance(self.config, SimulationConfig)
            and self.config.num_chargers == 1
            and isinstance(self.arrivals, ArrivalModel)
            and isinstance(self.tariff, tuple)
        ):
            raise ValueError("Expected one-point settings and a tariff tuple")
        generate_prices(self.config, self.tariff)
        self.arrivals.expected_counts(self.config)

    @property
    def public_info(self) -> PublicStationInfo:
        """Obtain the station contract without generating any arrivals."""
        prices = generate_prices(self.config, self.tariff)
        return ChargingStationEnv(self.config, (), prices).public_info

    def __iter__(self) -> Iterator[ChargingStationEnv]:
        """Construct a fresh station per seed, including empty days."""
        prices = generate_prices(self.config, self.tariff)
        for seed in self.seeds:
            config = replace(self.config, random_seed=seed)
            yield ChargingStationEnv(config, self.arrivals.generate(config),
                                     prices)
