"""Portable, versioned JSON policies with explicit training visit counts."""

import json
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Literal

from ev_charging.agents.action_values import SparseQTable, _finite
from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.environment.station import PublicStationInfo


Algorithm = Literal["q_learning", "sarsa"]
Pair = tuple[TabularState, int]
FORMAT = "ev_charging.tabular.v1"


@dataclass(frozen=True, slots=True)
class TabularModel:
    """Learned estimates and executed pair frequencies, without RNG state."""

    algorithm: Algorithm
    discount_factor: float
    table: SparseQTable
    visits: Counter[Pair] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        """Validate policy metadata independently of any training driver."""
        if self.algorithm not in ("q_learning", "sarsa"):
            raise ValueError("Unsupported learning algorithm")
        if not 0 <= _finite(self.discount_factor) <= 1:
            raise ValueError("Invalid model discount")
        if not isinstance(self.table, SparseQTable):
            raise ValueError("Expected a sparse table")


def save_model(model: TabularModel, path: Path) -> None:
    """Create a new JSON policy including explicit default-valued entries."""
    table = model.table
    entries = [
        [asdict(state), action, value, model.visits[state, action]]
        for state, action, value in table.entries()
    ]
    payload = {
        "format": FORMAT, "algorithm": model.algorithm,
        "discount_factor": model.discount_factor,
        "encoder": asdict(table.encoder), "initial_value": table.initial_value,
        "entries": entries,
    }
    data = json.dumps(payload, allow_nan=False, sort_keys=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(data + "\n")


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON objects instead of accepting the last value."""
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate model field")
    return dict(items)


def _encoder(data: dict) -> TabularEncoder:
    """Reconstruct immutable arrays and reapply the encoder's validation."""
    if type(data) is not dict or set(data) != {
        f.name for f in fields(TabularEncoder)
    }:
        raise ValueError("Incomplete encoder configuration")
    public = data["public_info"]
    if type(public) is not dict or set(public) != {
        f.name for f in fields(PublicStationInfo)
    }:
        raise ValueError("Incomplete public station configuration")
    for name in ("action_space", "prices_per_kwh"):
        if type(public[name]) is not list:
            raise ValueError("Expected a public array")
    public["action_space"] = tuple(tuple(a) for a in public["action_space"])
    public["prices_per_kwh"] = tuple(public["prices_per_kwh"])
    data["public_info"] = PublicStationInfo(**public)
    for name in ("remaining_edges", "price_edges", "energy_edges_kwh"):
        if type(data[name]) is not list:
            raise ValueError("Expected an edge array")
        data[name] = tuple(data[name])
    return TabularEncoder(**data)


def _index(value: int, size: int) -> bool:
    """Test a zero-based integer index without accepting bool aliases."""
    return type(value) is int and 0 <= value < size


def _check_state(
    state: TabularState, encoder: TabularEncoder, clocks: set[tuple[int, int]],
) -> None:
    """Check time-price consistency, field domains and occupancy sentinels."""
    info = encoder.public_info
    if not (
        type(state.time_bin) is int and type(state.price_bin) is int
        and (state.time_bin, state.price_bin) in clocks
        and _index(state.max_id, len(info.action_space))
        and info.action_space[state.max_id][0] <= info.grid_capacity_kw
    ):
        raise ValueError("Invalid clock, price or capability")
    deadline = state.remaining_bin
    energy = state.energy_bin
    if state.urgency == "empty":
        valid = deadline is None and energy is None and state.max_id == 0
    elif not _index(deadline, len(encoder.remaining_edges) + 1):
        valid = False
    elif state.urgency == "satisfied":
        valid = energy is None and state.max_id == 0
    else:
        labels = ("blocked",) if state.max_id == 0 else (
            "infeasible", "must_charge", "can_wait",
        )
        valid = state.urgency in labels and _index(
            energy, len(encoder.energy_edges_kwh) + 1,
        )
    if not valid:
        raise ValueError("Inconsistent encoded state")


def _decode(payload: dict) -> TabularModel:
    """Validate a full v1 policy before exposing any reconstructed table."""
    if type(payload) is not dict or set(payload) != {
        "format", "algorithm", "discount_factor", "initial_value",
        "encoder", "entries",
    } or payload["format"] != FORMAT or type(payload["entries"]) is not list:
        raise ValueError("Invalid policy schema or version")
    encoder = _encoder(payload["encoder"])
    table = SparseQTable(encoder, initial_value=payload["initial_value"])
    model = TabularModel(payload["algorithm"], payload["discount_factor"],
                         table)
    clocks = {
        (t // encoder.time_bin_steps, bisect_left(encoder.price_edges, price))
        for t, price in enumerate(encoder.public_info.prices_per_kwh)
    }
    seen = set()
    for row in payload["entries"]:
        if type(row) is not list or len(row) != 4:
            raise ValueError("Invalid model entry")
        fields, action, value, count = row
        state = TabularState(**fields)
        _check_state(state, encoder, clocks)
        if not _index(action, len(encoder.public_info.action_space)):
            raise ValueError("Invalid permanent ID")
        if type(count) is not int or count < 0 or (
            count and action > state.max_id
        ):
            raise ValueError("Invalid visit count for action")
        pair = state, action
        if pair in seen:
            raise ValueError("Duplicate pair")
        seen.add(pair)
        table.set(state, action, value)
        if count:
            model.visits[pair] = count
    return model


def load_model(
    path: Path, *, encoder: TabularEncoder | None = None,
    discount_factor: float | None = None,
) -> TabularModel:
    """Load data, optionally requiring an exact partition and objective."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"),
                             object_pairs_hook=_unique)
        model = _decode(payload)
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Malformed tabular policy") from exc
    if encoder is not None and encoder != model.table.encoder:
        raise ValueError("Incompatible station or partition")
    if discount_factor is not None and (
        _finite(discount_factor) != model.discount_factor
    ):
        raise ValueError("Incompatible discount")
    return model
