"""Successive shortest augmentations and an independent exact flow audit."""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm


@dataclass(frozen=True, slots=True)
class Edge:
    """Original directed arc with nonnegative capacity and unit cost."""

    start: int
    end: int
    capacity: Fraction
    cost: Fraction


@dataclass(frozen=True, slots=True)
class Network:
    """Source 0, sink size - 1, and a required amount of flow."""

    size: int
    edges: tuple[Edge, ...]
    required: Fraction

    def __post_init__(self) -> None:
        values = [self.required]
        if self.size < 2:
            raise ValueError("Missing terminals")
        for edge in self.edges:
            if not (0 <= edge.start < self.size and 0 <= edge.end < self.size):
                raise ValueError("Unknown endpoint")
            values.extend((edge.capacity, edge.cost))
        if any(not isinstance(v, (int, Fraction)) or v < 0 for v in values):
            raise ValueError("Expected nonnegative exact input")


@dataclass(frozen=True, slots=True)
class Flow:
    """Original edge flows, paired residual capacities and solver counters."""

    amounts: tuple[Fraction, ...]
    residual: tuple[Fraction, ...]
    objective: Fraction
    augmentations: int
    reversals: int


def certify(graph: Network, result: Flow) -> tuple[Fraction, ...]:
    """Rebuild residual arcs and return feasible potentials or raise."""
    # A float would silently round exact balances during accumulation.
    values = (*result.amounts, *result.residual, result.objective)
    if any(type(value) not in (int, Fraction) for value in values):
        raise ValueError("Flow certificate requires exact amounts and costs")
    balance = [Fraction()] * graph.size
    total = Fraction()
    arcs = []
    expected = []
    for e, x in zip(graph.edges, result.amounts, strict=True):
        if not 0 <= x <= e.capacity:
            raise ValueError("Capacity violation")
        balance[e.start] -= x
        balance[e.end] += x
        total += x * e.cost
        expected.extend((e.capacity - x, x))
        if x < e.capacity:
            arcs.append((e.start, e.end, e.cost))
        if x > 0:
            arcs.append((e.end, e.start, -e.cost))
    target = [-graph.required] + [0] * (graph.size - 2) + [graph.required]
    if balance != target:
        raise ValueError("Incorrect amount or conservation")
    if tuple(expected) != result.residual or total != result.objective:
        raise ValueError("Residual or objective mismatch")

    # Zero initialization models a super-source reaching every component.
    potential = [Fraction()] * graph.size
    for _ in range(graph.size):
        changed = False
        for u, v, cost in arcs:
            if potential[v] > potential[u] + cost:
                potential[v] = potential[u] + cost
                changed = True
        if not changed:
            return tuple(potential)
    raise ValueError("Negative residual cycle")


def solve(graph: Network) -> Flow:
    """Send required flow using deterministic Bellman-Ford shortest paths."""
    # Lossless common denominator for path comparisons only.
    scale = lcm(*(Fraction(e.cost).denominator for e in graph.edges))
    arcs = []
    residual = []
    for edge in graph.edges:
        cost = int(edge.cost * scale)
        arcs.extend(((edge.start, edge.end, cost),
                     (edge.end, edge.start, -cost)))
        residual.extend((edge.capacity, Fraction()))

    remaining = graph.required
    objective = Fraction()
    augmentations = reversals = 0
    while remaining:
        distance: list[int | None] = [None] * graph.size
        distance[0] = 0
        parent = [-1] * graph.size
        for _ in range(graph.size - 1):
            changed = False
            for j, (u, v, cost) in enumerate(arcs):
                if not residual[j] or distance[u] is None:
                    continue
                candidate = distance[u] + cost
                if distance[v] is None or candidate < distance[v]:
                    parent[v] = j
                    distance[v] = candidate
                    changed = True
            if not changed:
                break

        path = []
        node = graph.size - 1
        while node:
            j = parent[node]
            if j < 0 or len(path) >= graph.size:
                raise ArithmeticError("Insufficient flow or cyclic path")
            path.append(j)
            node = arcs[j][0]
        amount = min(remaining, *(residual[j] for j in path))
        for j in path:
            residual[j] -= amount
            residual[j ^ 1] += amount
            reversals += j % 2
            objective += amount * Fraction(arcs[j][2], scale)
        remaining -= amount
        augmentations += 1

    result = Flow(tuple(residual[1::2]), tuple(residual), objective,
                  augmentations, reversals)
    certify(graph, result)
    return result
