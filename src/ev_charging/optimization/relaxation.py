"""Two exact continuous-energy bounds for one realized charging day."""

from dataclasses import dataclass
from fractions import Fraction

from .flow import Edge, Flow, Network, solve
from .problem import Problem, rational


@dataclass(frozen=True, slots=True)
class Relaxation:
    """Certified fractional battery kWh by admitted index and step."""

    problem: Problem
    energy_only: bool
    flow: Flow
    allocations: tuple[tuple[Fraction, ...], ...]
    shortages: tuple[Fraction, ...]

    @property
    def delivery(self) -> Fraction:
        """Sum admitted battery kWh delivered by this flow."""
        return self.problem.demand - sum(self.shortages)

    @property
    def fulfillment(self) -> Fraction | None:
        """Return the admitted share, undefined without positive demand."""
        demand = self.problem.demand
        return self.delivery / demand if demand else None


@dataclass(frozen=True, slots=True)
class ChargingNetwork:
    """Bind a graph to its decoding order and objective."""

    problem: Problem
    energy_only: bool
    graph: Network


def network(problem: Problem, *, energy_only: bool) -> ChargingNetwork:
    """Order arcs by source, shortage, eligible steps, then shared capacity."""
    cfg = problem.config
    factor = problem.conversion
    eta = rational(cfg.charging_efficiency)
    penalty = Fraction(1) if energy_only else rational(cfg.shortage_penalty)
    costs = [Fraction() if energy_only else rational(p) / eta
             for p in problem.prices]
    admitted = problem.admitted
    first = len(admitted) + 1
    sink = first + len(costs)
    zero = Fraction()
    edges = []
    for i, vehicle in enumerate(admitted, 1):
        edges.append(Edge(0, i, vehicle.demand, zero))
        edges.append(Edge(i, sink, vehicle.demand, penalty))
        cap = vehicle.maximum_kw * factor
        for t in vehicle.window:
            edges.append(Edge(i, first + t, cap, costs[t]))
    capacity = rational(cfg.grid_capacity_kw) * factor
    for t in range(len(costs)):
        edges.append(Edge(first + t, sink, capacity, zero))
    graph = Network(sink + 1, tuple(edges), problem.demand)
    return ChargingNetwork(problem, energy_only, graph)


def relax(model: ChargingNetwork) -> Relaxation:
    """Solve and decode by arc endpoints. Check battery and CU accounting."""
    problem, energy_only, graph = model.problem, model.energy_only, model.graph
    flow = solve(graph)
    n = len(problem.admitted)
    matrix = [[Fraction()] * len(problem.prices) for _ in range(n)]
    shortages = [Fraction()] * n
    for e, amount in zip(graph.edges, flow.amounts, strict=True):
        if 1 <= e.start <= n:
            if e.end == graph.size - 1:
                shortages[e.start - 1] = amount
            else:
                matrix[e.start - 1][e.end - n - 1] = amount
    bill = Fraction()
    eta = rational(problem.config.charging_efficiency)
    for v, row, unmet in zip(problem.admitted, matrix, shortages, strict=True):
        if sum(row) + unmet != v.demand:
            raise ArithmeticError("Session imbalance")
        bill += sum(x * rational(problem.prices[t]) / eta
                    for t, x in enumerate(row) if x)
    deficit = sum(shortages, Fraction())
    cost = bill + rational(problem.config.shortage_penalty) * deficit
    if flow.objective != (deficit if energy_only else cost):
        raise ArithmeticError("Incorrect decoded objective")
    if problem.demand - deficit > problem.individual_limit:
        raise ArithmeticError("Individual limit exceeded")
    return Relaxation(problem, energy_only, flow,
                      tuple(map(tuple, matrix)), tuple(shortages))
