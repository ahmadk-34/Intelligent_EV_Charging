"""Bounded discrete dynamic programming, independent of the flow solver."""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from functools import cache
from time import perf_counter

from .problem import Problem, rational
from .schedule import evaluate, replay


class Status(StrEnum):
    """Only a completed search with verified replays establishes optimality."""

    OPTIMAL = "proven optimal"
    UNSUPPORTED = "unsupported size"
    LIMIT = "resource limit reached"
    FAILURE = "failure"


@dataclass(frozen=True, slots=True)
class Path:
    """Exact undiscounted cost, battery gain and permanent command IDs."""

    cost: Fraction
    delivery: Fraction
    ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Result:
    """A limited or failed search deliberately publishes no solution."""

    status: Status
    states: int
    transitions: int
    search_seconds: float
    economic: Path | None = None
    energy: Path | None = None
    reason: str = ""


class _BudgetExceeded(Exception):
    """Abort traversal without promoting a partial path to an optimum."""


def search(
    problem: Problem, *, max_states: int = 20_000,
    max_transitions: int = 200_000,
) -> Result:
    """Solve both objectives per suffix and replay both selected schedules."""
    cfg = problem.config
    horizon = len(problem.prices)
    if (horizon > 96 or cfg.num_chargers > 3
            or len(cfg.power_levels_kw) ** cfg.num_chargers > 27):
        return Result(Status.UNSUPPORTED, 0, 0, 0)
    start = perf_counter()
    states = transitions = 0
    factor = problem.conversion
    eta = rational(cfg.charging_efficiency)
    penalty = rational(cfg.shortage_penalty)
    grid = rational(cfg.grid_capacity_kw)
    sessions = problem.admitted
    empty = Path(Fraction(), Fraction(), ())
    actions = [(i, tuple(map(rational, a)))
               for i, a in enumerate(problem.station().action_space)]
    active = [tuple(i for i, v in enumerate(sessions) if t in v.window)
              for t in range(horizon)]
    options = []
    for group in active:
        limits = [Fraction()] * cfg.num_chargers
        for i in group:
            limits[sessions[i].slot] = sessions[i].maximum_kw
        options.append([
            (j, tuple(a[sessions[i].slot] for i in group))
            for j, a in actions if sum(a) <= grid
            and all(x <= y for x, y in zip(a, limits))
        ])

    @cache
    def visit(t: int, residual: tuple[Fraction, ...]) -> tuple[Path, Path]:
        """Return best suffixes with residuals in current occupant order."""
        nonlocal states, transitions
        if t == horizon:
            return empty, empty
        if states >= max_states:
            raise _BudgetExceeded
        states += 1
        best_cost = best_energy = None
        price = rational(problem.prices[t]) / eta
        for index, powers in options[t]:
            if any(p and not r for p, r in zip(powers, residual)):
                continue
            if transitions >= max_transitions:
                raise _BudgetExceeded
            transitions += 1
            left = {}
            delivered = shortage = Fraction()
            for i, power, r in zip(active[t], powers, residual, strict=True):
                gain = min(r, power * factor)
                delivered += gain
                if sessions[i].departure == t + 1:
                    shortage += r - gain
                else:
                    left[i] = r - gain
            following = () if t + 1 == horizon else tuple(
                left.get(i, sessions[i].demand) for i in active[t + 1]
            )
            first, second = visit(t + 1, following)
            step_cost = delivered * price + shortage * penalty
            economic = Path(step_cost + first.cost, delivered + first.delivery,
                            (index,) + first.ids)
            energy = Path(step_cost + second.cost, delivered + second.delivery,
                          (index,) + second.ids)
            if best_cost is None or economic.cost < best_cost.cost:
                best_cost = economic
            if best_energy is None or (-energy.delivery, energy.cost) < (
                -best_energy.delivery, best_energy.cost
            ):
                best_energy = energy
        if best_cost is None or best_energy is None:
            raise ArithmeticError("No legal discrete continuation")
        return best_cost, best_energy

    try:
        first, second = visit(0, tuple(sessions[i].demand for i in active[0]))
        elapsed = perf_counter() - start
        for path in (first, second):
            day = replay(problem, path.ids)
            if evaluate(problem, day) != (path.cost, path.delivery):
                raise ArithmeticError("Exact schedule failed reconciliation")
        return Result(Status.OPTIMAL, states, transitions, elapsed,
                      first, second)
    except _BudgetExceeded:
        elapsed = perf_counter() - start
        return Result(Status.LIMIT, states, transitions, elapsed)
    except (ArithmeticError, ValueError, RuntimeError) as error:
        return Result(Status.FAILURE, states, transitions,
                      perf_counter() - start, reason=str(error))
    finally:
        visit.cache_clear()
