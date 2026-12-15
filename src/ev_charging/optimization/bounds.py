"""Separate attainable incumbents from fractional and discrete optima."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from ev_charging.recording import Recording

from .relaxation import Relaxation
from .schedule import evaluate


@dataclass(frozen=True, slots=True)
class Incumbents:
    """Names and rational objective values from the executable comparison."""

    lower: Fraction
    upper: Fraction
    cost: Fraction
    delivery: Fraction
    economic_source: str
    energy_source: str

    def regret(self, policy_cost: Fraction) -> tuple[Fraction, Fraction]:
        """Bracket economic loss versus hindsight, in undiscounted CU."""
        low = max(Fraction(), policy_cost - self.cost)
        return low, policy_cost - self.lower


def compare(
    economic: Relaxation, energy: Relaxation, runs: Mapping[str, Recording],
) -> Incumbents:
    """Select each best actual trace independently. Preserve exact ties."""
    if (economic.energy_only or not energy.energy_only or not runs
            or economic.problem != energy.problem):
        raise ValueError("Expected matched relaxations and executable runs")
    lower, upper = economic.flow.objective, energy.delivery
    scores = {name: evaluate(economic.problem, day)
              for name, day in runs.items()}
    if any(c < lower or e > upper for c, e in scores.values()):
        raise ArithmeticError("Executable trace contradicts a bound")
    # Prefer the cheaper trace among equal deliveries, then input order.
    first = min(scores, key=lambda k: scores[k][0])
    second = min(scores, key=lambda k: (-scores[k][1], scores[k][0]))
    return Incumbents(lower, upper, scores[first][0], scores[second][1],
                      first, second)
