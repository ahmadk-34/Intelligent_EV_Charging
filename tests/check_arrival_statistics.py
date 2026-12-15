"""Run a descriptive check of generated daily counts outside unittest."""

from math import exp, fsum, sqrt
from statistics import mean, variance

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel


def main() -> None:
    """Compare 10,000 seeded one-point days with the proposed Poisson law."""
    model = ArrivalModel()
    expected = fsum(model.expected_counts(SimulationConfig()))
    days = 10_000
    counts = [
        len(model.generate(SimulationConfig(random_seed=seed)))
        for seed in range(days)
    ]
    print(f"Days {days}, seeds 0 through {days - 1}, offers {sum(counts)}")
    print(f"Mean {mean(counts):.6f}, expected {expected:.6f}")
    print(f"Sample variance {variance(counts):.6f}, expected {expected:.6f}")
    print(f"Zero fraction {counts.count(0) / days:.6f}, expected "
          f"{exp(-expected):.6f}")
    print(f"Theoretical standard error of mean {sqrt(expected / days):.6f}")


if __name__ == "__main__":
    main()
