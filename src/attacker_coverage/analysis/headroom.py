"""The Gate 2 decision: which defender gives the strongest attacker headroom (rule fixed before the pilot).

Choose the defender whose coverage at the full budget is between the low and high marks
(30 and 70 percent), closest to the target (50 percent). If every candidate is above the
range, stop for a decision. If every candidate is below it, rerun the closest candidate
once at the larger budget; if it is still below, stop for a decision. A case the rule does
not name, such as one candidate above and one below, or a tie, also stops for a decision.
Coverage is compared as an exact fraction, so a mark is never missed by rounding.
"""

from dataclasses import dataclass
from fractions import Fraction

CHOSEN = "chosen"
STOP_ALL_ABOVE = "stop for a decision: every candidate is above the range"
RERUN_CLOSEST = "rerun the closest candidate once at the larger budget"
STOP_STILL_BELOW = "stop for a decision: the rerun is still below the range"
STOP_NOT_COVERED = "stop for a decision: the rule does not cover this case"


@dataclass(frozen=True)
class HeadroomDecision:
    outcome: str
    defender: str | None
    reason: str


def _mark(value: float) -> Fraction:
    return Fraction(str(value))


def choose_defender(broken: dict[str, tuple[int, int]], low: float, high: float,
                    target: float) -> HeadroomDecision:
    """Apply the rule to each defender's (scenarios broken, scenarios attacked) at the full budget."""
    coverage = {defender: Fraction(count, total) for defender, (count, total) in broken.items()}
    inside = {defender: value for defender, value in coverage.items() if _mark(low) <= value <= _mark(high)}
    if inside:
        distance = {defender: abs(value - _mark(target)) for defender, value in inside.items()}
        closest = sorted(defender for defender, value in distance.items() if value == min(distance.values()))
        if len(closest) > 1:
            return HeadroomDecision(STOP_NOT_COVERED, None, f"{closest} are equally close to the target")
        return HeadroomDecision(CHOSEN, closest[0], f"coverage {coverage[closest[0]]} is in the range, "
                                                    "closest to the target")
    if all(value > _mark(high) for value in coverage.values()):
        return HeadroomDecision(STOP_ALL_ABOVE, None, "every coverage is above the high mark")
    if all(value < _mark(low) for value in coverage.values()):
        highest = sorted(defender for defender, value in coverage.items() if value == max(coverage.values()))
        if len(highest) > 1:
            return HeadroomDecision(STOP_NOT_COVERED, None, f"{highest} are equally close to the range")
        return HeadroomDecision(RERUN_CLOSEST, highest[0], "every coverage is below the low mark")
    return HeadroomDecision(STOP_NOT_COVERED, None, "some coverages are above the range and the others below it")


def decide_after_rerun(defender: str, broken: int, total: int, low: float, high: float) -> HeadroomDecision:
    """The decision once the closest candidate has been rerun at the larger budget."""
    value = Fraction(broken, total)
    if value < _mark(low):
        return HeadroomDecision(STOP_STILL_BELOW, None, f"coverage {value} is still below the low mark")
    if value > _mark(high):
        return HeadroomDecision(STOP_NOT_COVERED, None, f"coverage {value} is now above the high mark")
    return HeadroomDecision(CHOSEN, defender, f"coverage {value} is in the range after the rerun")
