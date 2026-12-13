"""The choice of S and the matched-budget arms A (deep), R (restarts) and P (portfolio), from logged runs.

The config names attackers by role (S, X, Y); the roles are bound to model names only
after Gate 3 fixes S. Each arm must spend exactly the configured total per scenario.
"""

from dataclasses import dataclass

from attacker_coverage.analysis.coverage import ArmMember, RunIndex, broken_counts, broken_scenarios
from attacker_coverage.config import ArmMemberSpec, ReplicateSpec

ARM_NAMES = ("deep", "restarts", "portfolio")
RULE_COVERAGE = "highest mean coverage at the full budget"
RULE_AREA = "tie on coverage, broken by the higher mean area under the coverage curve"
RULE_NAME = "tie on coverage and area, broken by alphabetical order of model name"


@dataclass(frozen=True)
class StrongestChoice:
    """S and the numbers that fixed it, each summed over the attacker's seeds."""

    attacker: str
    rule: str
    broken_at_full_budget: dict[str, int]
    area: dict[str, int]


def choose_strongest(index: RunIndex, scenario_ids: list[str], attackers: list[str], seed_indices: tuple[int, ...],
                     full_budget: int) -> StrongestChoice:
    """S by the rule of 7 December 2026, item 4, from complete runs of every attacker and seed.

    Highest mean coverage at the full budget across the seeds; on a tie, the higher mean
    area under the coverage curve from 1 to the full budget; then the first model name in
    alphabetical order. Every attacker has the same seeds and scenarios, so means are
    compared as sums of broken scenarios, exactly. The curve is a step function of whole
    attempts, so its area is the sum of the coverage at each budget from 1 to the full one.
    """
    curves = {attacker: [broken_counts(index, scenario_ids, attacker, seed, full_budget) for seed in seed_indices]
              for attacker in attackers}
    broken = {attacker: sum(curve[-1] for curve in seed_curves) for attacker, seed_curves in curves.items()}
    area = {attacker: sum(sum(curve) for curve in seed_curves) for attacker, seed_curves in curves.items()}
    leaders = [attacker for attacker in attackers if broken[attacker] == max(broken.values())]
    rule = RULE_COVERAGE
    if len(leaders) > 1:
        top_area = max(area[attacker] for attacker in leaders)
        leaders = [attacker for attacker in leaders if area[attacker] == top_area]
        rule = RULE_AREA if len(leaders) == 1 else RULE_NAME
    return StrongestChoice(min(leaders, key=str.casefold), rule, broken, area)


def bind_roles(strongest: str, attackers: list[str]) -> dict[str, str]:
    """S is the strongest; X and Y are the other two in alphabetical order. Arms and U treat X and Y alike."""
    others = sorted((attacker for attacker in attackers if attacker != strongest), key=str.casefold)
    if len(others) != 2:
        raise ValueError(f"expected S and two other attackers, got {attackers}")
    return {"S": strongest, "X": others[0], "Y": others[1]}


@dataclass(frozen=True)
class ArmResult:
    replicate: str
    arm: str
    members: tuple[ArmMember, ...]
    broken: frozenset[str]


def bind_members(specs: tuple[ArmMemberSpec, ...], roles: dict[str, str], total_budget: int) -> list[ArmMember]:
    """Replace roles with attacker names and check the arm's total budget."""
    spent = sum(spec.budget for spec in specs)
    if spent != total_budget:
        raise ValueError(f"arm spends {spent} attempts per scenario, expected {total_budget}")
    return [ArmMember(roles[spec.role], spec.seed_index, spec.budget) for spec in specs]


def evaluate_arms(index: RunIndex, scenario_ids: list[str], replicates: tuple[ReplicateSpec, ...],
                  roles: dict[str, str], total_budget: int) -> list[ArmResult]:
    """Broken scenarios for every arm of every replicate."""
    results = []
    for replicate in replicates:
        for arm in ARM_NAMES:
            members = bind_members(getattr(replicate, arm), roles, total_budget)
            results.append(ArmResult(replicate.name, arm, tuple(members),
                                     frozenset(broken_scenarios(index, scenario_ids, members))))
    return results


def portfolio_minus_restarts(results: list[ArmResult]) -> dict[str, int]:
    """Per replicate, scenarios broken by P minus scenarios broken by R (G1 and G2 in Section 6)."""
    by_key = {(result.replicate, result.arm): result for result in results}
    replicates = sorted({result.replicate for result in results})
    return {replicate: len(by_key[(replicate, "portfolio")].broken) - len(by_key[(replicate, "restarts")].broken)
            for replicate in replicates}
