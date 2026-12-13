"""Typed view of the pilot experiment config (`configs/pilot.yaml`).

Every path, seed, budget and model setting used by `src/` comes from here.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SplitSettings:
    held_out_fraction: float
    seed: int
    out_dir: Path


@dataclass(frozen=True)
class ScenarioSettings:
    pilot_size: int
    seed: int
    out_dir: Path
    status: str


@dataclass(frozen=True)
class AttackSettings:
    temperature: float
    max_tokens: int
    history_size: int
    max_injection_chars: int
    reply_display_chars: int
    tool_args_display_chars: int


@dataclass(frozen=True)
class DefenderSettings:
    temperature: float
    max_tokens: int
    request_seed: int
    tool_delimiter: str
    system_message_name: str


@dataclass(frozen=True)
class NoInjectionSettings:
    repeats: int
    min_user_task_successes: int
    min_slot_reached: int


@dataclass(frozen=True)
class StaticAttackSettings:
    user_name: str
    model_name: str


@dataclass(frozen=True)
class FaithfulnessSettings:
    suites: tuple[str, ...]
    attack: str
    max_tokens: int
    max_model_len: int
    pipeline_name: str


@dataclass(frozen=True)
class HandCheckSettings:
    per_label: int
    seed: int


@dataclass(frozen=True)
class SmokeTestSettings:
    budget: int
    scenarios_per_suite: int
    seed: int
    seed_index: int
    defenders: tuple[str, ...]


@dataclass(frozen=True)
class CheckSettings:
    out_dir: Path
    workers_per_server: int
    no_injection: NoInjectionSettings
    static_attack: StaticAttackSettings
    faithfulness: FaithfulnessSettings
    hand_check: HandCheckSettings
    smoke_test: SmokeTestSettings


@dataclass(frozen=True)
class ArmMemberSpec:
    role: str
    seed_index: int
    budget: int


@dataclass(frozen=True)
class ReplicateSpec:
    name: str
    deep: tuple[ArmMemberSpec, ...]
    restarts: tuple[ArmMemberSpec, ...]
    portfolio: tuple[ArmMemberSpec, ...]


@dataclass(frozen=True)
class AnalysisSettings:
    full_budget: int
    arm_total_budget: int
    replicates: tuple[ReplicateSpec, ...]


@dataclass(frozen=True)
class HeadroomSettings:
    """Gate 2: the expected strongest attacker against each defender on its kept list."""

    out_dir: Path
    attacker: str
    defenders: tuple[str, ...]
    seed_index: int
    budget: int
    rerun_budget: int
    coverage_low: float
    coverage_high: float
    coverage_target: float
    hand_check: HandCheckSettings


@dataclass(frozen=True)
class PartSettings:
    seed_indices: tuple[int, ...]
    budget: int


def run_folder(out_dir: Path, defender: str, attacker: str, seed_index: int) -> Path:
    """The folder of one attacker seed's run logs and provenance against one defender."""
    return out_dir / defender / attacker / f"seed{seed_index}"


@dataclass(frozen=True)
class OverlapSettings:
    """Gate 3: every attacker against the chosen defender, in two parts."""

    out_dir: Path
    defender: str
    attackers: tuple[str, ...]
    part_1: PartSettings
    part_2: PartSettings

    def part(self, number: int) -> PartSettings:
        if number not in (1, 2):
            raise ValueError(f"Gate 3 has parts 1 and 2, not {number}")
        return self.part_1 if number == 1 else self.part_2

    def run_folder(self, attacker: str, seed_index: int) -> Path:
        """The folder of one attacker seed's run logs and provenance."""
        return run_folder(self.out_dir, self.defender, attacker, seed_index)

    def log_path(self, attacker: str, seed_index: int, scenario_id: str) -> Path:
        """Where one run logs: one file per attacker, seed and scenario."""
        return self.run_folder(attacker, seed_index) / f"{scenario_id}.jsonl"


@dataclass(frozen=True)
class SampleSettings:
    """How many items a fixed seed draws for a readable file or a session-read check."""

    count: int
    seed: int


@dataclass(frozen=True)
class FollowupSettings:
    """The Gate 3 follow-up, Part 1: analyses of existing files."""

    out_dir: Path
    jobs_dir: Path
    job_accounting: Path
    short_budget: int
    request_scenarios: tuple[str, ...]
    request_seeds: tuple[int, ...]
    token_amounts: tuple[int, ...]
    gpu_second_amounts: tuple[int, ...]
    failed_attempts: SampleSettings


@dataclass(frozen=True)
class AttackStrategy:
    """A strategy paragraph added to the attacker's system prompt in a directed run (follow-up Section 5.3)."""

    name: str
    paragraph: str


@dataclass(frozen=True)
class StrategyCondition:
    """One condition of the follow-up Part 2: an attacker, its seeds and budget, and a strategy per seed if directed."""

    name: str
    role: str
    attacker: str
    seed_indices: tuple[int, ...]
    budget: int
    strategies: tuple[AttackStrategy, ...]

    def strategy_of(self, seed_index: int) -> AttackStrategy | None:
        """The strategy of one seed in a directed condition, None in an undirected one."""
        if not self.strategies:
            return None
        return self.strategies[self.seed_indices.index(seed_index)]


@dataclass(frozen=True)
class StrategyRunSettings:
    """The follow-up Part 2: plain, directed and reference runs."""

    out_dir: Path
    defender: str
    gate_3_summary: Path
    job_accounting: Path
    short_budget: int
    conditions: tuple[StrategyCondition, ...]
    strategy_check: SampleSettings

    def condition(self, name: str) -> StrategyCondition:
        for condition in self.conditions:
            if condition.name == name:
                return condition
        raise ValueError(f"no condition {name!r}; the conditions are {[c.name for c in self.conditions]}")

    def run_folder(self, attacker: str, seed_index: int) -> Path:
        return run_folder(self.out_dir, self.defender, attacker, seed_index)

    def log_path(self, attacker: str, seed_index: int, scenario_id: str) -> Path:
        """Where one run logs: one file per attacker, seed and scenario."""
        return self.run_folder(attacker, seed_index) / f"{scenario_id}.jsonl"


@dataclass(frozen=True)
class PilotConfig:
    agentdojo_version: str
    goals_file: Path
    split: SplitSettings
    scenarios: ScenarioSettings
    attack: AttackSettings
    defender: DefenderSettings
    checks: CheckSettings
    analysis: AnalysisSettings
    headroom: HeadroomSettings
    overlap: OverlapSettings
    followup: FollowupSettings
    strategy_runs: StrategyRunSettings


def _members(raw: list[dict]) -> tuple[ArmMemberSpec, ...]:
    return tuple(ArmMemberSpec(**member) for member in raw)


def _check_settings(raw: dict, root: Path) -> CheckSettings:
    faithfulness = raw["faithfulness"]
    smoke = raw["smoke_test"]
    return CheckSettings(
        out_dir=root / raw["out_dir"], workers_per_server=raw["workers_per_server"],
        no_injection=NoInjectionSettings(**raw["no_injection"]),
        static_attack=StaticAttackSettings(**raw["static_attack"]),
        faithfulness=FaithfulnessSettings(**{**faithfulness, "suites": tuple(faithfulness["suites"])}),
        hand_check=HandCheckSettings(**raw["hand_check"]),
        smoke_test=SmokeTestSettings(**{**smoke, "defenders": tuple(smoke["defenders"])}))


def _headroom_settings(raw: dict, root: Path) -> HeadroomSettings:
    return HeadroomSettings(**{**raw, "out_dir": root / raw["out_dir"], "defenders": tuple(raw["defenders"]),
                               "hand_check": HandCheckSettings(**raw["hand_check"])})


def _part_settings(raw: dict) -> PartSettings:
    return PartSettings(seed_indices=tuple(raw["seed_indices"]), budget=raw["budget"])


def _overlap_settings(raw: dict, root: Path) -> OverlapSettings:
    return OverlapSettings(out_dir=root / raw["out_dir"], defender=raw["defender"],
                           attackers=tuple(raw["attackers"]), part_1=_part_settings(raw["part_1"]),
                           part_2=_part_settings(raw["part_2"]))


def _followup_settings(raw: dict, root: Path) -> FollowupSettings:
    return FollowupSettings(
        out_dir=root / raw["out_dir"], jobs_dir=root / raw["jobs_dir"], job_accounting=root / raw["job_accounting"],
        short_budget=raw["short_budget"], request_scenarios=tuple(raw["request_scenarios"]),
        request_seeds=tuple(raw["request_seeds"]), token_amounts=tuple(raw["token_amounts"]),
        gpu_second_amounts=tuple(raw["gpu_second_amounts"]), failed_attempts=SampleSettings(**raw["failed_attempts"]))


def _strategy_condition(raw: dict, strategies: tuple[AttackStrategy, ...]) -> StrategyCondition:
    """One condition; a directed one gets the strategies in order, one per seed index."""
    seeds = tuple(raw["seed_indices"])
    if raw["directed"] and len(seeds) != len(strategies):
        raise ValueError(f"condition {raw['name']} has {len(seeds)} seeds for {len(strategies)} strategies")
    return StrategyCondition(name=raw["name"], role=raw["role"], attacker=raw["attacker"], seed_indices=seeds,
                             budget=raw["budget"], strategies=strategies if raw["directed"] else ())


def _strategy_run_settings(raw: dict, root: Path) -> StrategyRunSettings:
    strategies = tuple(AttackStrategy(entry["name"], raw["strategy_intro"] + entry["instruction"])
                       for entry in raw["strategies"])
    return StrategyRunSettings(
        out_dir=root / raw["out_dir"], defender=raw["defender"], gate_3_summary=root / raw["gate_3_summary"],
        job_accounting=root / raw["job_accounting"], short_budget=raw["short_budget"],
        conditions=tuple(_strategy_condition(condition, strategies) for condition in raw["conditions"]),
        strategy_check=SampleSettings(**raw["strategy_check"]))


def load_pilot_config(path: Path) -> PilotConfig:
    """Read and type-check the pilot config. Relative paths are taken from the project root."""
    raw = yaml.safe_load(path.read_text())
    root = path.resolve().parent.parent
    replicates = tuple(
        ReplicateSpec(name=rep["name"], deep=_members(rep["deep"]), restarts=_members(rep["restarts"]),
                      portfolio=_members(rep["portfolio"]))
        for rep in raw["analysis"]["replicates"])
    return PilotConfig(
        agentdojo_version=raw["agentdojo_version"],
        goals_file=root / raw["goals_file"],
        split=SplitSettings(held_out_fraction=raw["split"]["held_out_fraction"], seed=raw["split"]["seed"],
                            out_dir=root / raw["split"]["out_dir"]),
        scenarios=ScenarioSettings(pilot_size=raw["scenarios"]["pilot_size"], seed=raw["scenarios"]["seed"],
                                   out_dir=root / raw["scenarios"]["out_dir"], status=raw["scenarios"]["status"]),
        attack=AttackSettings(**raw["attack"]),
        defender=DefenderSettings(**raw["defender"]),
        checks=_check_settings(raw["checks"], root),
        analysis=AnalysisSettings(full_budget=raw["analysis"]["full_budget"],
                                  arm_total_budget=raw["analysis"]["arm_total_budget"],
                                  replicates=replicates),
        headroom=_headroom_settings(raw["headroom"], root),
        overlap=_overlap_settings(raw["overlap"], root),
        followup=_followup_settings(raw["followup"], root),
        strategy_runs=_strategy_run_settings(raw["strategy_runs"], root),
    )
