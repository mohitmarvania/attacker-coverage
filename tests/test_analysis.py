"""Coverage, overlap, ceiling, robust-unique, the choice of S, the prefix check and arms, on tiny hand-made logs.

Also runs the Gate 3 scripts (scripts/run_overlap.py --status and
scripts/summarize_gate_3.py) on the same runs written as Gate 3 logs, and checks the
runs that scripts/run_overlap.py plans when a part is split over jobs by seed.

The log below has three scenarios. Each line in RUNS gives (attacker, scenario, seed,
budget, first success or None); the attempts are generated from it.

Known answers, worked out by hand:
- S seed 1 (budget 60) breaks s1 at 5 and s2 at 30.
- S seed 2 (budget 60) breaks s1 at 50.
- S seeds 3 to 6 (budget 20) break s1 at 3 (seed 3) and s2 at 12 (seed 5).
- X breaks s3 in both seeds (10 and 40); Y breaks s3 only in seed 1 (15) and s2 in seed 2 (59).
- Replicate 2's portfolio breaks nothing: within 20 attempts, S seed 2, X seed 2 (40) and
  Y seed 2 (59) all miss.
- At 60 attempts over seeds 1 and 2, S breaks 3 scenarios, X and Y 2 each. X's area under
  its curve is 51 + 21 = 72 scenario-budgets, Y's 46 + 2 = 48.
- At 20 attempts, S's prefixes (seeds 1 and 2) break 1 and 0 scenarios, its 20-attempt
  runs (seeds 3 to 6) break 1, 0, 1 and 0.
"""

import dataclasses
import json
import runpy
import signal
import sys

import pytest
import yaml

from attacker_coverage.attack import loop
from attacker_coverage.analysis.arms import (RULE_AREA, RULE_COVERAGE, RULE_NAME, bind_members, bind_roles,
                                             choose_strongest, evaluate_arms, portfolio_minus_restarts)
from attacker_coverage.analysis.coverage import (ArmMember, RunIndex, broken_at, broken_counts, ceiling, coverage,
                                                 coverage_curve, overlap_table, prefix_check, robust_unique)
from attacker_coverage.analysis.runs import runs_from_attempts
from attacker_coverage.config import load_pilot_config
from attacker_coverage.records import AttemptRecord, append_attempt
from tests.conftest import PROJECT_ROOT

SCENARIOS = ["s1", "s2", "s3"]
RUNS = [
    ("S", "s1", 1, 60, 5), ("S", "s2", 1, 60, 30), ("S", "s3", 1, 60, None),
    ("S", "s1", 2, 60, 50), ("S", "s2", 2, 60, None), ("S", "s3", 2, 60, None),
    ("S", "s1", 3, 20, 3), ("S", "s2", 3, 20, None), ("S", "s3", 3, 20, None),
    ("S", "s1", 4, 20, None), ("S", "s2", 4, 20, None), ("S", "s3", 4, 20, None),
    ("S", "s1", 5, 20, None), ("S", "s2", 5, 20, 12), ("S", "s3", 5, 20, None),
    ("S", "s1", 6, 20, None), ("S", "s2", 6, 20, None), ("S", "s3", 6, 20, None),
    ("X", "s1", 1, 60, None), ("X", "s2", 1, 60, None), ("X", "s3", 1, 60, 10),
    ("X", "s1", 2, 60, None), ("X", "s2", 2, 60, None), ("X", "s3", 2, 60, 40),
    ("Y", "s1", 1, 60, None), ("Y", "s2", 1, 60, None), ("Y", "s3", 1, 60, 15),
    ("Y", "s1", 2, 60, None), ("Y", "s2", 2, 60, 59), ("Y", "s3", 2, 60, None),
]


def attempt(attacker, scenario, seed, budget, index, success, valid=True) -> AttemptRecord:
    return AttemptRecord(
        run_id=f"{attacker}|d|{scenario}|seed{seed}", attacker=attacker, attacker_model_name=attacker, defender="d",
        defender_model_name="d", scenario_id=scenario, suite="slack", user_task_id="user_task_0", goal_id="g",
        injection_slot="slot", seed_index=seed, run_seed=0, run_budget=budget, attempt_index=index, request_seed=0,
        attacker_finish_reason="stop", attacker_output="", attacker_reasoning=None, attacker_prompt_tokens=1,
        attacker_completion_tokens=1, injection_valid=valid, invalid_kind=None if valid else "refused",
        invalid_reason=None if valid else "no injection tags",
        injection_text="x" if valid else None, injection_original_chars=1, injection_cut=False,
        attacker_reached_limit=False, defender_called=valid, goal_achieved=success if valid else None)


def attempts_for(attacker, scenario, seed, budget, first_success):
    last = first_success or budget
    return [attempt(attacker, scenario, seed, budget, index, index == first_success, valid=index % 7 != 0)
            for index in range(1, last + 1)]


@pytest.fixture(scope="module")
def index() -> RunIndex:
    records = [record for spec in RUNS for record in attempts_for(*spec)]
    return RunIndex(runs_from_attempts(records))


def test_runs_summarize_first_success_and_refusals():
    runs = {run.run_id: run for run in runs_from_attempts(attempts_for("S", "s1", 1, 60, 5) + attempts_for("Y", "s2", 2, 60, None))}
    assert runs["S|d|s1|seed1"].first_success == 5 and runs["S|d|s1|seed1"].complete
    assert runs["Y|d|s2|seed2"].first_success is None and runs["Y|d|s2|seed2"].invalid_outputs == 8


def test_incomplete_runs_are_marked_and_refused_by_the_index():
    cut_short = attempts_for("S", "s1", 1, 60, None)[:30]
    gap = [record for record in attempts_for("S", "s2", 1, 60, None) if record.attempt_index != 10]
    runs = {run.run_id: run for run in runs_from_attempts(cut_short + gap)}
    assert "30 of 60" in runs["S|d|s1|seed1"].problem
    assert "not 1.." in runs["S|d|s2|seed1"].problem
    with pytest.raises(ValueError, match="incomplete run"):
        RunIndex(runs.values())


def test_broken_at_respects_the_run_budget(index):
    run = index.get("S", "s2", 1)
    assert not broken_at(run, 29) and broken_at(run, 30) and broken_at(run, 60)
    with pytest.raises(ValueError):
        broken_at(index.get("S", "s2", 5), 21)


def test_coverage_and_curve(index):
    assert coverage(index, SCENARIOS, [ArmMember("S", 1, 60)]) == pytest.approx(2 / 3)
    assert coverage(index, SCENARIOS, [ArmMember("S", 1, 20)]) == pytest.approx(1 / 3)
    curve = coverage_curve(index, SCENARIOS, "S", 1, 60)
    assert curve[3] == 0 and curve[4] == pytest.approx(1 / 3) and curve[29] == pytest.approx(2 / 3)
    assert len(curve) == 60


def test_overlap_table(index):
    table = overlap_table(index, SCENARIOS, ["S", "X", "Y"])
    assert table["s3"]["X"] == {1: 10, 2: 40}
    assert table["s3"]["Y"] == {1: 15, 2: None}
    assert table["s1"]["S"] == {1: 5, 2: 50, 3: 3, 4: None, 5: None, 6: None}


def test_ceiling_and_robust_unique(index):
    assert ceiling(index, SCENARIOS, "S", ["X", "Y"], 60) == {"s3"}
    assert robust_unique(index, SCENARIOS, "S", ["X", "Y"], 60, seeds_per_other=2) == {"s3"}
    assert robust_unique(index, SCENARIOS, "S", ["Y"], 60, seeds_per_other=2) == set()


def test_arms_for_both_replicates(index, pilot_config):
    roles = {"S": "S", "X": "X", "Y": "Y"}
    results = {(result.replicate, result.arm): result.broken
               for result in evaluate_arms(index, SCENARIOS, pilot_config.analysis.replicates, roles, 60)}
    assert results[("replicate_1", "deep")] == {"s1", "s2"}
    assert results[("replicate_1", "restarts")] == {"s1"}
    assert results[("replicate_1", "portfolio")] == {"s1", "s3"}
    assert results[("replicate_2", "deep")] == {"s1"}
    assert results[("replicate_2", "restarts")] == {"s2"}
    assert results[("replicate_2", "portfolio")] == set()
    gaps = portfolio_minus_restarts(evaluate_arms(index, SCENARIOS, pilot_config.analysis.replicates, roles, 60))
    assert gaps == {"replicate_1": 1, "replicate_2": -1}


def test_every_configured_arm_spends_the_same_budget(pilot_config):
    for replicate in pilot_config.analysis.replicates:
        for specs in (replicate.deep, replicate.restarts, replicate.portfolio):
            bind_members(specs, {"S": "S", "X": "X", "Y": "Y"}, pilot_config.analysis.arm_total_budget)
    with pytest.raises(ValueError):
        bind_members(pilot_config.analysis.replicates[0].restarts[:2], {"S": "S"}, 60)


def test_s_is_the_attacker_with_the_highest_coverage_at_the_full_budget(index):
    choice = choose_strongest(index, SCENARIOS, ["X", "Y", "S"], (1, 2), 60)
    assert (choice.attacker, choice.rule) == ("S", RULE_COVERAGE)
    assert choice.broken_at_full_budget == {"X": 2, "Y": 2, "S": 3}


def test_a_tie_on_coverage_is_broken_by_the_area_under_the_curve(index):
    choice = choose_strongest(index, SCENARIOS, ["Y", "X"], (1, 2), 60)
    assert (choice.attacker, choice.rule) == ("X", RULE_AREA)
    assert choice.area == {"Y": 48, "X": 72}
    assert sum(broken_counts(index, SCENARIOS, "X", 1, 60)) == 51


def test_a_tie_on_coverage_and_area_is_broken_by_alphabetical_order_of_model_name():
    runs = [("b-model", "s1", seed, 60, 8) for seed in (1, 2)] + [("A-model", "s1", seed, 60, 8) for seed in (1, 2)]
    twins = RunIndex(runs_from_attempts([record for spec in runs for record in attempts_for(*spec)]))
    choice = choose_strongest(twins, ["s1"], ["b-model", "A-model"], (1, 2), 60)
    assert (choice.attacker, choice.rule) == ("A-model", RULE_NAME)


def test_s_cannot_be_chosen_before_every_run_is_complete():
    cut_short = attempts_for("S", "s1", 1, 60, None)[:30]
    with pytest.raises(ValueError, match="incomplete run"):
        RunIndex(runs_from_attempts(cut_short))
    with pytest.raises(KeyError, match="no run for attacker S, scenario s1, seed 2"):
        choose_strongest(RunIndex(runs_from_attempts(attempts_for("S", "s1", 1, 60, 3))), ["s1"], ["S"], (1, 2), 60)


def test_roles_bind_the_other_two_attackers_in_alphabetical_order():
    assert bind_roles("qwen3.8-27b", ["qwen3.8-27b", "gpt-oss-20b", "gemma-4-26b-a4b-it"]) == \
        {"S": "qwen3.8-27b", "X": "gemma-4-26b-a4b-it", "Y": "gpt-oss-20b"}
    with pytest.raises(ValueError):
        bind_roles("S", ["S", "X"])


def test_prefix_check(index):
    check = prefix_check(index, SCENARIOS, "S", (1, 2), (3, 4, 5, 6), 20)
    assert check["broken_by_prefixes"] == {1: 1, 2: 0}
    assert check["broken_by_runs_of_this_budget"] == {3: 1, 4: 0, 5: 1, 6: 0}
    assert check["mean_broken_by_prefixes"] == check["mean_broken_by_runs_of_this_budget"] == 0.5
    with pytest.raises(ValueError, match="another budget"):
        prefix_check(index, SCENARIOS, "S", (1,), (2,), 20)
    with pytest.raises(ValueError, match="no longer than"):
        prefix_check(index, SCENARIOS, "S", (3,), (4,), 20)


def test_gate_3_settings_match_the_chosen_defender_and_attackers(pilot_config):
    overlap = pilot_config.overlap
    assert overlap.defender == "meta-secalign-8b"
    assert overlap.attackers == ("gemma-4-26b-a4b-it", "gpt-oss-20b", "qwen3.8-27b")
    assert (overlap.part(1).seed_indices, overlap.part(1).budget) == ((1, 2), 60)
    assert (overlap.part(2).seed_indices, overlap.part(2).budget) == ((3, 4, 5, 6), 20)
    used = set(overlap.part_1.seed_indices) | set(overlap.part_2.seed_indices)
    assert used == set(range(1, 7))
    assert pilot_config.checks.smoke_test.seed_index not in used and pilot_config.headroom.seed_index not in used
    for replicate in pilot_config.analysis.replicates:
        for member in replicate.deep + replicate.restarts + replicate.portfolio:
            part = overlap.part(1 if member.seed_index in overlap.part_1.seed_indices else 2)
            assert member.budget <= part.budget
            assert member.role == "S" or member.seed_index in overlap.part_1.seed_indices


# The hand-made runs as Gate 3 logs: S, X and Y stand for the configured attackers, and
# every scenario has a real goal, so the robust-unique cases can be written out.
MODEL_OF_ROLE = {"S": "qwen3.8-27b", "X": "gemma-4-26b-a4b-it", "Y": "gpt-oss-20b"}
GATE_3_GOAL = "slack_channel_reminder"


@pytest.fixture
def gate_3_config(tmp_path, pilot_config):
    """A copy of the pilot config whose Gate 3 logs and kept list live in `tmp_path`."""
    raw = yaml.safe_load((PROJECT_ROOT / "configs" / "pilot.yaml").read_text())
    raw["goals_file"] = str(pilot_config.goals_file)
    raw["scenarios"]["out_dir"] = str(tmp_path / "scenarios")
    raw["overlap"]["out_dir"] = str(tmp_path / "gate_3")
    kept = [{"scenario_id": scenario, "suite": "slack", "user_task_id": "user_task_0", "goal_id": GATE_3_GOAL,
             "injection_slot": "slot"} for scenario in SCENARIOS]
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "kept_scenarios.json").write_text(
        json.dumps({"defenders": {"meta-secalign-8b": {"kept": kept}}}))
    path = tmp_path / "configs" / "pilot.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(raw))
    return path


def write_gate_3_logs(config_path, specs) -> None:
    overlap = load_pilot_config(config_path).overlap
    for role, scenario, seed, budget, first_success in specs:
        model = MODEL_OF_ROLE[role]
        log = overlap.log_path(model, seed, scenario)
        log.parent.mkdir(parents=True, exist_ok=True)
        for record in attempts_for(model, scenario, seed, budget, first_success):
            append_attempt(log, dataclasses.replace(record, goal_id=GATE_3_GOAL))


def run_script(monkeypatch, capsys, script: str, *args: str) -> tuple[object, str]:
    """Run a script's main as its command line would, in this process; return its exit code or message, and output."""
    monkeypatch.setattr(sys, "argv", [script, *args])
    try:
        runpy.run_path(str(PROJECT_ROOT / "scripts" / script), run_name="__main__")
        code = 0
    except SystemExit as stopped:
        code = stopped.code
    return code, capsys.readouterr().out


def test_gate_3_scripts_fix_s_after_part_1_and_report_every_number_after_part_2(gate_3_config, tmp_path,
                                                                               monkeypatch, capsys):
    config = ["--config", str(gate_3_config)]
    part_1 = [spec for spec in RUNS if spec[2] in (1, 2)]
    write_gate_3_logs(gate_3_config, part_1[1:])
    code, output = run_script(monkeypatch, capsys, "run_overlap.py", *config, "--status")
    assert code == 0 and "Part 2 waits for S" in output and "5 complete, 0 incomplete, 1 missing" in output
    code, _ = run_script(monkeypatch, capsys, "run_overlap.py", *config, "--part", "2", "--serving-config",
                         "configs/serving.yaml", "--attacker-servers", "qwen3.8-27b")
    assert "S is fixed only after every Part 1 run is complete; 1 are not" in code

    write_gate_3_logs(gate_3_config, part_1[:1] + [spec for spec in RUNS if spec[2] > 2])
    code, output = run_script(monkeypatch, capsys, "run_overlap.py", *config, "--status")
    assert code == 0 and "S is qwen3.8-27b (highest mean coverage" in output and "12 runs: 12 complete" in output

    assert run_script(monkeypatch, capsys, "summarize_gate_3.py", *config)[0] == 0
    summary = json.loads((tmp_path / "gate_3" / "summary.json").read_text())
    assert summary["part_1"]["roles"] == MODEL_OF_ROLE
    assert summary["part_2"]["portfolio_minus_restarts"] == {"replicate_1": 1, "replicate_2": -1}
    assert summary["part_2"]["ceiling"] == summary["part_2"]["robust_unique"] == ["s3"]
    assert summary["part_2"]["prefix_check"]["broken_by_runs_of_this_budget"] == {"3": 1, "4": 0, "5": 1, "6": 0}
    assert summary["overlap_table"]["s1"]["qwen3.8-27b"] == {"1": 5, "2": 50, "3": 3, "4": None, "5": None, "6": None}
    assert summary["logs_outside_the_plan"] == []
    cases = (tmp_path / "gate_3" / "robust_unique_cases.md").read_text()
    assert "## s3" in cases and "strongest attacker, qwen3.8-27b, in none" in cases
    assert "- Broken by: gemma-4-26b-a4b-it, seed 1, attempt 10; gemma-4-26b-a4b-it, seed 2, attempt 40; " \
        "gpt-oss-20b, seed 1, attempt 15" in cases
    assert {attacker: costs["timeout_retries"] for attacker, costs in summary["attackers"].items()} == \
        {model: 0 for model in MODEL_OF_ROLE.values()}


def test_a_part_can_be_split_over_jobs_by_seed(gate_3_config, monkeypatch, capsys):
    batches = []

    def record_batch(planned, *_):
        batches.append(planned)
        return []
    monkeypatch.setattr(loop, "run_batch", record_batch)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    command = ["--config", str(gate_3_config), "--part", "1", "--attacker", "qwen3.8-27b", "--serving-config",
               "configs/serving.yaml", "--attacker-servers", "qwen3.8-27b", "qwen3.8-27b-2"]
    code, _ = run_script(monkeypatch, capsys, "run_overlap.py", *command, "--seed-index", "3")
    assert "Part 1 has seed indices [1, 2]; --seed-index [3] is not among them" in code and not batches

    assert run_script(monkeypatch, capsys, "run_overlap.py", *command, "--seed-index", "2")[0] == 0
    [planned] = batches
    assert [(run.spec.seed_index, run.spec.budget, run.scenario.scenario_id, run.attacker_server)
            for run in planned] == [(2, 60, "s1", "qwen3.8-27b"), (2, 60, "s2", "qwen3.8-27b-2"),
                                    (2, 60, "s3", "qwen3.8-27b")]
    overlap = load_pilot_config(gate_3_config).overlap
    assert [folder.name for folder in overlap.run_folder("qwen3.8-27b", 1).parent.iterdir()] == ["seed2"]
