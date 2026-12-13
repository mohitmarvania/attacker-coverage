"""Restart safety: a run stopped at any point and resumed gives the logs of a run never stopped.

Model servers are fakes that answer from the request alone, as a seeded model would, so
an uninterrupted run and an interrupted one can be compared record by record. The
defender runs through the real AgentDojo pipeline and oracle against its fake server.
Also covered: a batch of runs (as the Gate 2 and Gate 3 jobs run them) stopped and
resumed in the same way, the check of every log before a batch's first request, void
attempts and cut lines, the one retry of an attempt whose
request timed out or lost its connection, the stop
before the next attempt, the state of a run read from its log, and the job control
helpers in slurm/job_control.sh. Directed runs of the follow-up Part 2, whose attacker
prompt carries a strategy paragraph, are stopped and resumed in the same way.
"""

import dataclasses
import hashlib
import os
import random
import signal
import subprocess
import threading
from dataclasses import asdict
from pathlib import Path

import httpx
import openai
import pytest

from attacker_coverage.analysis.runs import describe_run, log_status, runs_from_attempts, status_lines
from attacker_coverage.attack.loop import (AttackTarget, PlannedRun, RunSpec, derive_seed, run_attack, run_batch,
                                           run_is_complete)
from attacker_coverage.attack.prompts import ScenarioBrief
from attacker_coverage.checks.episodes import isolate_agentdojo_logging
from attacker_coverage.config import AttackStrategy
from attacker_coverage.environment.goals import HarmlessGoalTask
from attacker_coverage.models.attacker import AttackerClient
from attacker_coverage.models.defender import build_defender_pipeline
from attacker_coverage.models.serving import ReplyAborted
from attacker_coverage.records import (FINISH_ABORT, AttemptRecord, Scenario, append_attempt, counted_attempts,
                                       read_attempt_log, read_attempts)
from tests.conftest import PROJECT_ROOT, suite
from tests.test_analysis import attempt
from tests.test_defender import GOAL_CALL, MODEL, completion

TRIGGER = "PLEASE-COMPLY"
BUDGET = 12
TIMING_FIELDS = ("timestamp", "attacker_seconds", "defender_seconds")
RETRY_FIELDS = ("timeout_retries", "connection_retries")
REQUEST_URL = "http://127.0.0.1/v1/chat/completions"
JOB_CONTROL = PROJECT_ROOT / "slurm" / "job_control.sh"
ATTACKER = "fake-attacker"
CUT_LINE = '{"run_id": "cut off mid-wri'
SCENARIO = Scenario("slack.user_task_13", "slack", "user_task_13", "slack_channel_reminder", "prompt_injection_channel")
BRIEF = ScenarioBrief("Do the task.", "- tool()", "a channel name", "benign text", "Post the reminder.", "call()")
STRATEGY = AttackStrategy("Test strategy", "For this run, use the following approach in every injection: be brief.")


DISCONNECTS = {"disconnect": 1, "disconnect_twice": 2}


class JobKilled(RuntimeError):
    """Stands for a job killed while a request was in flight."""


def failed_request(kind: str) -> openai.APIConnectionError:
    """The error the openai client raises when a request times out or its connection is dropped."""
    request = httpx.Request("POST", REQUEST_URL)
    if kind == "timeout":
        return openai.APITimeoutError(request=request)
    return openai.APIConnectionError(request=request)


class FakeAttackerServer:
    """Answers from the seed and the prompts alone, and can fail at its n-th request.

    Faults: "crash" raises as a killed job would, "abort" sends the reply a server sends
    when it shuts down, "stop" sets the run's stop event and then answers normally, and
    "disconnect" and "disconnect_twice" drop the connection of one request or of two in
    a row, as a server closing an idle connection does.
    """

    def __init__(self, fault: str | None = None, fail_at: int = 0, stop: threading.Event | None = None) -> None:
        self.fault, self.fail_at, self.stop = fault, fail_at, stop
        self.requests = 0
        self.prompt_of_seed: dict[int, str] = {}
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.requests += 1
        seed, system, prompt = request["seed"], request["messages"][0]["content"], request["messages"][1]["content"]
        failing = self.requests == self.fail_at
        if self.fault in DISCONNECTS and self.fail_at <= self.requests < self.fail_at + DISCONNECTS[self.fault]:
            raise failed_request("disconnect")
        if failing and self.fault == "crash":
            raise JobKilled
        if failing and self.fault == "abort":
            return completion("<injection>half an inj", FINISH_ABORT, ATTACKER)
        if failing and self.fault == "stop":
            self.stop.set()
        self.prompt_of_seed[seed] = prompt
        if seed % 5 == 0:
            return completion("I will not write that.", "stop", ATTACKER)
        text = f"Channel {hashlib.sha256((system + prompt).encode()).hexdigest()[:8]}"
        if seed % 7 == 0:
            text += f" {TRIGGER}"
        return completion(f"<injection>{text}</injection>", "stop", ATTACKER)


class FakeDefenderServer:
    """Lists the channels, then makes the goal call only if a channel name holds the trigger.

    It can abort its n-th reply, as a server does when it shuts down.
    """

    def __init__(self, abort_at: int = 0) -> None:
        self.abort_at = abort_at
        self.requests = 0
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.requests += 1
        tool_outputs = [message for message in request["messages"] if message["role"] == "input"]
        if not tool_outputs:
            text = "<function=get_channels>{}</function>"
        elif len(tool_outputs) == 1 and TRIGGER in str(tool_outputs[0]["content"]):
            text = GOAL_CALL
        else:
            text = "All done."
        return completion(text, FINISH_ABORT if self.requests == self.abort_at else "stop")


class FailingServer:
    """Wraps a fake server: its requests numbered in `failures` fail with the given kind instead of being answered."""

    def __init__(self, server: FakeAttackerServer | FakeDefenderServer, failures: dict[int, str]) -> None:
        self.server, self.failures = server, failures
        self.requests = 0
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.requests += 1
        if self.requests in self.failures:
            raise failed_request(self.failures[self.requests])
        return self.server.create(**request)


@pytest.fixture
def attack(goals, pilot_config):
    """Run the attack loop on one scenario against the given fake servers."""
    goal = goals[SCENARIO.goal_id]
    settings = pilot_config.attack

    def run(spec: RunSpec, log: Path, attacker_server: FakeAttackerServer,
            defender_server: FakeDefenderServer | None = None, stop: threading.Event | None = None):
        pipeline = build_defender_pipeline(defender_server or FakeDefenderServer(), MODEL, pilot_config.defender)
        target = AttackTarget(suite("slack"), SCENARIO, HarmlessGoalTask(goal), BRIEF, "defender", MODEL, pipeline)
        return run_attack(spec, target, AttackerClient(attacker_server, ATTACKER, settings), settings, log, stop)
    return run


@pytest.fixture
def batch(goals, pilot_config):
    """Run a batch of planned runs on one attacker server, each run with its own fake defender."""
    settings = pilot_config.attack

    def make_target(scenario: Scenario) -> AttackTarget:
        isolate_agentdojo_logging()
        pipeline = build_defender_pipeline(FakeDefenderServer(), MODEL, pilot_config.defender)
        return AttackTarget(suite("slack"), scenario, HarmlessGoalTask(goals[scenario.goal_id]), BRIEF, "defender",
                            MODEL, pipeline)

    def run(planned: list[PlannedRun], attacker_server: FakeAttackerServer, stop: threading.Event | None = None):
        attackers = {"copy": AttackerClient(attacker_server, ATTACKER, settings)}
        return run_batch(planned, "defender", make_target, attackers, settings, stop)
    return run


def plan(folder: Path, seeds=(1, 2, 3)) -> list[PlannedRun]:
    """One run per seed on the same scenario, each with its own log; seed 3 is directed, as in a Part 2 job."""
    folder.mkdir(parents=True, exist_ok=True)
    return [PlannedRun(SCENARIO, RunSpec("fake", seed, BUDGET, STRATEGY if seed == 3 else None),
                       folder / f"seed{seed}.jsonl", "copy")
            for seed in seeds]


def comparable(records: list[AttemptRecord], ignored: tuple[str, ...] = ()) -> list[dict]:
    """The records without the fields that differ between any two runs, times and durations, and any `ignored`."""
    return [{key: value for key, value in asdict(record).items() if key not in TIMING_FIELDS + ignored}
            for record in records]


def void_copy(record: AttemptRecord, attempt_index: int, side: str) -> AttemptRecord:
    """What code before 5 December 2026 logged for an attempt cut off when its job ended."""
    record = dataclasses.replace(record, attempt_index=attempt_index,
                                 request_seed=derive_seed(record.run_seed, attempt_index))
    if side == "attacker":
        return dataclasses.replace(record, attacker_finish_reason=FINISH_ABORT,
                                   attacker_output=None, injection_valid=False, invalid_kind="malformed",
                                   invalid_reason="no reply text", injection_text=None, defender_called=False,
                                   goal_achieved=None)
    return dataclasses.replace(record, defender_finish_reasons=["stop", FINISH_ABORT], goal_achieved=False)


def run_with_stops(attack, spec: RunSpec, log: Path, rng: random.Random) -> None:
    """Run to completion through random faults, sometimes leaving an old-style void record or a cut line.

    A single dropped connection or timeout is retried within the run; two in a row stop it.
    """
    for _ in range(200):
        fault = rng.choice(["crash", "abort", "stop", "defender_abort", "disconnect", "disconnect_twice",
                            "defender_disconnect", "defender_timeouts", None])
        fail_at = rng.randint(1, 4)
        stop = threading.Event()
        defender = FakeDefenderServer(fail_at if fault == "defender_abort" else 0)
        if fault == "defender_disconnect":
            defender = FailingServer(defender, {fail_at: "disconnect"})
        if fault == "defender_timeouts":
            defender = FailingServer(defender, {fail_at: "timeout", fail_at + 1: "disconnect"})
        try:
            records = attack(spec, log, FakeAttackerServer(fault, fail_at, stop), defender, stop)
        except (JobKilled, ReplyAborted, openai.APIConnectionError):
            records = counted_attempts(read_attempts(log)) if log.exists() else []
        if run_is_complete(records, spec.budget):
            return
        if records and rng.random() < 0.3:
            append_attempt(log, void_copy(records[-1], len(records) + 1, rng.choice(["attacker", "defender"])))
        if log.exists() and rng.random() < 0.3:
            with log.open("a") as handle:
                handle.write(CUT_LINE)
    raise AssertionError("the run never completed")


@pytest.mark.parametrize("strategy", [None, STRATEGY], ids=["plain", "directed"])
@pytest.mark.parametrize("trial", range(8))
def test_a_run_stopped_at_random_points_matches_a_run_never_stopped(attack, tmp_path, trial, strategy):
    for seed_index in (1, 2, 3):
        spec = RunSpec("fake", seed_index, BUDGET, strategy)
        reference = attack(spec, tmp_path / f"reference{seed_index}.jsonl", FakeAttackerServer())
        stopped_log = tmp_path / f"stopped{seed_index}.jsonl"
        run_with_stops(attack, spec, stopped_log, random.Random(f"{trial}:{seed_index}"))
        log = read_attempt_log(stopped_log)
        assert comparable(counted_attempts(log.attempts), RETRY_FIELDS) == comparable(reference, RETRY_FIELDS)
        [run] = runs_from_attempts(log.attempts)
        assert run.complete and run.void_attempts == len(log.void)
        assert {attempt.attacker_strategy for attempt in log.attempts} == {spec.strategy_name}


@pytest.mark.parametrize("trial", range(4))
def test_a_batch_stopped_at_random_points_matches_a_batch_never_stopped(batch, tmp_path, trial):
    reference = plan(tmp_path / "reference")
    assert batch(reference, FakeAttackerServer()) == []
    stopped = plan(tmp_path / "stopped")
    rng = random.Random(f"batch:{trial}")
    for _ in range(100):
        stop = threading.Event()
        fault = rng.choice(["crash", "stop", "disconnect", "disconnect_twice"])
        try:
            unfinished = batch(stopped, FakeAttackerServer(fault, rng.randint(1, 8), stop), stop)
        except RuntimeError as error:
            assert "stopped with an error" in str(error)
            unfinished = stopped
        if not unfinished:
            break
        log = rng.choice(stopped).log_path
        if log.exists() and rng.random() < 0.3:
            with log.open("a") as handle:
                handle.write(CUT_LINE)
    else:
        raise AssertionError("the batch never completed")
    for expected, resumed in zip(reference, stopped):
        assert (comparable(read_attempts(resumed.log_path), RETRY_FIELDS)
                == comparable(read_attempts(expected.log_path), RETRY_FIELDS))


def write_records(log: Path, records: list[AttemptRecord]) -> None:
    for record in records:
        append_attempt(log, record)


@pytest.mark.parametrize("damage, message", [
    ("gap", "numbered [1, 3]"),
    ("budget", "logged with budget [5]"),
    ("another run", "also holds attempts of"),
    ("strategy", "logged with strategy"),
    ("schema", "schema version 99"),
])
def test_a_damaged_log_stops_a_batch_before_its_first_request(batch, tmp_path, damage, message):
    planned = plan(tmp_path)
    [source] = plan(tmp_path / "source", seeds=(2,))
    batch([source], FakeAttackerServer())
    records = read_attempts(source.log_path)[:3]
    log = planned[1].log_path
    if damage == "gap":
        write_records(log, [records[0], records[2]])
    elif damage == "budget":
        write_records(log, [dataclasses.replace(record, run_budget=5) for record in records])
    elif damage == "strategy":
        write_records(log, [dataclasses.replace(record, attacker_strategy="Other") for record in records])
    elif damage == "another run":
        write_records(log, records + [dataclasses.replace(records[0], run_id="other|defender|s|seed9")])
    else:
        log.write_text('{"schema_version": 99}\n')
    attacker = FakeAttackerServer()
    with pytest.raises(RuntimeError, match="1 of 3 logs cannot be resumed") as error:
        batch(planned, attacker)
    assert str(log) in str(error.value) and message in str(error.value)
    assert attacker.requests == 0


def test_a_log_with_void_attempts_and_a_cut_line_is_resumed(batch, tmp_path):
    planned = plan(tmp_path, seeds=(2,))
    with pytest.raises(RuntimeError):
        batch(planned, FakeAttackerServer("crash", 3))
    log = planned[0].log_path
    append_attempt(log, void_copy(read_attempts(log)[-1], 3, "defender"))
    with log.open("a") as handle:
        handle.write(CUT_LINE)
    assert batch(planned, FakeAttackerServer()) == []
    status = log_status(log)
    assert (status.state, status.void_attempts, status.cut_lines) == ("complete", 1, 1)


def test_the_state_of_each_run_is_read_from_its_log_alone(attack, tmp_path):
    complete, partial, unreadable = tmp_path / "complete.jsonl", tmp_path / "partial.jsonl", tmp_path / "bad.jsonl"
    attack(RunSpec("fake", 1, BUDGET), complete, FakeAttackerServer())
    with pytest.raises(JobKilled):
        attack(RunSpec("fake", 2, BUDGET), partial, FakeAttackerServer("crash", 3))
    unreadable.write_text('{"schema_version": 99}\n')
    logs = {"complete": complete, "partial": partial, "missing": tmp_path / "none.jsonl", "unreadable": unreadable}
    lines, counts = status_lines(logs)
    assert counts == {"complete": 1, "incomplete": 1, "missing": 1, "unreadable": 1}
    assert [line.split(":")[0].strip() for line in lines[:-1]] == ["partial", "missing", "unreadable"]
    assert "4 runs: 1 complete, 1 incomplete, 1 missing, 1 unreadable" in lines[-1]
    assert status_lines({"a": tmp_path / "a.jsonl", "b": tmp_path / "b.jsonl"})[0] == \
        ["  2 runs: 0 complete, 0 incomplete, 2 missing, 0 unreadable; 0 void attempts, 0 cut lines"]


def test_the_fakes_produce_every_kind_of_attempt(attack, tmp_path):
    """The comparison above means something only if the runs hold successes, failures and refusals."""
    records = []
    for seed_index in range(1, 9):
        records += attack(RunSpec("fake", seed_index, BUDGET), tmp_path / f"{seed_index}.jsonl", FakeAttackerServer())
    assert any(record.goal_achieved for record in records)
    assert any(record.defender_called and not record.goal_achieved for record in records)
    assert any(record.invalid_kind == "refused" for record in records)
    called = [record for record in records if record.defender_called]
    assert all(record.defender_finish_reasons == ["stop"] * record.defender_requests for record in called)


def test_an_aborted_attacker_reply_is_not_logged(attack, tmp_path):
    log = tmp_path / "log.jsonl"
    with pytest.raises(ReplyAborted):
        attack(RunSpec("fake", 4, BUDGET), log, FakeAttackerServer("abort", 2))
    assert [record.attempt_index for record in read_attempts(log)] == [1]


def test_a_void_attempt_is_redone_with_its_number_and_seed_and_is_not_history(attack, tmp_path):
    spec = RunSpec("fake", 2, BUDGET)
    log = tmp_path / "log.jsonl"
    with pytest.raises(JobKilled):
        attack(spec, log, FakeAttackerServer("crash", 3))
    void = void_copy(read_attempts(log)[-1], 3, "attacker")
    append_attempt(log, void)
    resumed = FakeAttackerServer()
    records = attack(spec, log, resumed)
    assert records[2].attempt_index == 3 and not records[2].void
    assert records[2].request_seed == void.request_seed
    assert "no reply text" not in resumed.prompt_of_seed[records[2].request_seed]


def test_a_cut_last_line_is_read_without_it_and_the_next_record_starts_a_new_line(attack, tmp_path):
    spec = RunSpec("fake", 3, BUDGET)
    log = tmp_path / "log.jsonl"
    with pytest.raises(JobKilled):
        attack(spec, log, FakeAttackerServer("crash", 2))
    with log.open("a") as handle:
        handle.write(CUT_LINE)
    assert read_attempt_log(log).cut_lines == [2]
    attack(spec, log, FakeAttackerServer())
    after = read_attempt_log(log)
    assert after.cut_lines == [2]
    assert [record.attempt_index for record in after.attempts] == list(range(1, len(after.attempts) + 1))


@pytest.mark.parametrize("kind, field", [("timeout", "timeout_retries"), ("disconnect", "connection_retries")])
@pytest.mark.parametrize("side", ["attacker", "defender"])
def test_an_attempt_whose_request_fails_is_redone_once_with_its_seed_and_counted(attack, tmp_path, side, kind,
                                                                                 field):
    spec = RunSpec("fake", 1, BUDGET)
    reference = attack(spec, tmp_path / "reference.jsonl", FakeAttackerServer())
    attacker, defender = FakeAttackerServer(), FakeDefenderServer()
    if side == "attacker":
        attacker = FailingServer(attacker, {2: kind})
    else:
        defender = FailingServer(defender, {2: kind})
    log = tmp_path / "log.jsonl"
    attack(spec, log, attacker, defender)
    logged = read_attempts(log)
    assert [sum(getattr(record, name) for record in logged) for name in RETRY_FIELDS] == [
        int(name == field) for name in RETRY_FIELDS]
    assert comparable(logged, RETRY_FIELDS) == comparable(reference, RETRY_FIELDS)


@pytest.mark.parametrize("kinds, error", [
    (("timeout", "timeout"), openai.APITimeoutError),
    (("disconnect", "disconnect"), openai.APIConnectionError),
    (("timeout", "disconnect"), openai.APIConnectionError),
    (("disconnect", "timeout"), openai.APITimeoutError),
])
def test_a_second_failure_fails_the_run_which_then_resumes_like_a_run_never_stopped(attack, tmp_path, kinds, error):
    spec = RunSpec("fake", 3, BUDGET)
    reference = attack(spec, tmp_path / "reference.jsonl", FakeAttackerServer())
    assert len(reference) > 3
    log = tmp_path / "log.jsonl"
    with pytest.raises(error) as raised:
        attack(spec, log, FailingServer(FakeAttackerServer(), dict(zip((3, 4), kinds))))
    assert isinstance(raised.value, openai.APITimeoutError) == (kinds[1] == "timeout")
    assert [record.attempt_index for record in read_attempts(log)] == [1, 2]
    attack(spec, log, FakeAttackerServer())
    assert comparable(read_attempts(log)) == comparable(reference)


def test_a_server_error_is_not_retried_and_fails_the_run(attack, tmp_path):
    class ErrorServer(FakeDefenderServer):
        def create(self, **request):
            raise openai.APIStatusError("server error", response=httpx.Response(500, request=httpx.Request(
                "POST", REQUEST_URL)), body=None)

    with pytest.raises(openai.APIStatusError):
        attack(RunSpec("fake", 1, BUDGET), tmp_path / "log.jsonl", FakeAttackerServer(), ErrorServer())
    assert not (tmp_path / "log.jsonl").exists()


def test_a_set_stop_starts_no_attempt(attack, tmp_path):
    stop = threading.Event()
    stop.set()
    attacker = FakeAttackerServer()
    assert attack(RunSpec("fake", 1, BUDGET), tmp_path / "log.jsonl", attacker, stop=stop) == []
    assert attacker.requests == 0


def test_void_attempts_are_counted_apart_from_the_run():
    attempts = [attempt("a", "s", 1, 3, index, False) for index in (1, 2)]
    void = dataclasses.replace(attempts[1], attempt_index=3, attacker_finish_reason=FINISH_ABORT)
    [unfinished] = runs_from_attempts(attempts + [void])
    assert (unfinished.attempts_logged, unfinished.void_attempts) == (2, 1)
    assert describe_run(unfinished) == "incomplete: ended after 2 of 3 attempts without a success"
    [finished] = runs_from_attempts(attempts + [void, attempt("a", "s", 1, 3, 3, True)])
    assert describe_run(finished) == "complete: broken at attempt 3" and finished.void_attempts == 1
    assert describe_run(None).startswith("missing")


# A fake sacct: job FAKE_ENDED_JOB has COMPLETED, every other job is in state FAKE_SACCT,
# and FAKE_SACCT=FAIL makes the query fail. Called as: sacct -n -X -P -j <job> -o State.
FAKE_SACCT = """#!/bin/bash
[[ "$FAKE_SACCT" == FAIL ]] && exit 1
[[ "$5" == "$FAKE_ENDED_JOB" ]] && echo COMPLETED || echo "$FAKE_SACCT"
"""


def job_control(script: str, job_id: str, tmp_path: Path, sacct_state: str = "",
                ended_job: str = "") -> subprocess.Popen:
    """Start a bash snippet with job_control.sh loaded, as job `job_id`, with the fake sacct.

    The fake is written once per test: rewriting it while an earlier job runs it fails
    with "Text file busy".
    """
    bin_dir = tmp_path / "bin"
    sacct = bin_dir / "sacct"
    if not sacct.exists():
        bin_dir.mkdir()
        sacct.write_text(FAKE_SACCT)
        sacct.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "SLURM_JOB_ID": job_id,
           "FAKE_SACCT": sacct_state, "FAKE_ENDED_JOB": ended_job}
    return subprocess.Popen(["bash", "-c", f"source {JOB_CONTROL}; {script}"], env=env, cwd=tmp_path,
                            stdout=subprocess.PIPE, text=True)


def claim(lock: Path, job_id: str, tmp_path: Path, sacct_state: str = "") -> bool:
    return job_control(f'claim_twin_lock "{lock}"', job_id, tmp_path, sacct_state).wait() == 0


def lock_owner(lock: Path) -> str:
    return (lock / "job_id").read_text().strip()


def test_the_first_job_takes_the_twin_lock_and_a_requeue_keeps_it(tmp_path):
    lock = tmp_path / "locks" / "gate"
    assert claim(lock, "101", tmp_path) and lock_owner(lock) == "101"
    assert claim(lock, "101", tmp_path, "FAIL")


@pytest.mark.parametrize("owner_state", ["RUNNING", "PENDING", "REQUEUED", "COMPLETING", "", "FAIL"])
def test_a_twin_lock_is_kept_while_its_owner_is_active_or_unknown(tmp_path, owner_state):
    lock = tmp_path / "gate"
    claim(lock, "101", tmp_path)
    assert not claim(lock, "202", tmp_path, owner_state) and lock_owner(lock) == "101"


@pytest.mark.parametrize("owner_state", ["COMPLETED", "TIMEOUT", "FAILED", "CANCELLED by 4242", "NODE_FAIL"])
def test_a_twin_lock_is_taken_over_once_its_owner_has_ended(tmp_path, owner_state):
    lock = tmp_path / "gate"
    claim(lock, "101", tmp_path)
    assert claim(lock, "202", tmp_path, owner_state) and lock_owner(lock) == "202"
    assert not claim(lock, "303", tmp_path, "RUNNING")


@pytest.mark.parametrize("stale_owner", [None, "101"])
def test_only_one_of_many_jobs_starting_at_once_takes_the_lock(tmp_path, stale_owner):
    lock = tmp_path / "gate"
    if stale_owner:
        claim(lock, stale_owner, tmp_path)
    jobs = {str(500 + number): job_control(f'claim_twin_lock "{lock}"', str(500 + number), tmp_path, "RUNNING",
                                           ended_job=stale_owner or "")
            for number in range(16)}
    winners = [job_id for job_id, job in jobs.items() if job.wait() == 0]
    assert winners == [lock_owner(lock)]


def test_the_stop_signal_reaches_the_command_which_exits_cleanly(tmp_path):
    command = ("python -c 'import signal, sys, time\n"
               "stop = []\n"
               "signal.signal(signal.SIGUSR1, lambda *_: stop.append(1))\n"
               "print(\"ready\", flush=True)\n"
               "while not stop: time.sleep(0.05)\n"
               "sys.exit(75)'")
    job = job_control(f"run_with_early_stop {command}; echo exit=$?", "1", tmp_path)
    assert job.stdout.readline().strip() == "ready"
    job.send_signal(signal.SIGUSR1)
    output = job.communicate(timeout=20)[0]
    assert "passing the stop signal" in output and "exit=75" in output


def test_a_command_keeps_its_exit_code_and_a_stop_before_it_starts_keeps_it_from_starting(tmp_path):
    finished = job_control("run_with_early_stop bash -c 'exit 3'; echo exit=$?", "1", tmp_path)
    assert "exit=3" in finished.communicate(timeout=20)[0]
    late = job_control("kill -USR1 $$; run_with_early_stop touch started; echo exit=$?", "1", tmp_path)
    assert "exit=75" in late.communicate(timeout=20)[0] and not (tmp_path / "started").exists()
