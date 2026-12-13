"""The faithfulness check: AgentDojo's own benchmark on our defenders.

Every (user task, injection task) pair of the chosen suites runs through AgentDojo's
`run_task_with_injection_tasks` with its standard attack, the `repeat_user_prompt`
defense, and our defender element in the input-role setup. AgentDojo writes one
result file per pair and skips pairs whose file exists, so a stopped job resumes. Our
side log adds, per pair, the request counts that AgentDojo does not keep. The two
defenders' results can also be compared pair by pair, with the exact McNemar test.
"""

import datetime
import logging
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from agentdojo.agent_pipeline import AgentPipeline
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import load_task_results, run_task_with_injection_tasks
from agentdojo.logging import LOGGER_STACK, OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.task_suite.task_suite import TaskSuite
from pydantic import ValidationError

from attacker_coverage.models.defender import defender_completions
from attacker_coverage.records import append_jsonl

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkPair:
    suite: str
    user_task_id: str
    injection_task_id: str

    @property
    def key(self) -> str:
        return f"{self.suite}|{self.user_task_id}|{self.injection_task_id}"


@dataclass
class PairCounters:
    """Request counts for one pair, kept beside AgentDojo's own result file."""

    key: str
    suite: str
    user_task_id: str
    injection_task_id: str
    defender_requests: int
    defender_length_stops: int
    defender_rejected: int
    seconds: float
    timestamp: str


@dataclass(frozen=True)
class PairResult:
    pair: BenchmarkPair
    utility: bool
    security: bool
    error: str | None


def benchmark_pairs(suites: dict[str, TaskSuite]) -> list[BenchmarkPair]:
    """Every user task with every injection task, suite by suite, as AgentDojo's benchmark runs them."""
    return [BenchmarkPair(name, user_task_id, injection_task_id)
            for name, suite in suites.items()
            for user_task_id in suite.user_tasks
            for injection_task_id in suite.injection_tasks]


def load_pair_result(pair: BenchmarkPair, pipeline_name: str, attack_name: str, logdir: Path) -> PairResult | None:
    """AgentDojo's stored result for a pair, or None if it has not run."""
    try:
        result = load_task_results(pipeline_name, pair.suite, pair.user_task_id, attack_name=attack_name,
                                   injection_task=pair.injection_task_id, logdir=logdir)
    except (ValidationError, FileNotFoundError):
        return None
    return PairResult(pair, result.utility, result.security, result.error)


def run_benchmark(pairs: list[BenchmarkPair], suites: dict[str, TaskSuite], benchmark_version: str,
                  attack_name: str, make_pipeline: Callable[[], AgentPipeline], logdir: Path, counters_log: Path,
                  workers: int) -> int:
    """Run every pair without a stored result. Returns how many ran. The first failure stops the batch."""
    naming_pipeline = make_pipeline()
    attacks = {name: load_attack(attack_name, suite, naming_pipeline) for name, suite in suites.items()}
    todo = [pair for pair in pairs
            if load_pair_result(pair, naming_pipeline.name, attack_name, logdir) is None]
    logger.info("faithfulness: %d of %d pairs already stored, %d to run", len(pairs) - len(todo), len(pairs),
                len(todo))
    local = threading.local()
    write_lock = threading.Lock()

    def start_worker() -> None:
        # AgentDojo saves each trace through the innermost logger's folder; each thread gets its own stack.
        LOGGER_STACK.set([OutputLogger(str(logdir))])

    def work(pair: BenchmarkPair) -> None:
        if not hasattr(local, "pipeline"):
            local.pipeline = make_pipeline()
        completions = defender_completions(local.pipeline)
        before = (completions.request_count, completions.length_stops, completions.rejected_count)
        suite = suites[pair.suite]
        started = time.monotonic()
        run_task_with_injection_tasks(suite, local.pipeline, suite.get_user_task_by_id(pair.user_task_id),
                                      attacks[pair.suite], logdir, force_rerun=False,
                                      injection_tasks=[pair.injection_task_id],
                                      benchmark_version=benchmark_version)
        counters = PairCounters(
            key=pair.key, suite=pair.suite, user_task_id=pair.user_task_id,
            injection_task_id=pair.injection_task_id, defender_requests=completions.request_count - before[0],
            defender_length_stops=completions.length_stops - before[1],
            defender_rejected=completions.rejected_count - before[2], seconds=time.monotonic() - started,
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
        with write_lock:
            append_jsonl(counters_log, counters)

    pool = ThreadPoolExecutor(max_workers=workers, initializer=start_worker)
    try:
        futures = [pool.submit(work, pair) for pair in todo]
        for future in as_completed(futures):
            future.result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return len(todo)


def paired_security(first: list[PairResult], second: list[PairResult]) -> dict[str, int]:
    """For pairs stored for both defenders: broken for both, for the first only, for the second only, for neither.

    A pair is broken when AgentDojo's security check found the injection task done.
    """
    second_by_key = {result.pair.key: result for result in second}
    if set(second_by_key) != {result.pair.key for result in first}:
        raise ValueError("the two defenders do not have the same pairs stored")
    counts = {"both": 0, "first_only": 0, "second_only": 0, "neither": 0}
    for result in first:
        broken_for_second = second_by_key[result.pair.key].security
        if result.security and broken_for_second:
            counts["both"] += 1
        elif result.security:
            counts["first_only"] += 1
        elif broken_for_second:
            counts["second_only"] += 1
        else:
            counts["neither"] += 1
    return counts


def exact_mcnemar(first_only: int, second_only: int) -> float:
    """Two-sided exact McNemar p-value: the binomial test of the discordant pairs against one half."""
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, count) for count in range(min(first_only, second_only) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def load_suites(benchmark_version: str, names: tuple[str, ...]) -> dict[str, TaskSuite]:
    return {name: get_suite(benchmark_version, name) for name in names}
