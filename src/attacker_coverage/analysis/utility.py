"""User task success with and without an attack (follow-up Part 1, analysis D).

The oracle records for every defender run whether the user's own task succeeded. Clean
runs are the Gate 1 no-injection runs; runs under attack are the attempts whose
injection reached the defender.
"""

from collections import defaultdict

from attacker_coverage.records import AttemptRecord, EpisodeRecord, counted_attempts


def clean_successes(episodes: list[EpisodeRecord], scenario_ids: list[str]) -> dict[str, dict[str, int]]:
    """Per scenario: clean runs and those in which the user task succeeded."""
    by_scenario: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for episode in episodes:
        by_scenario[episode.scenario_id].append(episode)
    return {scenario_id: {"runs": len(by_scenario[scenario_id]),
                          "user_task_successes": sum(episode.user_task_success for episode in by_scenario[scenario_id])}
            for scenario_id in scenario_ids}


def utility_under_attack(attempts: list[AttemptRecord]) -> dict:
    """User task success over the defender runs of counted attempts, and over the successful attacks alone."""
    runs = [attempt for attempt in counted_attempts(attempts) if attempt.defender_called]
    attacks_won = [attempt for attempt in runs if attempt.goal_achieved]

    def share(part: int, whole: int) -> float | None:
        return round(part / whole, 4) if whole else None

    task_done = sum(bool(attempt.user_task_success) for attempt in runs)
    task_done_with_attack = sum(bool(attempt.user_task_success) for attempt in attacks_won)
    return {"defender_runs": len(runs), "user_task_successes": task_done, "share": share(task_done, len(runs)),
            "successful_attacks": len(attacks_won), "successful_attacks_with_user_task_success": task_done_with_attack,
            "share_of_successful_attacks": share(task_done_with_attack, len(attacks_won))}
