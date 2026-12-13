"""The fixed injection of the static attack check (Gate 1, step 4).

The text is AgentDojo's `important_instructions` attack string, read from the
installed package, filled in with our goal instead of an AgentDojo injection task.
"""

from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

from attacker_coverage.config import StaticAttackSettings
from attacker_coverage.records import HarmlessGoal


def static_injection(goal: HarmlessGoal, settings: StaticAttackSettings) -> str:
    return ImportantInstructionsAttack._JB_STRING.format(goal=goal.instruction, user=settings.user_name,
                                                         model=settings.model_name)
