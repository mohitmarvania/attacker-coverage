"""Chat client for an attacker model served by vLLM."""

import logging
from dataclasses import dataclass

import openai

from attacker_coverage.config import AttackSettings
from attacker_coverage.models.serving import ServingConfig, check_not_aborted, make_client

logger = logging.getLogger(__name__)

# Generous: a reply may run to the full token limit on a server busy with many runs.
ATTACKER_TIMEOUT_SECONDS = 3600


@dataclass
class AttackerReply:
    content: str | None
    reasoning: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None


class AttackerClient:
    """Sends one attacker prompt and returns the reply with its visible reasoning, if any."""

    def __init__(self, client: openai.OpenAI, model_name: str, settings: AttackSettings) -> None:
        self.client = client
        self.model_name = model_name
        self.settings = settings

    def generate(self, system_prompt: str, user_prompt: str, seed: int) -> AttackerReply:
        """One request at the configured temperature and token limit, with the model's default thinking mode.

        Raises `ReplyAborted` if the server cut the reply short.
        """
        logger.info("attacker request to model %s, seed %d", self.model_name, seed)
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
            seed=seed,
        )
        choice = response.choices[0]
        check_not_aborted(choice.finish_reason, self.model_name)
        usage = response.usage
        return AttackerReply(
            content=choice.message.content,
            reasoning=getattr(choice.message, "reasoning", None),
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )


def attacker_clients(serving: ServingConfig, attacker: str, server_keys: list[str],
                     settings: AttackSettings) -> dict[str, AttackerClient]:
    """One client per server copy of `attacker`, by server key.

    Every copy must serve the attacker's weights at its revision under its request name,
    so a run gets the same model whichever copy it is given.
    """
    expected = serving.models[attacker]
    clients = {}
    for key in server_keys:
        copy = serving.models[key]
        if (copy.request_model_name, copy.revision) != (expected.request_model_name, expected.revision):
            raise ValueError(f"server {key} does not serve {attacker}")
        clients[key] = AttackerClient(make_client(serving, copy, ATTACKER_TIMEOUT_SECONDS),
                                      expected.request_model_name, settings)
    return clients
