"""Deterministic, picklable LLM stand-in for real worker tests; never billed."""
import asyncio
from functools import partial
import re

from evolve_harness.llm import config as llm_config
from evolve_harness.llm.openrouter import ModelOutputError

SPEC = "toy_problem.problem:PROBLEM"
INITIAL = 'def features(x):\n    terms = [x]\n    return [f"t{i}" for i in range(len(terms))], terms\n'
TERMS = ("x * x", "__import__('math').sin(2 * x)", "x ** 3", "__import__('math').cos(2 * x)", "abs(x)")


class OfflineLLM:
    """Initialization returns INITIAL; each proposal appends the next term to the parent."""
    def __init__(self, config, **kwargs):
        self.model = config.name

    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        if self.model == "offline-hang":
            await asyncio.sleep(60)
        if self.model == "offline-provider-down":
            raise RuntimeError("OpenRouter request failed (APIConnectionError, status=None)")
        if self.model == "offline-truncated":
            raise ModelOutputError("OpenRouter response was truncated at the token limit")
        text = messages[-1]["content"]
        if "Design the first" in text:
            return f"<design_rationale>Start from the raw input only.</design_rationale>\n```python\n{INITIAL}```"
        # Diff context lines carry a prefix, so only the Current Program matches.
        line = re.search(r"^    terms = \[.*\]$", text, re.MULTILINE)[0]
        index = line.count(",")
        new = line[:-1] + f", {TERMS[index]}]" if index < len(TERMS) else line
        return (f"<design_rationale>Add term {index + 1} as a hypothesis.</design_rationale>\n"
                f"<<<<<<< SEARCH\n{line}\n=======\n{new}\n>>>>>>> REPLACE")

    async def generate(self, prompt, **kwargs):
        return await self.generate_with_context(messages=[{"content": prompt}], **kwargs)


LEAGUE_SPEC = "league_problem.problem:PROBLEM"
LEAGUE_INITIAL = "PLAN = [0]\n\n\ndef move(history):\n    return PLAN[len(history) % len(PLAN)]\n"
PLAN_MOVES = (1, 1, 2, 0, 2, 1)


class OfflineLeagueLLM(OfflineLLM):
    """Initialization returns LEAGUE_INITIAL; each proposal extends the parent's move cycle."""
    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        text = messages[-1]["content"]
        if "Design the first" in text:
            return f"<design_rationale>Cycle through a fixed plan.</design_rationale>\n```python\n{LEAGUE_INITIAL}```"
        line = re.search(r"^PLAN = \[.*\]$", text, re.MULTILINE)[0]
        index = line.count(",")
        new = line[:-1] + f", {PLAN_MOVES[index]}]" if index < len(PLAN_MOVES) else line
        return (f"<design_rationale>Extend the cycle to {index + 2} moves.</design_rationale>\n"
                f"<<<<<<< SEARCH\n{line}\n=======\n{new}\n>>>>>>> REPLACE")


def offline_config(path=llm_config.DEFAULT_CONFIG, *, usage_directory=None, session_id=None, client=OfflineLLM):
    """The real profile loader, with each client factory replaced by an offline client."""
    config = llm_config.load_llm_config(path, usage_directory=usage_directory, session_id=session_id)
    for model in config.llm.models + config.llm.evaluator_models:
        model.init_client = partial(client, **model.init_client.keywords)
    return config
