"""Direct OpenAI Chat Completions; no OpenRouter routing or retention assumptions."""
from __future__ import annotations

from evolve_harness.llm.chat import ChatCompletionLLM, environment_key

API_BASE = "https://api.openai.com/v1"


class DirectOpenAILLM(ChatCompletionLLM):
    def __init__(self, model_cfg, *, usage_directory=None, session_id, omitted_parameters=()):
        self.omitted_parameters = omitted_parameters
        super().__init__(model_cfg, api_base=API_BASE, provider_name="OpenAI",
                         get_api_key=lambda: environment_key("OPENAI_API_KEY"),
                         usage_directory=usage_directory, session_id=session_id)

    async def prepare_request(self, params):
        for key in self.omitted_parameters:
            params.pop(key, None)
        requested = params.pop("max_tokens", params.pop("max_completion_tokens", self.max_tokens))
        if type(requested) is not int or requested < 1:
            raise ValueError("Output-token budget must be a positive integer")
        # OpenAI has no equivalent of OpenRouter's public per-endpoint output
        # cap discovery. Use the explicitly configured budget, never invent a cap.
        effective = min(requested, self.max_tokens)
        params["max_completion_tokens"] = effective
        params["store"] = False  # Not a ZDR guarantee; account/project retention still applies.
        return {key: value for key, value in params.items() if value is not None}, None, {
            "output_token_limit": effective,
        }
