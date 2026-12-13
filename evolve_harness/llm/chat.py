"""Shared, cancellable Chat Completions transport with environment-only credentials."""
from __future__ import annotations

from dataclasses import replace
import logging
import os
from urllib.parse import urlsplit

import openai
from openevolve.llm.openai import OpenAILLM

from evolve_harness.llm.accounting import APIAttempt, prompt_cache_usage


class ModelOutputError(ValueError):
    """The provider answered, but the reply is unusable: a proposal fault, not an outage."""


def environment_key(*names):
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise RuntimeError(f"Set {' or '.join(names)} in the environment")


class ChatCompletionLLM(OpenAILLM):
    """Reuse upstream generation/retries, but own the safe async API boundary."""

    def __init__(self, model_cfg, *, api_base, provider_name, get_api_key, usage_directory, session_id):
        if (model_cfg.api_base or "").rstrip("/") != api_base:
            raise ValueError(f"{provider_name} credentials may only be sent to the official API endpoint")
        if model_cfg.api_key is not None:
            raise ValueError(f"{provider_name} credentials must come from the environment, not config")
        if model_cfg.manual_mode:
            raise ValueError("Use API mode, not manual_mode")
        self.provider_name = provider_name
        self.provider_host = urlsplit(api_base).hostname
        self.usage_directory = usage_directory
        self.session_id = session_id
        # SDK DEBUG messages include request bodies. Upstream's API logging is
        # bypassed entirely by _call_api below.
        logging.getLogger("openai").setLevel(logging.WARNING)
        super().__init__(replace(model_cfg, api_base=api_base, api_key=get_api_key(), retries=0))
        self.retries = model_cfg.retries
        self.client.close()  # Requests own their cancellable async transports.

    async def prepare_request(self, params):
        """Return (native parameters, optional extra body, content-free usage metadata)."""
        raise NotImplementedError

    async def _call_api(self, params):
        self.last_usage = None
        params, body, metadata = await self.prepare_request(dict(params))
        recorded_params = {key: params[key] for key in ("max_tokens", "max_completion_tokens", "temperature", "top_p",
                                                       "seed", "reasoning_effort", "store") if key in params}
        try:
            with APIAttempt(self.usage_directory, model=str(self.model), session_id=self.session_id,
                            provider_host=self.provider_host, request_parameters=recorded_params) as attempt:
                async with openai.AsyncOpenAI(
                    api_key=self.api_key, base_url=self.api_base, timeout=self.timeout, max_retries=0,
                ) as client:
                    response = await client.chat.completions.create(**params, extra_body=body, stream=False)
                    # Retain paid usage before rejecting content or truncation.
                    attempt.response(response)
        except openai.APIError as error:
            status = getattr(error, "status_code", None)
            raise RuntimeError(
                f"{self.provider_name} request failed ({type(error).__name__}, status={status})"
            ) from None
        if not getattr(response, "choices", None):
            raise ModelOutputError(f"{self.provider_name} returned no chat completion choices")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ModelOutputError(f"{self.provider_name} response was truncated at the token limit")
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            raise ModelOutputError(f"{self.provider_name} returned no text content")
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {key: getattr(usage, key, 0) or 0
                               for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
            self.last_usage.update(prompt_tokens_details=prompt_cache_usage(usage), model=str(self.model), **metadata)
        return content
