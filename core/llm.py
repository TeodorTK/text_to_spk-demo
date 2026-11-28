"""
Thin provider layer over the LLM APIs.

Two providers are implemented behind one small interface:

    provider.text(system_blocks, user_prompt, max_tokens, effort) -> str
    provider.json(system_blocks, user_prompt, schema, max_tokens)  -> dict

`system_blocks` is a list of (text, cacheable) pairs. The source document is
passed as a cacheable system block, which means that on Anthropic the whole
document is written to the prompt cache once and then re-read cheaply by every
section call - which is exactly the access pattern of this application.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised for every provider-level failure, with a user-readable message."""


@dataclass
class SystemBlock:
    text: str
    cacheable: bool = False


def _extract_json(raw: str) -> dict:
    """Parse JSON that may be wrapped in prose or a fenced code block."""
    raw = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError(
        "The model returned a plan that could not be parsed as JSON. "
        "Try again, or switch to a different model."
    )


# --------------------------------------------------------------------------- #
#  Anthropic (Claude)
# --------------------------------------------------------------------------- #
class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The `anthropic` package is not installed. Run: pip install -r requirements.txt") from exc

        self._anthropic = anthropic
        key = (api_key or config.ANTHROPIC_API_KEY).strip()
        if not key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Put it in your .env file, or paste it in the sidebar."
            )
        # A long, generous timeout: one section can take a couple of minutes.
        self.client = anthropic.Anthropic(api_key=key, timeout=900.0, max_retries=3)
        self.model = (model or config.ANTHROPIC_MODEL).strip()
        # Server-side refusal fallback: enabled by default, disabled automatically
        # if this account/SDK does not know the beta flag.
        self._use_fallback = config.ENABLE_SERVER_SIDE_FALLBACK

    # -- helpers ------------------------------------------------------------
    def _system(self, blocks: list[SystemBlock]) -> list[dict]:
        out: list[dict] = []
        for b in blocks:
            block: dict = {"type": "text", "text": b.text}
            if b.cacheable:
                block["cache_control"] = {"type": "ephemeral"}
            out.append(block)
        return out

    @staticmethod
    def _text_of(message) -> str:
        parts = [b.text for b in message.content if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip()

    def _check_refusal(self, message) -> None:
        if getattr(message, "stop_reason", None) == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError(
                "The model declined to process this document"
                + (f" (category: {category})" if category else "")
                + ". Try a different excerpt or another provider."
            )
        if getattr(message, "stop_reason", None) == "max_tokens":
            logger.warning("Response hit max_tokens and may be truncated.")

    def _request(self, *, streaming: bool, **kwargs):
        """Issue the request, with the refusal-fallback beta when available."""
        if self._use_fallback:
            try:
                beta_kwargs = dict(
                    kwargs,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
                if streaming:
                    with self.client.beta.messages.stream(**beta_kwargs) as stream:
                        return stream.get_final_message()
                return self.client.beta.messages.create(**beta_kwargs)
            except (TypeError, self._anthropic.BadRequestError, self._anthropic.NotFoundError) as exc:
                logger.info("Server-side fallback unavailable (%s); continuing without it.", exc)
                self._use_fallback = False

        if streaming:
            with self.client.messages.stream(**kwargs) as stream:
                return stream.get_final_message()
        return self.client.messages.create(**kwargs)

    def _call(self, *, system, user, max_tokens, effort, output_format=None, streaming=True):
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        }
        if output_format is not None:
            kwargs["output_config"]["format"] = output_format
        try:
            message = self._request(streaming=streaming, **kwargs)
        except self._anthropic.AuthenticationError as exc:
            raise LLMError("Invalid ANTHROPIC_API_KEY.") from exc
        except self._anthropic.RateLimitError as exc:
            raise LLMError("Rate limited by the Anthropic API. Wait a moment and try again.") from exc
        except self._anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc
        except self._anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        self._check_refusal(message)
        return message

    # -- public interface ---------------------------------------------------
    def text(self, system_blocks: list[SystemBlock], user: str, *, max_tokens: int = 32000, effort: str = "high") -> str:
        message = self._call(
            system=self._system(system_blocks),
            user=user,
            max_tokens=max_tokens,
            effort=effort,
            streaming=True,  # required for large max_tokens
        )
        return self._text_of(message)

    def json(self, system_blocks: list[SystemBlock], user: str, schema: dict, *, max_tokens: int = 16000) -> dict:
        message = self._call(
            system=self._system(system_blocks),
            user=user,
            max_tokens=max_tokens,
            effort="high",
            output_format={"type": "json_schema", "schema": schema},
            streaming=True,
        )
        return _extract_json(self._text_of(message))


# --------------------------------------------------------------------------- #
#  OpenAI
# --------------------------------------------------------------------------- #
class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The `openai` package is not installed. Run: pip install -r requirements.txt") from exc

        key = (api_key or config.OPENAI_API_KEY).strip()
        if not key:
            raise LLMError("OPENAI_API_KEY is not set. Put it in your .env file, or paste it in the sidebar.")
        self.client = OpenAI(api_key=key, timeout=900.0, max_retries=3)
        self.model = (model or config.OPENAI_MODEL).strip()

    def _messages(self, system_blocks: list[SystemBlock], user: str) -> list[dict]:
        system = "\n\n".join(b.text for b in system_blocks)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _call(self, messages: list[dict], max_tokens: int, response_format: dict | None = None) -> str:
        import openai

        kwargs: dict = {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens}
        if response_format:
            kwargs["response_format"] = response_format
        try:
            completion = self.client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise LLMError("Invalid OPENAI_API_KEY.") from exc
        except openai.RateLimitError as exc:
            raise LLMError("Rate limited by the OpenAI API. Wait a moment and try again.") from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"Could not reach the OpenAI API: {exc}") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"OpenAI API error {exc.status_code}: {exc}") from exc
        return (completion.choices[0].message.content or "").strip()

    def text(self, system_blocks: list[SystemBlock], user: str, *, max_tokens: int = 16000, effort: str = "high") -> str:
        return self._call(self._messages(system_blocks, user), max_tokens)

    def json(self, system_blocks: list[SystemBlock], user: str, schema: dict, *, max_tokens: int = 16000) -> dict:
        blocks = list(system_blocks) + [
            SystemBlock("Reply with a single JSON object and nothing else.")
        ]
        raw = self._call(
            self._messages(blocks, user),
            max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "study_guide_outline", "schema": schema, "strict": True},
            },
        )
        return _extract_json(raw)


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #
def get_provider(name: str | None = None, api_key: str | None = None, model: str | None = None):
    name = (name or config.LLM_PROVIDER).strip().lower()
    if name == "anthropic":
        return AnthropicProvider(api_key=api_key, model=model)
    if name == "openai":
        return OpenAIProvider(api_key=api_key, model=model)
    raise LLMError(f"Unknown LLM provider: {name!r} (expected 'anthropic' or 'openai').")
