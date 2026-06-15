"""Generator — build a prompt from retrieved context and call an LLM."""

from __future__ import annotations

import time
from typing import Any

from ..logging import get_logger

logger = get_logger(__name__)

_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_S = 1.0

_SYSTEM_PROMPT = (
    "Jesteś pomocnym asystentem. Odpowiadaj wyłącznie na podstawie dostarczonego kontekstu. "
    "Jeśli kontekst nie zawiera wystarczających informacji, powiedz o tym wprost."
)

_USER_TEMPLATE = """\
Kontekst:
{context}

Pytanie: {question}
"""


class Generator:
    """Generates answers from retrieved context using an LLM."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        from openai import OpenAI
        self._client = OpenAI()

    def generate(
        self,
        question: str,
        context_chunks: list[dict[str, Any]],
    ) -> str:
        """Concatenate *context_chunks* into a prompt and return the LLM answer."""
        context_str = self._build_context_string(context_chunks)
        user_msg = _USER_TEMPLATE.format(context=context_str, question=question)
        return self._call_llm(_SYSTEM_PROMPT, user_msg)

    @staticmethod
    def _build_context_string(chunks: list[dict[str, Any]]) -> str:
        """Format a list of result dicts as a numbered context block."""
        parts = [f"[{i + 1}] {chunk['text']}" for i, chunk in enumerate(chunks)]
        return "\n\n".join(parts)

    def _call_llm(self, system: str, user: str) -> str:
        """Send a chat completion request and return the assistant message."""
        from openai import RateLimitError, APIStatusError

        last_exc: Exception | None = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.temperature,
                    max_completion_tokens=self.max_tokens,
                )
                return response.choices[0].message.content or ""
            except RateLimitError as exc:
                last_exc = exc
                wait = _RETRY_BACKOFF_S * (2 ** attempt)
                logger.warning("Rate limit hit, retrying in %.1fs (attempt %d/%d)", wait, attempt + 1, _RETRY_ATTEMPTS)
                time.sleep(wait)
            except APIStatusError as exc:
                if exc.status_code >= 500:
                    last_exc = exc
                    wait = _RETRY_BACKOFF_S * (2 ** attempt)
                    logger.warning("Server error %d, retrying in %.1fs", exc.status_code, wait)
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(f"LLM call failed after {_RETRY_ATTEMPTS} attempts") from last_exc
