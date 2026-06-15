"""LLM-as-a-Judge evaluation for retrieval and RAG end-to-end quality."""

from __future__ import annotations

import json
import statistics
import time
from typing import Any

from .prompts import RAG_JUDGE_PROMPT, RETRIEVAL_JUDGE_PROMPT, format_retrieval_prompt
from ..logging import get_logger

logger = get_logger(__name__)

_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_S = 2.0


class LLMJudge:
    """Calls an LLM to score individual retrieval chunks and full RAG answers.

    Parameters
    ----------
    model:       LLM model identifier (e.g. ``"gpt-5.4-mini"``).
    temperature: Sampling temperature; use ``0`` for reproducibility.
    max_tokens:  Maximum tokens in the judge response.
    repetitions: Number of independent judgments to average per evaluation.
    api_key:     OpenAI API key; falls back to the ``OPENAI_API_KEY`` env var.
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        temperature: float = 0.0,
        max_tokens: int = 256,
        repetitions: int = 3,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.repetitions = repetitions
        self._api_key = api_key
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key)

    def score_chunk(self, question: str, chunk: str) -> dict[str, Any]:
        """Score a single retrieved chunk on a 0-5 scale.

        Sends *repetitions* independent requests and takes the median score.

        Returns
        -------
        Dict with keys:
        - ``score``         – median int (0-5)
        - ``justification`` – justification from the median-score response
        - ``scores``        – list of raw ints from each repetition
        - ``raw_responses`` – list of raw LLM text responses
        """
        prompt = format_retrieval_prompt(question, chunk)
        scores: list[int] = []
        justifications: list[str] = []
        raw_responses: list[str] = []

        for _ in range(self.repetitions):
            raw = self._call_llm(prompt)
            raw_responses.append(raw)
            try:
                parsed = self._parse_json_response(raw)
                score = int(parsed.get("score", 0))
                score = max(0, min(5, score))
                scores.append(score)
                justifications.append(str(parsed.get("justification", "")))
            except Exception as exc:
                logger.warning("Failed to parse chunk score response: %s — %s", exc, raw[:200])
                scores.append(0)
                justifications.append("")

        median_score = int(statistics.median(scores))
        median_idx = next((i for i, s in enumerate(scores) if s == median_score), 0)

        return {
            "score": median_score,
            "justification": justifications[median_idx],
            "scores": scores,
            "raw_responses": raw_responses,
        }

    def score_rag_answer(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> dict[str, Any]:
        """Score a RAG answer on four criteria, each on a 1-5 scale.

        Returns
        -------
        Dict with keys: ``poprawnosc``, ``kompletnosc``,
        ``oparcie_na_kontekscie``, ``uzytecznosc``,
        ``uzasadnienie``, ``raw_responses``.
        """
        prompt = RAG_JUDGE_PROMPT.format(
            question=question, context=context, answer=answer
        )
        criteria = ("poprawnosc", "kompletnosc", "oparcie_na_kontekscie", "uzytecznosc")
        all_scores: dict[str, list[int]] = {c: [] for c in criteria}
        justifications: list[str] = []
        raw_responses: list[str] = []

        for _ in range(self.repetitions):
            raw = self._call_llm(prompt)
            raw_responses.append(raw)
            try:
                parsed = self._parse_json_response(raw)
                for c in criteria:
                    val = int(parsed.get(c, 1))
                    all_scores[c].append(max(1, min(5, val)))
                justifications.append(str(parsed.get("uzasadnienie", "")))
            except Exception as exc:
                logger.warning("Failed to parse RAG score response: %s — %s", exc, raw[:200])
                for c in criteria:
                    all_scores[c].append(1)
                justifications.append("")

        median_scores = {c: int(statistics.median(v)) for c, v in all_scores.items()}
        best_idx = 0

        return {
            **median_scores,
            "uzasadnienie": justifications[best_idx] if justifications else "",
            "raw_responses": raw_responses,
        }

    def _call_llm(self, prompt: str) -> str:
        """Send *prompt* to the configured LLM and return the text response.

        Retries up to *_RETRY_ATTEMPTS* times with exponential backoff on
        rate-limit (429) and transient server errors (5xx).
        """
        from openai import RateLimitError, APIStatusError

        last_exc: Exception | None = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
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

    @staticmethod
    def _parse_json_response(response: str) -> dict[str, Any]:
        """Extract and parse the JSON block from an LLM response."""
        try:
            return json.loads(response.strip())
        except json.JSONDecodeError:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(response[start:end])
            raise ValueError(f"Could not parse JSON from LLM response: {response!r}")
