from __future__ import annotations
import concurrent.futures
import logging
import time
from google import genai
from google.genai import types
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable
from llm.base import BaseLLMClient, JSONParseError, LLMConfig, LLMError, LLMTimeoutError
from utils import json_utils

logger = logging.getLogger(__name__)

class GeminiClient(BaseLLMClient):
    def __init__(self, config: LLMConfig) -> None:
        self._client = genai.Client(api_key=config.api_key)
        self._config = config

    def generate(self, prompt: str) -> str:
        gen_config = types.GenerateContentConfig(
        temperature=self._config.temperature,
        max_output_tokens=self._config.max_output_tokens,
        )
        response = self._call_with_retry(
            lambda: self._call_with_timeout(
                lambda: self._client.models.generate_content(
                    model=self._config.model,
                    contents=prompt,
                    config=gen_config,
                )
            )
        )
        text = getattr(response, "text", None)
        if not text:
            raise LLMError("Gemini returned an empty response.")
        return text

    def generate_json(self, prompt: str, schema: dict) -> dict:
        gen_config = types.GenerateContentConfig(
            temperature=self._config.temperature,
            max_output_tokens=self._config.max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = self._call_with_retry(
            lambda: self._call_with_timeout(
                lambda: self._client.models.generate_content(
                    model=self._config.model,
                    contents=prompt,
                    config=gen_config,
                )
            )
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise LLMError("Gemini returned an empty JSON response.")

        try:
            parsed = json_utils.safe_parse(raw)
        except JSONParseError as exc:
            raise LLMError(f"Failed to parse Gemini JSON response: {exc}") from exc

        is_valid, detail = json_utils.validate_against_schema(parsed, schema)
        if not is_valid:
            raise LLMError(f"JSON schema validation failed: {detail}")

        return parsed

    def _call_with_retry(self, request_fn):
        max_retries = self._config.max_retries
        for attempt in range(max_retries + 1):
            try:
                return request_fn()
            except (ResourceExhausted, ServiceUnavailable) as exc:
                if attempt >= max_retries:
                    raise LLMError(
                        f"Gemini request failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                delay = 2 ** attempt
                logger.warning(
                    "Gemini transient error (attempt %d/%d) — %s. Retrying in %ds...",
                    attempt + 1,
                    max_retries + 1,
                    exc,
                    delay,
                )
                time.sleep(delay)

    def _call_with_timeout(self, request_fn):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(request_fn)
            try:
                return future.result(timeout=self._config.timeout_seconds)
            except concurrent.futures.TimeoutError as exc:
                raise LLMTimeoutError(
                    f"Gemini request exceeded {self._config.timeout_seconds}s timeout."
                ) from exc