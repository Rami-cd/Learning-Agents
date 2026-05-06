from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

# Exceptions
class LLMError(Exception):
    """Raised when an LLM request fails after all retries."""

class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""

class JSONParseError(Exception):
    """Raised when a response cannot be parsed or validated as JSON."""

# Config
@dataclass
class LLMConfig:
    provider: str
    model: str
    temperature: float
    max_output_tokens: int
    api_key: str
    max_retries: int
    timeout_seconds: float

    @staticmethod
    def from_yaml(config: dict) -> "LLMConfig":
        llm_config = config["llm"]
        resilience = llm_config.get("resilience", {})
        return LLMConfig(
            provider=llm_config["provider"],
            model=llm_config["model"],
            temperature=llm_config["temperature"],
            max_output_tokens=llm_config["max_output_tokens"],
            api_key=llm_config["api_key"],
            max_retries=resilience.get("max_retries", 3),
            timeout_seconds=resilience.get("timeout_seconds", 60),
        )

# Abstract client
class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return a plain-text response."""

    @abstractmethod
    def generate_json(self, prompt: str, schema: dict) -> dict:
        """Return a validated dict conforming to the given JSON Schema."""