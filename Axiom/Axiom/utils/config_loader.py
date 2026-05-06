from __future__ import annotations
import os
import re
import yaml
from dotenv import load_dotenv
from llm.base import LLMConfig

load_dotenv()

def load_config(path: str = "../config.yaml") -> dict:
    with open(path, "r") as f:
        raw = f.read()

    def _expand(match: re.Match) -> str:
        var = match.group(1)
        value = os.environ.get(var)
        if value is None:
            raise EnvironmentError(f"Environment variable '{var}' is not set.")
        return value

    expanded = re.sub(r"\$\{(\w+)\}", _expand, raw)
    return yaml.safe_load(expanded)


def load_llm_config(path: str = "config.yaml") -> LLMConfig:
    cfg = load_config(path)
    return LLMConfig.from_yaml(cfg)