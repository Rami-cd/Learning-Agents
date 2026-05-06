import os
from utils.config_loader import load_llm_config
from llm.gemini import GeminiClient

def test_generate_text():
    config = load_llm_config("config.yaml")
    client = GeminiClient(config)

    response = client.generate("Say hello in one sentence.")
    print("Response:", response)