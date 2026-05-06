import os
from utils.config_loader import load_config, load_llm_config

def test_load_config():
    os.environ["GEMINI_API_KEY"] = "test-key"

    cfg = load_config("config.yaml")
    print("Raw config:", cfg)

def test_load_llm_config():
    os.environ["GEMINI_API_KEY"] = "test-key"

    llm_cfg = load_llm_config("config.yaml")
    print("LLM Config:")
    print("Model:", llm_cfg.model)
    print("Temp:", llm_cfg.temperature)
    print("API Key:", llm_cfg.api_key)