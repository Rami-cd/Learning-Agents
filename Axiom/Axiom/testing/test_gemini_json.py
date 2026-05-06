import os
from utils.config_loader import load_llm_config
from llm.gemini import GeminiClient

def test_generate_json():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "your_real_key_here":
        print("Skipping Gemini JSON test: set GEMINI_API_KEY to a valid Gemini API key.")
        return

    config = load_llm_config("config.yaml")
    client = GeminiClient(config)

    schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string"},
            "priority": {"type": "integer"},
        },
        "required": ["task", "priority"]
    }

    prompt = "Return a JSON with task and priority (integer)."

    result = client.generate_json(prompt, schema)
    print("JSON result:", result)