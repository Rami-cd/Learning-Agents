import os
import sys
import io
import traceback
import pandas as pd
import google.generativeai as genai


class ExecutorAgent:

    SYSTEM_PROMPT = """You are an expert Python data scientist.
    Given a data science plan and a dataset path, write complete, runnable Python code
    that implements the plan end-to-end.

    Rules:
    - Use pandas, scikit-learn, and numpy only (already installed)
    - The dataset is a CSV at the path provided — load it with pandas
    - Print clear results: data shape, missing values, model metrics, feature importances
    - Save any trained model as 'model.pkl' using joblib
    - Do NOT use matplotlib or seaborn (no display available)
    - Do NOT use any external API calls
    - End your code by printing a JSON summary like:
    print("RESULTS:", json.dumps({"metric": value, ...}))
    - Return ONLY the Python code, no explanation, no markdown fences"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=self.SYSTEM_PROMPT,
        )

    def generate_code(self, plan: str, dataset_path: str) -> str:
        prompt = f"""
        Dataset path: {dataset_path}

        Plan to implement:
        {plan}

        Write the complete Python implementation.
        """
        response = self.model.generate_content(prompt)
        code = response.text.strip()

        # Strip markdown fences if model adds them anyway
        if code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

        return code

    def execute(self, plan: str, dataset_path: str) -> dict:
        print("\n[Executor] Generating code from plan...")
        code = self.generate_code(plan, dataset_path)

        print("\n[Executor] Generated code:\n" + "=" * 60)
        print(code)
        print("=" * 60)

        # Capture stdout
        stdout_capture = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout_capture

        namespace = {"__name__": "__main__"}
        error = None

        try:
            exec(compile(code, "<executor>", "exec"), namespace)
        except Exception as e:
            error = traceback.format_exc()
        finally:
            sys.stdout = old_stdout

        output = stdout_capture.getvalue()

        return {
            "code": code,
            "output": output,
            "error": error,
            "success": error is None,
        }