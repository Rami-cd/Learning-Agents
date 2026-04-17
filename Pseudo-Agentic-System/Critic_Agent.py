import google.generativeai as genai


class CriticAgent:

    SYSTEM_PROMPT = """You are a critical data science reviewer with high standards.
    You receive: the original task, the plan, the generated code, and its execution output.

    Your job:
    1. Determine if the execution was SUCCESSFUL and meaningful
    2. Evaluate whether the code correctly implemented the plan
    3. Assess the quality of results (are metrics reasonable? any data leakage? correct split?)
    4. Flag any issues: bugs, poor practices, missing steps, suspicious results

    Respond in this exact structure:

    VERDICT: [APPROVED / NEEDS_REVISION / FAILED]

    SCORE: [1-10]

    STRENGTHS:
    - <bullet points>

    ISSUES:
    - <bullet points, or "None" if approved>

    RECOMMENDATIONS:
    - <specific improvements for next iteration, or "None" if approved>

    Be honest and technically rigorous. Don't sugarcoat problems."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=self.SYSTEM_PROMPT,
        )

    def critique(self, task: str, plan: str, code: str, output: str, error: str | None) -> dict:
        error_section = f"\nExecution Error:\n{error}" if error else "\nNo execution errors."

        prompt = f"""
        Original Task: {task}

        Plan:
        {plan}

        Generated Code:
        {code}

        Execution Output:
        {output}
        {error_section}

        Provide your critique.
        """
        response = self.model.generate_content(prompt)
        review_text = response.text

        # Parse verdict
        verdict = "UNKNOWN"
        score = 0
        for line in review_text.split("\n"):
            if line.startswith("VERDICT:"):
                verdict = line.replace("VERDICT:", "").strip()
            if line.startswith("SCORE:"):
                try:
                    score = int(line.replace("SCORE:", "").strip())
                except ValueError:
                    score = 0

        return {
            "verdict": verdict,
            "score": score,
            "review": review_text,
            "approved": "APPROVED" in verdict,
        }