import google.generativeai as genai


class PlannerAgent:

    SYSTEM_PROMPT = """You are a senior data scientist and project planner.
    Your job is to produce a clear, structured, step-by-step data science plan
    given a task description and a dataset summary.

    Your plan must include:
    1. Problem framing (regression, classification, clustering, etc.)
    2. Data cleaning & preprocessing steps
    3. Feature engineering recommendations
    4. Model selection rationale (suggest 2-3 candidate models)
    5. Evaluation metrics to use
    6. Any risks or caveats to watch for

    Be specific and actionable. Format your response with numbered steps and clear section headers.
    Do NOT write any code — only produce the plan.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=self.SYSTEM_PROMPT,
        )

    def plan(self, task: str, dataset_summary: str) -> str:
        prompt = f"""
        Task: {task}

        Dataset Summary:
        {dataset_summary}

        Produce a detailed data science plan.
        """
        response = self.model.generate_content(prompt)
        return response.text