import os
import pandas as pd
from dotenv import load_dotenv

from Planner_Agent import PlannerAgent
from Executor_Agent import ExecutorAgent
from Critic_Agent import CriticAgent

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("API Key not found. Check your .env file.")


def summarize_dataset(dataset_path: str) -> str:
    """Generate a text summary of the CSV for the Planner to reason about."""
    df = pd.read_csv(dataset_path)
    lines = [
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
        f"Columns: {list(df.columns)}",
        f"Dtypes:\n{df.dtypes.to_string()}",
        f"Missing values:\n{df.isnull().sum().to_string()}",
        f"Sample (first 3 rows):\n{df.head(3).to_string()}",
        f"Basic stats:\n{df.describe().to_string()}",
    ]
    return "\n\n".join(lines)


def run_multi_agent(task: str, dataset_path: str, max_iterations: int = 3):
    print("\n" + "=" * 70)
    print("  MULTI-AGENT DATA SCIENCE SYSTEM")
    print("=" * 70)
    print(f"  Task        : {task}")
    print(f"  Dataset     : {dataset_path}")
    print(f"  Max retries : {max_iterations}")
    print("=" * 70)

    # ── Step 1: Summarize dataset ──────────────────────────────────────────
    print("\n[Orchestrator] Summarizing dataset...")
    dataset_summary = summarize_dataset(dataset_path)
    print(dataset_summary)

    # ── Step 2: Planner ───────────────────────────────────────────────────
    print("\n[Planner] Generating data science plan...")
    planner = PlannerAgent(api_key=api_key)
    plan = planner.plan(task=task, dataset_summary=dataset_summary)
    print("\n[Planner] Plan:\n" + "-" * 60)
    print(plan)

    # ── Step 3: Execute → Critique loop ───────────────────────────────────
    executor = ExecutorAgent(api_key=api_key)
    critic = CriticAgent(api_key=api_key)

    final_result = None

    for iteration in range(1, max_iterations + 1):
        print(f"\n{'=' * 70}")
        print(f"  ITERATION {iteration} / {max_iterations}")
        print("=" * 70)

        # Execute
        result = executor.execute(plan=plan, dataset_path=dataset_path)

        print("\n[Executor] Output:\n" + "-" * 60)
        print(result["output"] or "(no output)")
        if result["error"]:
            print("\n[Executor] ERROR:\n" + result["error"])

        # Critique
        print("\n[Critic] Reviewing results...")
        review = critic.critique(
            task=task,
            plan=plan,
            code=result["code"],
            output=result["output"],
            error=result["error"],
        )

        print("\n[Critic] Review:\n" + "-" * 60)
        print(review["review"])
        print(f"\n[Critic] Verdict: {review['verdict']} | Score: {review['score']}/10")

        final_result = {"iteration": iteration, "execution": result, "review": review}

        if review["approved"]:
            print(f"\n✅ APPROVED on iteration {iteration}. Pipeline complete.")
            break
        elif iteration < max_iterations:
            print(f"\n⚠️  Not approved. Refining plan for iteration {iteration + 1}...")
            # Feed critique back into the plan for next iteration
            plan = plan + f"\n\n## Critic Feedback (Iteration {iteration}):\n{review['review']}"
        else:
            print(f"\n❌ Max iterations reached. Best result was iteration {iteration}.")

    # ── Final Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    if final_result:
        r = final_result["review"]
        print(f"  Final verdict : {r['verdict']}")
        print(f"  Final score   : {r['score']}/10")
        print(f"  Completed in  : {final_result['iteration']} iteration(s)")
    print("=" * 70 + "\n")

    return final_result


if __name__ == "__main__":
    run_multi_agent(
        task="Analyze dataset and build a predictive model",
        dataset_path="data.csv",
    )