from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Artifact references
# ---------------------------------------------------------------------------

@dataclass
class DataSplitPaths:
    X_train: str
    X_test: str
    y_train: str
    y_test: str


# ---------------------------------------------------------------------------
# EDA layer (unchanged — already well-decomposed)
# ---------------------------------------------------------------------------

@dataclass
class EDAFacts:
    shape: tuple
    column_types: dict
    missing_values: dict
    missing_pct: dict
    duplicate_rows: int
    numeric_stats: dict
    categorical_columns: list
    numeric_columns: list
    class_distribution: dict
    numeric_correlations: dict
    target_type: str

@dataclass
class EDASignals:
    outlier_columns: list
    high_missing_columns: list
    low_variance_columns: list
    likely_id_columns: list
    class_imbalance_ratio: float
    high_correlation_pairs: list
    feature_quality: dict
    target_correlations: dict
    n_usable_features: int

@dataclass
class EDARecommendations:
    drop_columns: list
    handle_missing: dict
    encoding_strategy: dict
    scaling_needed: bool
    imbalance_strategy: str

@dataclass
class EDAReport:
    narrative: str

@dataclass
class EDAState:
    facts: EDAFacts
    signals: EDASignals
    recommendations: EDARecommendations
    report: EDAReport


# ---------------------------------------------------------------------------
# Agent output payloads
# (what happened + audit trail — NOT the artifact itself)
# ---------------------------------------------------------------------------

@dataclass
class CleaningData:
    columns_dropped: list
    missing_filled: dict
    duplicates_removed: int
    dtypes_fixed: dict
    rows_before: int
    rows_after: int

@dataclass
class ModelingData:
    model_type: str
    hyperparameters: dict
    feature_importances: dict
    training_shape: tuple
    target_type: str

@dataclass
class EvaluationData:
    metrics: dict
    confusion_matrix: list
    verdict: Literal["pass", "warn", "fail"]
    recommendations: list


# ---------------------------------------------------------------------------
# Artifact paths
# (one place for all on-disk references — agents read from here, write to here)
# ---------------------------------------------------------------------------

@dataclass
class ArtifactPaths:
    raw_path: str
    cleaned_path: str | None = None
    split: DataSplitPaths | None = None
    model_path: str | None = None
    report_path: str | None = None


# ---------------------------------------------------------------------------
# Orchestration layer
# ---------------------------------------------------------------------------

AgentName = Literal[
    "eda_agent",
    "cleaning_agent",
    "split_agent",
    "modeling_agent",
    "evaluation_agent",
    "report_agent",
]

StepStatus = Literal["pending", "running", "success", "skipped", "failed"]

@dataclass
class PlanStep:
    id: str
    agent: AgentName
    depends_on: list[str] = field(default_factory=list)
    status: StepStatus = "pending"
    skip_reason: str | None = None
    error: str | None = None

@dataclass
class SkipCondition:
    step_id: str
    expression: str
    operator: Literal["<", ">", "==", "!=", "<=", ">="]
    threshold: float | int | str

@dataclass
class FailurePolicy:
    retry_limit: int = 1
    on_failure: Literal["abort", "skip", "replan"] = "abort"


@dataclass
class AgentOutputs:
    eda: EDAState | None = None
    cleaning: CleaningData | None = None
    modeling: ModelingData | None = None
    evaluation: EvaluationData | None = None


# ---------------------------------------------------------------------------
# The envelope
# ---------------------------------------------------------------------------

@dataclass
class PipelineState:
    # --- inputs (set once by main.py) ---
    goal: str
    run_id: str
    artifacts: ArtifactPaths

    # --- agent outputs (None until that agent runs) ---
    state_version: int = 1
    agents: AgentOutputs = field(default_factory=AgentOutputs)

    # --- planner orchestration ---
    plan: list[PlanStep] = field(default_factory=list)
    skip_conditions: list[SkipCondition] = field(default_factory=list)
    failure_policies: dict[str, FailurePolicy] = field(default_factory=dict)
    completed: list[str] = field(default_factory=list)
    current: str = ""
    error: str | None = None

    # --- event log (append-only, written by planner at each transition) ---
    event_log: list[dict] = field(default_factory=list)

    # convenience ----------------------------------------------------------

    def step_done(self, step_id: str) -> bool:
        return step_id in self.completed

    def get_step(self, step_id: str) -> PlanStep | None:
        return next((s for s in self.plan if s.id == step_id), None)

    def log(self, event: str, detail: dict | None = None) -> None:
        """Append a timestamped event. Call from the planner loop only."""
        import datetime
        self.event_log.append({
            "ts": datetime.datetime.utcnow().isoformat(),
            "event": event,
            "detail": detail or {},
        })