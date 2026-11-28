"""One fixed, final-only own-context ablation; planning never executes episodes."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from risk_aware_v2x.agents.own_context import CONTEXT_MODES, OwnIssuedObservationEncoder
from risk_aware_v2x.entities._validation import require_non_negative_int, require_positive_int
from risk_aware_v2x.scenarios.generator import canonical_json
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol, _unique_object
from .learning_protocol import LearningProtocol
from .learning_budget_protocol import DEFAULT_BUDGET_SCENARIO_PROTOCOL, FIXED_POLICY_NAMES
from .return_scope_protocol import _learning_from_dict
from .snr_representation_protocol import SNRRepresentationProtocol

DEFAULT_OWN_CONTEXT_PROTOCOL = Path(__file__).resolve().parent / "configs" / "own_context_v1.json"


@dataclass(frozen=True, slots=True)
class OwnContextProtocol:
    """Learning v3 is the common linear-base budget template, not a v5/v6 label.

    Candidate signatures/record schemas are supplied explicitly per mode.
    Both modes share the fixed QR pair, local actors and individual returns.
    """
    revision: str
    learning: LearningProtocol
    variants: tuple[str, ...] = CONTEXT_MODES
    checkpoint_interval_episodes: int = 10
    return_scope: str = "individual"
    schema_version: int = 1
    purpose: str = "development-own-issued-context-study-not-final-paper-protocol"
    selection_rule: str = "fixed-final-budget-no-validation-selection"
    primary_profile: str = "nominal"
    primary_algorithm: str = "qr_dqn_cvar"
    primary_metric: str = "mean_episode_total_cost"
    tail_guard: str = "mean-of-model-cvars-nonincreasing"

    def __post_init__(self):
        require_positive_int("schema_version", self.schema_version)
        if self.schema_version != 1 or self.purpose != "development-own-issued-context-study-not-final-paper-protocol":
            raise ValueError("requires own-context development protocol v1; main training is separate")
        if not isinstance(self.revision, str) or not self.revision.strip():
            raise ValueError("own-context revision is required")
        if not isinstance(self.learning, LearningProtocol):
            raise TypeError("learning must be the immutable linear-base LearningProtocol template")
        if self.variants != CONTEXT_MODES or not isinstance(self.variants, tuple):
            raise ValueError("exactly zero_context and own_issued_context are required in declared order")
        require_positive_int("checkpoint_interval_episodes", self.checkpoint_interval_episodes)
        if self.return_scope != "individual" or self.selection_rule != "fixed-final-budget-no-validation-selection":
            raise ValueError("individual returns and fixed final selection are required")
        if (self.primary_profile != "nominal" or self.primary_profile not in self.learning.validation_profiles
                or self.primary_algorithm != "qr_dqn_cvar" or self.primary_metric != "mean_episode_total_cost"
                or self.tail_guard != "mean-of-model-cvars-nonincreasing"):
            raise ValueError("primary nominal QR-CVaR mean cost and model-CVaR tail guard are fixed")
        self._controls()

    def _controls(self):
        return SNRRepresentationProtocol(self.revision + ":shared-controls", self.learning)

    def validate_against(self, scenarios: DevelopmentProtocol):
        self._controls().validate_against(scenarios)
        capacity = scenarios.profile(self.learning.training_profile).max_server_vehicle_slots
        for label in (self.learning.training_profile, *self.learning.validation_profiles):
            spec = scenarios.profile(label)
            if spec.output_size_bits[0] <= 0:
                raise ValueError("own context requires positive-size final results; no free zero-output acknowledgement")
            if spec.max_server_vehicle_slots != capacity:
                raise ValueError("all profiles must retain the same fixed action capacity")

    @property
    def budgets(self):
        return (self.learning.training_episodes,)

    def next_budget(self, completed):
        require_non_negative_int("completed_training_episodes", completed)
        if completed > self.learning.training_episodes:
            raise ValueError("completed episodes exceed the declared total")
        return self.learning.training_episodes if completed < self.learning.training_episodes else None

    def encoder_for(self, variant, *, max_server_vehicles):
        if variant not in self.variants:
            raise ValueError("context mode is outside the declared study")
        return OwnIssuedObservationEncoder(max_server_vehicles=max_server_vehicles,
            scales=self.learning.feature_scales, mode=variant)

    def variant_contract(self, variant):
        encoder = self.encoder_for(variant, max_server_vehicles=0)
        return {"representation_variant": variant, "encoder_schema_version": encoder.schema_version,
                **encoder.representation_contract()}

    @property
    def fingerprint(self):
        return hashlib.sha256(canonical_json(asdict(self)).encode()).hexdigest()

    def execution_plan(self):
        chains = len(self.variants) * len(self.learning.algorithms) * len(self.learning.agent_seeds)
        validation = len(self.learning.validation_profiles) * self.learning.validation_cases
        train, learned, fixed = chains * self.learning.training_episodes, chains * validation, len(FIXED_POLICY_NAMES) * validation
        return {"plan_schema_version": 1, "planning_only": True, "purpose": self.purpose,
            "model_chains": chains, "budgets": list(self.budgets),
            "training_episodes_per_chain": self.learning.training_episodes,
            "validation_episodes_per_chain": validation, "training_episode_executions": train,
            "learned_validation_episode_executions": learned, "fixed_policy_episode_executions": fixed,
            "total_physical_episode_executions": train + learned + fixed,
            "fixed_policy_names": list(FIXED_POLICY_NAMES), "checkpoint_interval_episodes": self.checkpoint_interval_episodes,
            "selection_rule": self.selection_rule, "primary_profile": self.primary_profile,
            "primary_algorithm": self.primary_algorithm, "primary_metric": self.primary_metric, "tail_guard": self.tail_guard,
            "main_training_started": False, "test_split_accessed": False}

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite JSON: {value}")))
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError("all and only own-context protocol fields must be explicit")
        if type(data["schema_version"]) is not int:
            raise ValueError("explicit integer own-context schema required")
        if not isinstance(data["variants"], list):
            raise TypeError("variants must be a JSON array")
        data["variants"] = tuple(data["variants"])
        data["learning"] = _learning_from_dict(data["learning"])
        return cls(**data)
