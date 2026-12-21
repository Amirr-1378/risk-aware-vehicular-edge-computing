"""Candidate lock and prospective synthetic replication. No test split is generated."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from experiments.analysis import evaluate_fresh_wait as evaluation, evaluate_seed_stability as audit
from experiments.analysis.overlap_guard import OverlapGuard
from experiments.analysis.replay_mec_energy import MATCHED
from experiments.own_context_protocol import DEFAULT_BUDGET_SCENARIO_PROTOCOL
from experiments.provenance import source_provenance
from experiments.run_shared_slack_pilot import REFERENCES
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.neural import encoder_signature
from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.specification import ScenarioSpec

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path(__file__).with_name("protocol_v1.json")
COMMIT = "48cb81dc1a68112da8c3397e3a079d2e52038a53"
CORE = "59073e9abf61b8e5a9adbe43170e45fc20ff3880c74f4aceb6127b065827d771"
MASTER = 20261221
REVISION = "overlap-colab-v1"
SCIENTIFIC_FILES = {
    "experiments/analysis/overlap_guard.py": "ded64c96b066d880f5917bf5d5b0c625117e5cbf6b5c109077364f3893290570",
    "experiments/analysis/evaluate_energy_guard.py": "6748f5ecc83612240406189c1f8941c9cac65abcbb386be7b84245dba89b354e",
    "experiments/analysis/evaluate_queue_screen.py": "d4048c3046f63c638920985b50eaa51e1f527a5cc75818196f9d204b502f0a1b",
    "experiments/configs/development_budget_v1.json": "de2630abd60f966ed972d8274b00567ebcbd353c24d58d2589cb5021018e6fb9",
    "experiments/configs/own_context_v1.json": "1faad22d8b4264aa42350ec271b2363d12646c676dc63cbf48eb7f3f9a50d36f",
}
FAMILIES = {"grid": evaluation.GRID, "blockage": evaluation.BLOCKAGE, "arrivals": evaluation.ARRIVALS}
PROFILES = tuple(p for group in FAMILIES.values() for p in group)
N_CASES, EPISODES, N_MODELS, SMOKE_EPISODES = 40, 500, 5, 4
HISTORY = (883494, 517547, 251480, 503907, 757057)
CANDIDATE = "overlap_guard"
CONTROL = "local_wait"


def text_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def design():
    """Load only the profile specifications and matching learner, without opening a split."""
    cfg = json.loads(DEFAULT_BUDGET_SCENARIO_PROTOCOL.read_bytes())
    specs = {p: ScenarioSpec.from_dict({**cfg["base_scenario"], **overrides, "label": p})
             for p, overrides in cfg["profile_overrides"].items()}
    learning = SVLoadEvaluation().learner.learning
    return specs, learning


def encoder():
    specs, learning = design()
    return LogDeadlineSlackEncoder(max_server_vehicles=specs["nominal"].max_server_vehicle_slots,
                                   scales=learning.feature_scales, enabled=True)


def training_config():
    return design()[1].agent_configuration("qr_dqn_cvar")


def actor(agent, *, guarded=True):
    """Snapshot one trained network and derive its congestion bounds from its own replay."""
    if type(agent) is not SharedDeadlineAgent or agent.config != training_config():
        raise ValueError("unexpected training architecture or risk settings")
    original, was_training = agent.config, agent.online.training
    try:
        agent.config = replace(original, risk_weight=.25)
        agent.online.eval()
        snapshot = PreparedLocalWaitPolicy(ReplayCongestionPolicy(agent, encoder()))
    finally:
        agent.config = original
        agent.online.train(was_training)
    return OverlapGuard(snapshot) if guarded else snapshot


def seeds():
    rng = RandomStreams(MASTER)
    agents = [rng.stream(f"{REVISION}:agent:{i}").randrange(100000, 1000000) for i in range(N_MODELS)]
    smoke_seed = rng.stream(f"{REVISION}:smoke-agent").randrange(100000, 1000000)
    if len(set(agents + [smoke_seed])) != N_MODELS + 1 or set(agents + [smoke_seed]) & set(HISTORY):
        raise ValueError("model seed collision")
    return agents, smoke_seed


def streams(stage, index):
    """Use a separate integer namespace above all legacy 63-bit environmental seeds."""
    bounds = {"smoke": SMOKE_EPISODES, "probe": 2, "train": EPISODES,
              **{name: N_CASES for name in FAMILIES}}
    if stage not in bounds or type(index) is not int or not 0 <= index < bounds[stage]:
        raise ValueError("unknown or unplanned input")
    rng = RandomStreams(MASTER)
    return {role: (1 << 63) + rng.stream(f"{REVISION}:{stage}:{index}:{role}").getrandbits(62)
            for role in ("scene", "channel", "policy", "extra")}


def manifest():
    if source_provenance()["source_sha256"] != CORE:
        raise ValueError("core implementation differs from candidate")
    for path, sha in SCIENTIFIC_FILES.items():
        if text_hash(ROOT / path) != sha:
            raise ValueError(f"unmatched source {path}")
    model_seeds, smoke = seeds()
    inputs = {stage: [streams(stage, i) for i in range(count)]
              for stage, count in (("train", EPISODES), ("smoke", SMOKE_EPISODES), ("probe", 2),
                                   *((name, N_CASES) for name in FAMILIES))}
    values = [v for rows in inputs.values() for row in rows for v in row.values()]
    if len(set(values)) != len(values) or len(set(PROFILES)) != len(PROFILES) or len(PROFILES) != 14:
        raise ValueError("duplicate or missing inputs")
    specs, learning = design()
    cases = len(PROFILES) * N_CASES
    return dict(revision=REVISION, candidate_commit=COMMIT, core_sha256=CORE, files=SCIENTIFIC_FILES,
                actor="experiments.analysis.overlap_guard.OverlapGuard", control=CONTROL,
                training="nominal only, individual epsilon-greedy QR-DQN + CVaR, no inference wrapper",
                selection="final online network only, every seed equally weighted, no tuning or pooling",
                model_contract=model_contract(), encoder_sha256=digest(encoder_signature(encoder())),
                encoder_schema=encoder().schema_version, training_agent=asdict(training_config()),
                epsilon_schedule=asdict(learning.epsilon_schedule), inference_risk_weight=.25, evaluation_epsilon=0.,
                master=MASTER, historical_seeds=HISTORY, agent_seeds=model_seeds,
                seed_sha256={k: digest(v) for k, v in inputs.items()}, train_episodes=EPISODES,
                checkpoint_every=10, device="cpu", threads=1, deterministic_algorithms=True,
                smoke=dict(episodes=SMOKE_EPISODES, seed=smoke, stages=[2, 4], counts_toward_study=False),
                nominal=asdict(specs["nominal"]), high_load_per_user_hz=specs["high_load"].arrival_rate_per_user_hz,
                sv_load=asdict(SVLoadEvaluation().load_design), families=FAMILIES, cases_per_profile=N_CASES,
                fixed_references=REFERENCES, primary_reference=REFERENCES[0], primary_profile="nominal",
                primary_metric="mean_episode_total_cost", tail_guard="mean seed upper episode CVaR(0.90)",
                supplemental=["vehicle and system J per timely result", "deadline compliance and misses by deadline",
                              "MEC cycle share", "fallback fraction", "seed range and sample SD"],
                energy_model=asdict(MATCHED), bootstrap=dict(seed=MASTER, draws=4000, confidence=.95,
                    units="paired cases within family and model seeds, independently resampled"),
                planned=dict(training=EPISODES*N_MODELS, cases=cases, candidate=N_MODELS*cases,
                             control=N_MODELS*cases, references=len(REFERENCES)*cases,
                             total=EPISODES*N_MODELS + (2*N_MODELS+len(REFERENCES))*cases),
                development_caveat="high-load system energy increased vs online in development, no waiver",
                scope="prospective synthetic study, pilot only in this handoff",
                training_started=False, main_training_started=False, test_split_accessed=False)


def verified_plan():
    actual = manifest()
    if digest(actual) != digest(json.loads(LOCK.read_bytes())):
        raise ValueError("frozen plan changed")
    return actual
