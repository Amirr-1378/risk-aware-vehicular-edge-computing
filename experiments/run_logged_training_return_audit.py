"""Compare fixed-cohort predictions with logged individual behavior returns.

No unchosen-action return, current-policy value or held-out calibration is
identified by a historical exploratory trajectory. This tool never trains,
acts, samples replay, simulates, or reads validation outcomes for analytics.
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import torch

from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.agents.replay import validate_transition
from risk_aware_v2x.agents.updates import cost_scores, masked_cost_actions
from .input_statistics import describe_values
from .learning_budget_protocol import LearningBudgetProtocol, DEFAULT_LEARNING_BUDGET_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL
from .learning_runtime import deterministic_cpu
from .provenance import source_provenance
from .run_budget_training_input_audit import _contract, _read, _save, select_training_cohort, training_records
from .run_learning_audit import model_fingerprint
from .run_learning_budget_session import RUN_KIND, PROGRESS_KEYS
from .run_resumable_development import _digest, _progress
from .run_return_scope_audit import _same_state
from .run_training_input_audit import _agent_state, _global_state
from .runtime_preflight import runtime_identity
from .session_journal import inspect_session
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol


def _close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("logged trajectory and episode accounting differ")


def reconstruct_logged_returns(samples, cohort, episodes, *, gamma_per_slot):
    """G_i=c_i(discounted)+bootstrap_discount_i*G_next, by episode/owner.

    Check every selected task/action, exact next-state continuity and complete
    owner chains. Prefix costs precede the first decision and are not targets.
    Accounting discounts use the absolute slot origin, returns their own start.
    """
    if (isinstance(gamma_per_slot, bool) or not isinstance(gamma_per_slot, (float, int))
            or not math.isfinite(gamma_per_slot) or not 0. <= gamma_per_slot <= 1.):
        raise ValueError("gamma must be finite in [0,1]")
    keys = [tuple(key) for key in cohort["keys"]]
    if len(keys) != len(samples) or len(set(keys)) != len(keys) or keys != sorted(keys):
        raise ValueError("cohort keys must be unique, sorted and complete")
    if set(episodes) != set(cohort["episode_indices"]):
        raise ValueError("complete selected training episodes are required")
    grouped = defaultdict(list)
    rows = {}
    for key, sample in zip(keys, samples, strict=True):
        validate_transition(sample)
        index, uid, task = key
        if (sample.observation.user_vehicle_id, sample.observation.task_id) != (uid, task):
            raise ValueError("sample/cohort task identity mismatch")
        grouped[index, uid].append((key, sample))
    chains = []
    for index, episode in episodes.items():
        if episode["training"] is not True:
            raise ValueError("logged returns require training trajectories")
        actions = {(a["user_vehicle_id"], a["task_id"]): a for a in episode["actions"]}
        if len(actions) != len(episode["actions"]):
            raise ValueError("duplicate historical decision identity")
        episode_keys = {(uid, task) for i, uid, task in keys if i == index}
        if set(actions) != episode_keys:
            raise ValueError("selected tasks do not cover the full training episode")
        accounting = episode["accounting"]
        users = set(accounting["total_cost"])
        for name in ("prefix_cost", "closed_transition_cost", "discounted_total_cost", "discounted_prefix_cost", "discounted_closed_transition_cost"):
            if set(accounting[name]) != users:
                raise ValueError("inconsistent accounting user keys")
        if {str(uid) for i, uid in grouped if i == index} - users:
            raise ValueError("trajectory owner absent from accounting")
        for user in sorted(users, key=int):
            uid = int(user)
            chain = sorted(grouped.get((index, uid), []), key=lambda item: item[1].start_slot)
            for offset, (key, sample) in enumerate(chain):
                action = actions[uid, key[2]]
                if (action["slot"] != sample.start_slot or action["action"] != sample.action
                        or "behavior_source" in action or not math.isfinite(action["epsilon"])
                        or not 0. <= action["epsilon"] <= 1.):
                    raise ValueError("historical replay action/clock/behavior mismatch")
                _close(sample.bootstrap_discount, 0. if sample.terminated else gamma_per_slot ** sample.duration_slots)
                if gamma_per_slot == 1.:
                    _close(sample.discounted_cost, sample.cost)
                if offset + 1 < len(chain):
                    following = chain[offset + 1][1]
                    if (sample.terminated or sample.next_observation != following.observation
                            or sample.start_slot + sample.duration_slots != following.start_slot):
                        raise ValueError("broken per-user chronological transition chain")
                elif (not sample.terminated or sample.next_observation is not None
                      or sample.start_slot + sample.duration_slots != episode["elapsed_slots"]):
                    raise ValueError("owner chain must end at the recorded global terminal boundary")
            ordinary = math.fsum(sample.cost for _, sample in chain)
            absolute_discounted = math.fsum(gamma_per_slot ** sample.start_slot * sample.discounted_cost for _, sample in chain)
            _close(ordinary, accounting["closed_transition_cost"][user])
            _close(absolute_discounted, accounting["discounted_closed_transition_cost"][user])
            _close(accounting["prefix_cost"][user] + ordinary, accounting["total_cost"][user])
            _close(accounting["discounted_prefix_cost"][user] + absolute_discounted, accounting["discounted_total_cost"][user])
            future = 0.
            for offset in range(len(chain) - 1, -1, -1):
                key, sample = chain[offset]
                future = math.fsum((sample.discounted_cost, sample.bootstrap_discount * future))
                if not math.isfinite(future) or future < 0.:
                    raise ValueError("invalid logged future cost")
                rows[key] = {"key": list(key), "start_slot": sample.start_slot, "duration_slots": sample.duration_slots,
                    "remaining_owner_decisions": len(chain) - offset, "terminal": sample.terminated,
                    "historical_action": sample.action, "historical_epsilon": actions[uid, key[2]]["epsilon"],
                    "discounted_interval_cost": sample.discounted_cost, "bootstrap_discount": sample.bootstrap_discount,
                    "logged_behavior_return": future}
            if chain:
                _close(gamma_per_slot ** chain[0][1].start_slot * future, absolute_discounted)
                if gamma_per_slot == 1.:
                    _close(future, accounting["total_cost"][user] - accounting["prefix_cost"][user])
            chains.append({"episode_index": index, "user_vehicle_id": uid, "decisions": len(chain),
                "prefix_cost": accounting["prefix_cost"][user], "closed_cost": ordinary,
                "total_cost": accounting["total_cost"][user], "absolute_discounted_closed_cost": absolute_discounted,
                "first_logged_return": future if chain else None,
                "first_start_slot": chain[0][1].start_slot if chain else None})
        _close(math.fsum(accounting["total_cost"].values()), episode["metrics"]["total_cost"])
    if set(rows) != set(keys):
        raise ValueError("missing logged return")
    return [rows[key] for key in keys], chains


def prediction_return_statistics(predictions, returns):
    """Mean/pinball/coverage descriptions for fixed logged behavior outcomes.

    Pinball = mean_samples,quantiles rho_tau(G-q), tau=(i+.5)/N.
    Coverage preserves original quantile indices and reports <, <= and ties;
    no test of current-policy calibration or independence is performed.
    """
    if not predictions or len(predictions) != len(returns):
        raise ValueError("nonempty paired predictions/returns required")
    width = len(predictions[0])
    if not width or any(len(row) != width for row in predictions):
        raise ValueError("constant nonempty quantile width required")
    for value in [*returns, *(value for row in predictions for value in row)]:
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("finite numeric predictions and returns required")
    if any(value < 0. for value in returns):
        raise ValueError("logged physical returns must be nonnegative")
    means = [math.fsum(row) / width for row in predictions]
    residuals = [mean - value for mean, value in zip(means, returns, strict=True)]
    pinball = math.fsum(((i + .5) / width if value >= q else 1. - (i + .5) / width) * abs(value - q)
                       for row, value in zip(predictions, returns, strict=True) for i, q in enumerate(row)) / (len(returns) * width)
    coverage = []
    for i in range(width):
        lower = sum(value < row[i] for row, value in zip(predictions, returns, strict=True)) / len(returns)
        upper = sum(value <= row[i] for row, value in zip(predictions, returns, strict=True)) / len(returns)
        tau = (i + .5) / width
        coverage.append({"quantile_index": i, "tau": tau, "strict_below_fraction": lower,
            "inclusive_below_fraction": upper, "ties": round((upper - lower) * len(returns)),
            "distance_of_tau_outside_marginal_coverage_interval": max(lower - tau, tau - upper, 0.)})
    return {"samples": len(returns), "quantiles": width,
        "prediction_mean": describe_values(means), "logged_behavior_return": describe_values(returns),
        "signed_prediction_mean_minus_logged_return": describe_values(residuals),
        "mean_absolute_mean_return_discrepancy": math.fsum(abs(v) for v in residuals) / len(returns),
        "mean_pinball_loss_vs_logged_behavior_return": pinball,
        "prediction_mean_above_logged_return_count": sum(value > 0. for value in residuals),
        "marginal_quantile_coverage": coverage,
        "max_marginal_coverage_gap": max(row["distance_of_tau_outside_marginal_coverage_interval"] for row in coverage),
        "interpretation": "Retrospective marginal descriptions against historical exploratory/learning continuations; not current-policy value, counterfactual ranking, conditional calibration or significance."}


def _prediction_report(agent, samples, logged):
    frozen, global_before = _agent_state(agent), _global_state()
    atoms_list, choice_list, tail_list = [], [], []
    with deterministic_cpu(), torch.no_grad():
        for start in range(0, len(samples), agent.config.batch_size):
            batch = samples[start:start + agent.config.batch_size]
            values = torch.tensor([s.observation.values for s in batch], dtype=torch.float32)
            masks = torch.tensor([s.observation.action_mask for s in batch], dtype=torch.bool)
            atoms = agent.online(values)
            choices = masked_cost_actions(atoms, masks, alpha=agent.config.alpha, risk_weight=agent.config.effective_risk_weight)
            if not bool(masks[torch.arange(len(batch)), choices].all()):
                raise ValueError("masked diagnostic choice")
            selected = atoms[torch.arange(len(batch)), torch.tensor([s.action for s in batch])]
            if not bool(torch.isfinite(selected).all()):
                raise ValueError("non-finite recorded-action quantiles")
            atoms_list.extend(selected.tolist())
            choice_list.extend(choices.tolist())
            tail_list.extend(cost_scores(selected[:, None, :], alpha=agent.config.alpha, risk_weight=1.)[:, 0].tolist())
    rows = [{**record, "recorded_action_quantiles": atoms, "predicted_recorded_action_upper_cvar": tail,
             "current_configured_action": choice, "current_action_matches_historical": choice == record["historical_action"]}
            for record, atoms, tail, choice in zip(logged, atoms_list, tail_list, choice_list, strict=True)]
    groups = {"all": list(range(len(rows))),
        "terminal": [i for i, row in enumerate(rows) if row["terminal"]],
        "nonterminal": [i for i, row in enumerate(rows) if not row["terminal"]],
        "current_choice_matches_historical": [i for i, row in enumerate(rows) if row["current_action_matches_historical"]],
        "current_choice_differs_from_historical": [i for i, row in enumerate(rows) if not row["current_action_matches_historical"]]}
    statistics = {name: prediction_return_statistics([atoms_list[i] for i in indices], [logged[i]["logged_behavior_return"] for i in indices])
                  if indices else {"samples": 0, "statistics": None} for name, indices in groups.items()}
    if not _same_state(frozen, _agent_state(agent)) or not _same_state(global_before, _global_state()):
        raise RuntimeError("logged prediction audit mutated learner/RNG/settings")
    return {"statistics": statistics, "rows": rows,
            "mutation_checks": {"learner_unchanged": True, "global_rng_and_settings_unchanged": True}}


def _selected_episodes(session, entries, indices):
    result = {}
    before = 0
    for entry in entries:
        if entry["metadata"]["phase"] != "training_chunk":
            continue
        after = entry["metadata"]["completed_training_episodes"]
        if any(before <= index < after for index in indices):
            report = _read(session / "steps" / f'{entry["step_index"]:06d}' / "report.json")
            for index, item in enumerate(report["episodes"], before):
                if index in indices:
                    result[index] = item["episode"]
        before = after
    if set(result) != set(indices):
        raise ValueError("missing selected training episodes")
    return result


def audit_logged_training_returns(*, session_directory, plan, scenarios, cohort_episodes=20,
                                  expected_source=None, expected_cohort=None, output_path=None):
    session = Path(session_directory)
    destination = None if output_path is None else Path(output_path)
    if destination is not None and (destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(session.resolve())):
        raise ValueError("choose a fresh output outside source evidence")
    global_before = _global_state()
    plan.validate_against(scenarios)
    contract = _read(session / "contract.json")
    config, encoder = _contract(contract, plan, scenarios, expected_source)
    entries = inspect_session(session, contract)
    records, _ = training_records(session, entries, contract, plan, config)
    checkpoints = [entry for entry in entries if "agent.pt" in entry["artifacts"]]
    agents = []
    for entry in (checkpoints[0], checkpoints[-1]):
        agent, saved = NeuralCostAgent.load_checkpoint(session / "steps" / f'{entry["step_index"]:06d}' / "agent.pt", encoder)
        meta = entry["metadata"]
        if (saved != {"run_kind": RUN_KIND, "session_contract_sha256": _digest(contract), "step_index": entry["step_index"], **meta}
                or agent.config != config or agent.seed != contract["agent_seed"] or model_fingerprint(agent) != meta["model_sha256"]
                or _progress(agent, meta["completed_training_episodes"], meta["training_slots"], meta["initial_model_sha256"]) != {k: meta[k] for k in PROGRESS_KEYS}):
            raise ValueError("checkpoint/contract identity mismatch")
        agents.append(agent)
    frozen = [_agent_state(agent) for agent in agents]
    samples, cohort = select_training_cohort(agents[-1], records, cohort_episodes=cohort_episodes)
    if expected_cohort is not None and cohort["cohort_identity_sha256"] != expected_cohort:
        raise ValueError("cohort differs from explicit declaration")
    episodes = _selected_episodes(session, entries, cohort["episode_indices"])
    logged, chains = reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=config.gamma_per_slot)
    for row in logged:
        episode = episodes[row["key"][0]]
        scheduled = plan.learning.epsilon_schedule.value(episode["training_slots_before"] + row["start_slot"])
        _close(row["historical_epsilon"], scheduled)
    initial, final = (_prediction_report(agent, samples, logged) for agent in agents)
    if (not all(_same_state(before, _agent_state(agent)) for before, agent in zip(frozen, agents, strict=True))
            or entries != inspect_session(session, contract) or not _same_state(global_before, _global_state())):
        raise RuntimeError("logged return audit mutated source/model/RNG/settings")
    report = {"diagnostic_schema_version": 1, "purpose": "logged-training-behavior-return-audit-not-training",
        "representation_variant": contract["representation_variant"], "algorithm": contract["algorithm"], "agent_seed": contract["agent_seed"],
        "archived_session": {"source_sha256": contract["source_sha256"], "runtime_identity": contract["runtime_identity"],
            "contract_sha256": _digest(contract), "last_commit_sha256": entries[-1]["commit_sha256"],
            "initial_checkpoint_sha256": checkpoints[0]["artifacts"]["agent.pt"], "final_checkpoint_sha256": checkpoints[-1]["artifacts"]["agent.pt"]},
        "auditor": {"provenance": source_provenance(), "runtime_identity": runtime_identity()},
        "cohort": cohort, "gamma_per_slot": config.gamma_per_slot,
        "owner_chains": chains, "logged_returns_sha256": _digest({"logged": logged, "chains": chains}),
        "initial_network": initial, "final_network": final,
        "flags": {"training_executed": False, "evaluation_executed": False, "validation_analytics_used": False,
                  "test_split_accessed": False, "method_changed": False, "teacher_labels_created": False},
        "mutation_checks": {"learners_unchanged": True, "source_journal_unchanged": True, "global_rng_and_settings_unchanged": True},
        "limits": ["Logged returns use changing historical learner/exploration and multi-user behavior, not current greedy/risk policy continuation.",
                   "Only historically chosen actions have outcomes; no true ordering or counterfactual value of alternative actions is identified.",
                   "Overlapping future costs and repeated training states are correlated; marginal coverage and pinball are retrospective descriptions, not conditional or held-out calibration.",
                   "Prefix costs are sunk before the first decision and excluded from its logged return; return unit is accumulated per-user dimensionless cost.",
                   "Predicted upper CVaR is retained as a point description, never compared to a pooled logged-return tail as a policy-CVaR estimate."]}
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save(destination, report)
    return report


def run_logged_training_return_study(*, study_directory, output_directory, plan=None, scenarios=None,
                                    cohort_episodes=20, expected_source=None, expected_cohort=None):
    plan = plan or LearningBudgetProtocol.load(DEFAULT_LEARNING_BUDGET_PROTOCOL)
    scenarios = scenarios or DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    plan.validate_against(scenarios)
    study, output = Path(study_directory), Path(output_directory)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(study.resolve()):
        raise ValueError("choose fresh output outside the study")
    output.mkdir(parents=True, exist_ok=False)
    source = runtime = cohort = None
    reports = []
    import hashlib
    for variant in plan.variants:
        for algorithm in plan.learning.algorithms:
            for seed in plan.learning.agent_seeds:
                path = output / f"{variant}-{algorithm}-seed-{seed}.json"
                report = audit_logged_training_returns(session_directory=study / variant / algorithm / f"seed-{seed}",
                    plan=plan, scenarios=scenarios, cohort_episodes=cohort_episodes,
                    expected_source=expected_source, expected_cohort=expected_cohort, output_path=path)
                archived, selected = report["archived_session"], report["cohort"]["cohort_identity_sha256"]
                if source is None:
                    source, runtime, cohort = archived["source_sha256"], archived["runtime_identity"], selected
                if archived["source_sha256"] != source or archived["runtime_identity"] != runtime or selected != cohort:
                    raise ValueError("archive/cohort differs across arms; preserve partial evidence")
                reports.append({"representation_variant": variant, "algorithm": algorithm, "agent_seed": seed,
                    "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "selected_samples": len(report["cohort"]["keys"]), "logged_returns_sha256": report["logged_returns_sha256"]})
                print(f"Verified logged training returns {len(reports)}/{len(plan.variants)*len(plan.learning.algorithms)*len(plan.learning.agent_seeds)}: {variant}/{algorithm}/{seed}", flush=True)
    manifest = {"diagnostic_schema_version": 1, "purpose": "complete-logged-training-return-diagnostic",
        "archived_source_sha256": source, "archived_runtime": runtime,
        "cohort_episodes": cohort_episodes, "cohort_identity_sha256": cohort,
        "learning_budget_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenarios.fingerprint,
        "auditor_provenance": source_provenance(), "reports": reports,
        "training_executed": False, "evaluation_executed": False, "validation_analytics_used": False,
        "test_split_accessed": False, "method_changed": False, "teacher_labels_created": False}
    _save(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cohort-episodes", type=int, default=20)
    parser.add_argument("--expected-archive-source-sha256")
    parser.add_argument("--expected-cohort-sha256")
    args = parser.parse_args(argv)
    result = run_logged_training_return_study(study_directory=args.study_dir, output_directory=args.output_dir,
        cohort_episodes=args.cohort_episodes, expected_source=args.expected_archive_source_sha256,
        expected_cohort=args.expected_cohort_sha256)
    print({"reports": len(result["reports"]), "training_executed": False})


if __name__ == "__main__":
    main()
