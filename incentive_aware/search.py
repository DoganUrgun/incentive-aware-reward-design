"""Task-local matched reward search; clients and all training are controller-supplied.

Only development seeds 0/1 are used here. The returned reward programs are frozen
before the caller trains final policies. Every model failure and training collapse
remains in its own arm's archive. Numerical audits are validity/diagnostic checks,
not claims of better task learning.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import csv
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from types import SimpleNamespace
from typing import Sequence
import uuid

from agents import function_tool
from agents.memory import OpenAIResponsesCompactionSession

from .analysis import AnalysisLimits, AnalysisWorker
from .audit import audit_candidate, load_transition_bank
from .evidence import EvidenceStore
from .incentive_audit import build_recipe_panel, audit_recipe_preferences, audit_foraging_credit, digest
from .rewards import clip_abs, compile_shaping, manual_source
from .sdk_harness import HarnessLimits, ProbeBudget, RewardAgentHarness
from .static_reflection import (
    MODEL, StaticReflectionBaseline, StaticReflectionLimits, _ordinary, _DIAGNOSTIC,
)
from .settings import DEFAULT_REASONING, check_reasoning
from .task_diagnostics import Evidence


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("eureka_pattern", "agent_ordinary", "agent_incentive")
DIAGNOSTIC_DELIVERY = ("optional_tool_v1", "automatic_parent_v1")
AUTOMATIC_TASKS = ("forced_coordination", "asymmetric_advantages", "lbf_10x10_3food")
AUTOMATIC_BRANCHES = {"agent_ordinary": "branch_a", "agent_incentive": "branch_b"}
SOURCE_PATHS = {
    "environment": ["incentive_aware/environments.py", "incentive_aware/base_environments.py", "overcooked/envs.py",
        "incentive_aware/upstream_sources/overcooked_ai_py/mdp/overcooked_mdp.py",
        "incentive_aware/upstream_sources/overcooked_ai_py/mdp/actions.py",
        "incentive_aware/upstream_sources/lbforaging/foraging/environment.py"],
    "reward": ["incentive_aware/rewards.py", "incentive_aware/reward_contract.py", "overcooked/rewards.py"],
    "learner": ["incentive_aware/individual_mappo.py", "incentive_aware/trainer.py", "mappo/mappo.py", "mappo/envs.py"],
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)


def _hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha(source):
    return _hash_bytes(source.encode("utf-8"))


def _relative(path):
    value = Path(str(path).replace("\\", "/"))
    absolute = value.resolve() if value.is_absolute() else (ROOT / value).resolve()
    if not absolute.is_relative_to(ROOT):
        raise ValueError("Search evidence must remain inside this project")
    return absolute.relative_to(ROOT).as_posix()


def _save(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (_json(value) + "\n").encode("utf-8")
    _save_bytes(path, payload, immutable=immutable)


def _save_bytes(path, payload, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable:
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("Immutable search artifact changed: " + _relative(path))
            return
        with path.open("xb") as handle:
            handle.write(payload)
        return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


@contextmanager
def _controller_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "controller.lock").open("a+b")
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if __import__("os").name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        handle.close()


def _configuration(config):
    result = {"rounds": config.get("rounds", 2), "iterations": config.get("iterations", 200),
        "static_candidates": config.get("static_candidates", 3),
        "agent_candidates": config.get("agent_candidates", 2),
        "probe_calls": config.get("probe_calls", 8), "probe_updates": config.get("probe_updates", 50),
        "n_envs": config.get("n_envs", 8), "rollout_len": config.get("rollout_len", 256),
        "learner": config.get("learner", "individual"),
        "reasoning": config.get("reasoning", DEFAULT_REASONING),
        "diagnostic_delivery": config.get("diagnostic_delivery", "optional_tool_v1"),
        "arms": list(config.get("arms", ARMS)),
        "bank_max_transitions": config.get("bank_max_transitions", 2000),
        "max_input_chars": config.get("max_input_chars", 1_500_000),
        "max_static_input_chars": config.get("max_static_input_chars", 2_000_000),
        "max_bootstrap_chars": config.get("max_bootstrap_chars", 800_000),
        "max_bank_chars": config.get("max_bank_chars", 32_000_000),
        "max_output_tokens": config.get("max_output_tokens", 16_000),
        "max_model_turns": config.get("max_model_turns", 12),
        "max_refinements": config.get("max_refinements", 2),
        "compact_at_chars": config.get("compact_at_chars", 750_000)}
    for key, value in result.items():
        if key in {"arms", "learner", "reasoning", "diagnostic_delivery"}:
            continue
        if type(value) is not int or value < (0 if key == "max_refinements" else 1):
            raise ValueError("Search bounds must be positive integers: " + key)
    if not result["arms"] or len(set(result["arms"])) != len(result["arms"]) or set(result["arms"]) - set(ARMS):
        raise ValueError("Choose explicit recognized search arms")
    if result["learner"] not in {"individual", "team"}:
        raise ValueError("Unknown learner mode")
    if config.get("model", MODEL) != MODEL:
        raise ValueError("All search methods use the model in incentive_aware/settings.py")
    check_reasoning(result["reasoning"])
    if result["diagnostic_delivery"] not in DIAGNOSTIC_DELIVERY:
        raise ValueError("Unknown diagnostic delivery protocol")
    if config.get("development_seeds", [0, 1]) != [0, 1]:
        raise ValueError("This search implements the registered development seeds 0 and 1")
    primary = (result["rounds"], result["iterations"], result["static_candidates"],
               result["agent_candidates"], result["probe_calls"], result["probe_updates"],
               result["n_envs"], result["rollout_len"], result["learner"]) == (2, 200, 3, 2, 8, 50, 8, 256, "individual")
    result["protocol_label"] = "primary" if primary else "engineering_check_or_explicit_ablation"
    if result["diagnostic_delivery"] == "automatic_parent_v1":
        result["protocol_label"] = "automatic_parent_v1"
    return result


def _score(summary):
    if summary.get("status") != "complete":
        raise ValueError("Only completed policy jobs enter task-score selection")
    value = float(summary["final_eval"]["eval_task_score_mean"])
    if not math.isfinite(value):
        raise ValueError("Selection task score must be finite")
    return value


def _job_directory(summary):
    progress = ROOT / _relative(summary["progress_csv"])
    for parent in progress.parents:
        if not parent.is_relative_to(ROOT):
            break
        if (parent / "reward.py").is_file() and (parent / "config.json").is_file():
            return parent
    raise ValueError("Training summary does not resolve to a registered job directory")


def _source_for(summary):
    directory = _job_directory(summary)
    text = (directory / "reward.py").read_text(encoding="utf-8")
    for source in (text, text[:-1] if text.endswith("\n") else text):
        if _sha(source) == summary["source_sha256"]:
            return source
    raise ValueError("Completed job reward code does not match its declared source hash")


def _ordinary_csv(text):
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("A complete progress CSV is required")
    columns = [name for name in reader.fieldnames if not _DIAGNOSTIC.search(name)]
    result = io.StringIO(newline="")
    writer = csv.DictWriter(result, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    rows = 0
    for row in reader:
        if None in row:
            raise ValueError("Malformed progress CSV row")
        writer.writerow({name: row[name] for name in columns})
        rows += 1
    return result.getvalue(), rows, [name for name in reader.fieldnames if name not in columns]


def _archive_job(summary, source, destination):
    """Create immutable complete ordinary records; retain raw trace access separately."""
    _score(summary)
    if summary.get("config", {}).get("split") == "final":
        raise ValueError("Final-policy records cannot enter development search")
    if summary.get("source_sha256") != _sha(source):
        raise ValueError("Trainer returned a different reward source")
    job = _job_directory(summary)
    original_progress = ROOT / _relative(summary["progress_csv"])
    original_config = job / "config.json"
    original_final = ROOT / _relative(summary.get("final_eval_path", job / "final_eval.json"))
    progress, rows, withheld = _ordinary_csv(original_progress.read_text(encoding="utf-8"))
    config = json.loads(original_config.read_text(encoding="utf-8"))
    final = _ordinary(summary["final_eval"])
    artifacts = {
        "progress.csv": progress.encode("utf-8"), "config.json": (_json(config) + "\n").encode(),
        "final_eval.json": (_json(final) + "\n").encode(),
        "reward.py": source.encode("utf-8"),
        "reward_source.json": (_json({"source": source, "source_sha256": _sha(source)}) + "\n").encode(),
    }
    provenance = {"kind": "complete ordinary projection", "source_job_identity": summary.get("job_identity"),
        "source_split": config.get("split"), "source_reward_sha256": _sha(source),
        "source_progress": {"path": _relative(original_progress), "sha256": _hash_bytes(original_progress.read_bytes())},
        "source_config": {"path": _relative(original_config), "sha256": _hash_bytes(original_config.read_bytes())},
        "source_final_eval": {"path": _relative(original_final), "sha256": _hash_bytes(original_final.read_bytes()) if original_final.exists() else None},
        "curve_rows": rows, "rows_truncated": False, "withheld_fixed_diagnostic_columns": withheld,
        "projection": "Same static_reflection ordinary projection for every LLM arm; full raw artifacts remain outside projected feedback."}
    artifacts["record_provenance.json"] = (_json(provenance) + "\n").encode()
    paths = []
    for name, data in artifacts.items():
        target = destination / name
        _save_bytes(target, data, immutable=True)
        paths.append(_relative(target))
    trace = summary["final_eval"].get("trace")
    if trace and trace.get("file"):
        path = _relative(trace["file"])
        raw = ROOT / path
        if not raw.is_file() or (trace.get("sha256") and _hash_bytes(raw.read_bytes()) != trace["sha256"]):
            raise ValueError("Recorded terminal trace is missing or changed")
        paths.append(path)
    return {"paths": paths, "feedback_paths": [path for path in paths if Path(path).name in
            {"progress.csv", "config.json", "final_eval.json", "reward_source.json"}],
            "curve": _relative(destination / "progress.csv"), "source": source,
            "summary": summary, "score": _score(summary)}


def _curated_bank(parents, destination, task, max_transitions):
    """Pool first two terminal-evaluation episodes from both fixed manual seeds."""
    horizons = {parents[seed].get("config", {}).get("horizon") for seed in (0, 1)}
    if len(horizons) != 1 or any(type(value) is not int or value < 1 for value in horizons):
        raise ValueError("Manual parent horizons must match and be positive integers")
    horizon = next(iter(horizons))
    transitions, references, outcomes = [], [], []
    for seed in (0, 1):
        trace = parents[seed]["final_eval"].get("trace")
        if not trace or not trace.get("file"):
            raise ValueError("Manual parent needs an actual recorded terminal evaluation trace")
        relative = _relative(trace["file"])
        # This enforces development/calibration path and credential exclusions.
        EvidenceStore(ROOT, {relative: "development"})
        raw = (ROOT / relative).read_bytes()
        digest = _hash_bytes(raw)
        if trace.get("sha256") and trace["sha256"] != digest:
            raise ValueError("Manual trace bytes changed")
        lines = raw.decode("utf-8-sig").splitlines()
        metadata = json.loads(lines[0])
        source_provenance = metadata.get("provenance", {})
        if source_provenance.get("split") not in {"development", "calibration"}:
            raise ValueError("Only known development/calibration traces may form the search bank")
        episodes, selected = [], 0
        # Split the global cap fairly across the two fixed parent seeds.
        quota = max_transitions // 2 + (seed == 0 and max_transitions % 2)
        for line_number, line in enumerate(lines[1:], 2):
            if not line.strip():
                continue
            row = json.loads(line)
            episode = row.get("episode")
            if episode not in episodes:
                if len(episodes) == 2:
                    break
                episodes.append(episode)
            if selected >= quota:
                break
            transitions.append({**row, "source_training_seed": seed,
                "source_trace": relative, "source_trace_line": line_number})
            selected += 1
        if not selected:
            raise ValueError("A manual parent trace contains no usable recorded transitions")
        references.append({"training_seed": seed, "path": relative, "sha256": digest,
                           "source_provenance": source_provenance, "selected_episodes": episodes,
                           "selected_transitions": selected, "selection_quota": quota})
        outcomes.extend({**row, "source_training_seed": seed} for row in metadata.get("episode_outcomes", [])
                        if row.get("episode") in episodes)
    metadata = {"schema_version": 1, "n_agents": 2, "provenance": {
        "kind": "recorded_transitions", "split": "development", "task": task, "horizon": horizon,
        "collection": "curated actual terminal evaluation transitions from the two fixed manual parents; no new training or fabricated states",
        "selection": "first two encountered evaluation episodes per source seed, bounded fair per-seed quotas",
        "max_transitions": max_transitions, "source_traces": references,
        "limitation": "Finite terminal-evaluation subset; not full training experience. Complete source traces remain separately readable."},
        "episode_outcomes": outcomes}
    payload = (json.dumps(metadata, allow_nan=False) + "\n" + "".join(
        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in transitions)).encode()
    _save_bytes(destination, payload, immutable=True)
    bank = {**metadata, "transitions": transitions}
    return bank, _relative(destination)


def _store(paths):
    allowed = {path: "source" for paths in SOURCE_PATHS.values() for path in paths}
    allowed.update({path: "development" for path in paths})
    return EvidenceStore(ROOT, allowed)


def _feedback(record_id, record):
    return {"candidate_id": record_id, "status": "complete", "source_sha256": _sha(record["source"]),
        "code": record["source"], "task_score": record["score"],
        "ordinary_final_eval": _ordinary(record["summary"]["final_eval"]),
        "progress_csv": record["curve"]}


def _input_bootstrap(harness, paths, cfg):
    """Render complete new files once; never row-truncate to fit a prompt."""
    with sqlite3.connect(str(harness.database)) as connection:
        exposed = {(path, sha) for path, sha, start, end in connection.execute(
            "SELECT path,sha,start,end FROM evidence_exposure")
            if start == 1 and path in harness.entries and end >= harness.entries[path]["total_lines"]}
    source = [path for group in SOURCE_PATHS.values() for path in group]
    curves = [path for path in paths if Path(path).name == "progress.csv"]
    other = [path for path in paths if Path(path).name in {"config.json", "final_eval.json", "reward_source.json"}]
    selected, excluded, used = [], [], 2
    for path in dict.fromkeys(source + curves + other):
        entry = harness.entries[path]
        if (path, entry["sha256"]) in exposed:
            continue
        record = harness.store.read_full(path, max_chars=cfg["max_bank_chars"])
        size = len(json.dumps(record, ensure_ascii=False)) + 2
        if used + size > cfg["max_bootstrap_chars"]:
            excluded.append({"path": path, "sha256": entry["sha256"], "reason": "complete file exceeds remaining bootstrap allowance; exact pages and full numerical access remain available"})
            continue
        selected.append(path)
        used += size
    return selected, excluded


async def _compact_if_needed(harness, client, directory, cfg, anchor):
    history = await harness.session.get_items()
    if not history or len(_json(history)) < cfg["compact_at_chars"]:
        return None
    destination = directory / ("compaction_" + uuid.uuid4().hex)
    destination.mkdir(parents=True)
    _save(destination / "before.json", {"history": history, "exact_controller_anchor": anchor}, immutable=True)
    class Responses:
        async def compact(self, **kwargs):
            _save(destination / "request.json", {k:v for k,v in kwargs.items() if k != "model"}, immutable=True)
            result = await client.responses.compact(**kwargs)
            _save(destination / "response.json", result.model_dump(exclude_none=False, exclude={"model"}), immutable=True)
            return result
    wrapper = OpenAIResponsesCompactionSession(harness.session.session_id, harness.session,
        client=SimpleNamespace(responses=Responses()), model=MODEL,
        compaction_mode="input", should_trigger_compaction=lambda _: False)
    try:
        await wrapper.run_compaction({"force": True, "compaction_mode": "input", "store": False})
        # Keep exact selection facts available alongside the compacted model state.
        await harness.session.add_items([{"role": "user", "content": _json({"exact_controller_anchor": anchor})}])
        after = await harness.session.get_items()
        _save(destination / "after.json", {"history": after}, immutable=True)
    except Exception as exc:
        await harness.session.clear_session()
        await harness.session.add_items(history)
        _save(destination / "failure.json", {"error": type(exc).__name__ + ": " + str(exc),
                                              "original_history_restored": True}, immutable=True)
        raise
    harness._log("controller_compaction", artifact_directory=_relative(destination),
                 before_items=len(history), after_items=len(after))
    return _relative(destination)


def _module_tool(task, bank, panel, directory, *, report_available=True):
    """Expose one identical schema; diagnostic content is the private treatment.

    Receipts are controller-only files, never added to the evidence store. The
    control does not compute or expose a diagnostic panel/report.
    """
    @function_tool(name_override="request_diagnostic_report")
    def diagnostic(code: str) -> str:
        """Request optional descriptive diagnostic feedback for exact reward code.

        The controller may return status unavailable. Neither report availability
        nor its contents determine eligibility. Use measured learning feedback
        to test hypotheses; a diagnostic is not causal proof or a success score.
        """
        # Keep the ordinary code-contract check identical before either return.
        compile_shaping(code)
        if not report_available:
            _save(directory / (_sha(code) + ".json"),
                  {"status": "unavailable", "source_sha256": _sha(code)}, immutable=True)
            return _json({"status": "unavailable"})
        report = (panel.report(code) if isinstance(panel, Evidence) else
                  audit_foraging_credit(code, bank, clip_abs(task)) if task.startswith("lbf")
                  else audit_recipe_preferences(code, panel, clip_abs(task)))
        _save(directory / (_sha(code) + ".json"), report, immutable=True)
        return _json({"status": "available", "report": report})
    return diagnostic


def _automatic_parent_feedback(task, source, bank, panel, directory, round_index, *, report_available):
    """Cache one attributed fixed-parent payload per round, outside model evidence."""
    context_sha = panel.context_hash if isinstance(panel, Evidence) else digest(bank if task.startswith("lbf") else panel)
    path = directory / "diag" / "p" / ("r" + str(round_index) + ".json")
    identity = {"protocol": "automatic_parent_v1", "round": round_index,
                "parent_source_sha256": _sha(source), "context_sha256": context_sha}
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (cached["identity"] != identity
                or cached["feedback_sha256"] != digest(cached["feedback"])
                or cached["feedback"].get("parent_source_sha256") != identity["parent_source_sha256"]
                or cached["feedback"].get("context_sha256") != context_sha
                or cached["feedback"].get("round") != round_index
                or (cached["feedback"]["report"] is not None) != report_available):
            raise ValueError("Cached parent diagnostic identity/content changed")
        return cached["feedback"]
    report = None
    if report_available:
        report = (panel.report(source) if isinstance(panel, Evidence) else
                  audit_foraging_credit(source, bank, clip_abs(task)) if task.startswith("lbf")
                  else audit_recipe_preferences(source, panel, clip_abs(task)))
        if (report.get("source_sha256") != _sha(source)
                or report.get("panel_sha256", report.get("bank_sha256")) != context_sha):
            raise ValueError("Parent diagnostic report has mismatched source/context")
    feedback = {"schema_version": 1, "scope": "round_parent", "round": round_index,
                "parent_source_sha256": _sha(source), "context_sha256": context_sha, "report": report}
    _save(path, {"identity": identity, "feedback": feedback,
                 "feedback_sha256": digest(feedback)}, immutable=True)
    return feedback


def _actual_steps(directory):
    result = 0
    for path in directory.glob("attempts/attempt_*/progress.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            values = [int(float(row["env_steps"])) for row in csv.DictReader(handle) if row.get("env_steps")]
        result += max(values, default=0)
    return result


def _verify_completed(summary):
    _score(summary)
    job = _job_directory(summary)
    for relative, expected in summary.get("artifact_sha256", {}).items():
        path = (job / relative).resolve()
        if not path.is_relative_to(job.resolve()) or not path.is_file() or _hash_bytes(path.read_bytes()) != expected:
            raise ValueError("Completed policy artifact changed: " + str(relative))
    return summary


def _sdk_probe_reservations(directory):
    rows = []
    base = directory / "agent_sessions"
    for path in base.rglob("session.sqlite3") if base.exists() else []:
        connection = sqlite3.connect(str(path))
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "probe_reservations" in tables:
                rows.extend({"id": index, "steps": steps, "source_sha256": source,
                             "session_database": _relative(path)} for index, steps, source in connection.execute(
                                 "SELECT id,steps,sha FROM probe_reservations ORDER BY id"))
        finally:
            connection.close()
    return rows


def _model_usage(directory):
    totals = {"responses": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
              "cached_input_tokens": 0, "static_transport_attempts": 0, "compaction_responses": 0}
    def add(usage, *, compact=False):
        if not usage:
            return
        totals["responses"] += 1
        totals["compaction_responses"] += int(compact)
        totals["input_tokens"] += usage.get("input_tokens") or 0
        totals["output_tokens"] += usage.get("output_tokens") or 0
        totals["reasoning_tokens"] += (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        totals["cached_input_tokens"] += (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    for path in (directory / "llm").rglob("state.json") if (directory / "llm").exists() else []:
        record = json.loads(path.read_text("utf-8"))
        totals["static_transport_attempts"] += record.get("transport_attempts", 0)
        add(record.get("usage"))
    for path in (directory / "agent_sessions").rglob("events.jsonl") if (directory / "agent_sessions").exists() else []:
        for line in path.read_text("utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") == "native_response":
                add(record.get("usage"))
    for path in (directory / "context_compaction").glob("compaction_*/response.json") if (directory / "context_compaction").exists() else []:
        add(json.loads(path.read_text("utf-8")).get("usage"), compact=True)
    return totals


async def search_task(task: str, task_packet: dict, output_root: Path, client,
                      submit_train, parent_results: dict, config: dict) -> dict:
    """Return arm -> selected frozen source and explicit two-stage provenance.

    submit_train(source, directory, seed, iterations, split='development',
    learner_mode='individual') must return a completed policy-training summary.
    It owns process scheduling, device selection and all real policy training.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", task):
        raise ValueError("Use a safe concrete task identifier")
    output_root = Path(output_root).resolve()
    if not output_root.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("New search outputs must stay under runs")
    cfg = _configuration(config)
    if config.get("initial_reports"):
        cfg["protocol_label"] = "initial_reports"
    if cfg["diagnostic_delivery"] == "automatic_parent_v1" and task not in AUTOMATIC_TASKS:
        raise ValueError("Unknown task for automatic reports")
    parents = {int(seed): result for seed, result in parent_results.items()}
    if set(parents) != {0, 1}:
        raise ValueError("Both shared manual parent development seeds are required")
    sources = [_source_for(parents[seed]) for seed in (0, 1)]
    if sources[0] != sources[1]:
        raise ValueError("The shared manual parents must use identical exact source")
    manual = sources[0]
    for seed, result in parents.items():
        _score(result)
        job_config = result.get("config", {})
        if job_config.get("seed") != seed or job_config.get("learner_mode") != cfg["learner"] or job_config.get("split") == "final":
            raise ValueError("Shared parents do not match development seed/learner protocol")
    directory = output_root / "development" / task / "search"
    with _controller_lock(directory):
        registered = {"schema_version": 1, "task": task_packet, "configuration": cfg,
            "caller_protocol": config, "search_source_sha256": _hash_bytes(Path(__file__).read_bytes()),
            "manual_parent_source_sha256": _sha(manual),
            "parent_jobs": {str(seed): {"identity": result.get("job_identity"), "score": _score(result),
                "source_sha256": result["source_sha256"], "config": result.get("config")}
                for seed, result in parents.items()}}
        _save(directory / "registration.json", registered, immutable=True)
        bank, bank_path = _curated_bank(parents, directory / "shared_manual" / "recorded_bank.jsonl",
                                      task, cfg["bank_max_transitions"])
        if (ROOT / bank_path).stat().st_size > cfg["max_bank_chars"]:
            raise ValueError("Complete curated bank exceeds declared numerical bound; revise protocol before search")
        shared = []
        manual_records = {}
        for seed in (0, 1):
            record = _archive_job(parents[seed], manual, directory / "shared_manual" / f"seed_{seed}")
            manual_records[seed] = record
            shared.extend(record["paths"])
        shared.append(bank_path)
        fixed_panel = None
        if (cfg["diagnostic_delivery"] == "automatic_parent_v1" and task in ("asymmetric_advantages","lbf_10x10_3food")
                and not config.get("initial_reports", False)):
            if "agent_incentive" in cfg["arms"]:
                fixed_panel = Evidence(ROOT, task, bank)
                _save(directory / "shared_manual" / "diagnostic_context.json", fixed_panel.context, immutable=True)
        elif cfg["diagnostic_delivery"] == "automatic_parent_v1" and not task.startswith("lbf"):
            fixed_panel = build_recipe_panel(bank, task=task)
            _save(directory / "shared_manual" / "fixed_recipe_panel.json", fixed_panel, immutable=True)
        arm_results = await asyncio.gather(*(
            _search_arm(task, task_packet, directory / (AUTOMATIC_BRANCHES.get(arm, arm)
                        if cfg["diagnostic_delivery"] == "automatic_parent_v1" else arm), arm, client, submit_train,
                        cfg, registered, bank, bank_path, shared, manual_records, fixed_panel=fixed_panel)
            for arm in cfg["arms"]))
        results = dict(zip(cfg["arms"], arm_results))
        _save(directory / "selections.json", results)
        return results


async def _search_arm(task, task_packet, directory, arm, client, submit_train, cfg,
                      registered, bank, bank_path, shared_paths, manual_records, fixed_panel=None):
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "controller_state.json"
    state = json.loads(state_path.read_text("utf-8")) if state_path.exists() else {
        "evidence_paths": list(dict.fromkeys(shared_paths)), "feedback_paths": list(dict.fromkeys(
            path for record in manual_records.values() for path in record["feedback_paths"])),
        "candidates": [], "probes": [], "training_jobs": [], "compactions": []}
    def save():
        _save(state_path, state)
    def add_archive(record):
        state["evidence_paths"] = list(dict.fromkeys(state["evidence_paths"] + record["paths"]))
        state["feedback_paths"] = list(dict.fromkeys(state["feedback_paths"] + record["feedback_paths"]))
        save()
    panel = fixed_panel
    if panel is None and arm == "agent_incentive" and not task.startswith("lbf"):
        panel_path = directory / "fixed_incentive_module" / "panel.json"
        if panel_path.exists():
            panel = json.loads(panel_path.read_text("utf-8"))
        else:
            panel = build_recipe_panel(bank, task=task)
            _save(panel_path, panel, immutable=True)
    incumbent = {"id": "manual", "source": manual_records[0]["source"], "record": manual_records[0]}
    step_size = cfg["n_envs"] * cfg["rollout_len"]
    probe_lock = asyncio.Lock()
    live = {"harness": None, "worker": None, "candidate": None}

    async def train(source, destination, seed, iterations, stage):
        job_id = _relative(destination)
        existing = next((row for row in state["training_jobs"] if row["directory"] == job_id), None)
        if existing is None:
            existing = {"directory": job_id, "source_sha256": _sha(source), "seed": seed,
                "iterations": iterations, "stage": stage, "allocated_steps": iterations * step_size,
                "status": "admitted"}
            state["training_jobs"].append(existing)
            save()
        if existing["source_sha256"] != _sha(source) or existing["iterations"] != iterations or existing["seed"] != seed:
            raise ValueError("Training admission identity changed")
        if existing["status"] == "complete":
            return _verify_completed(existing["summary"])
        try:
            result = submit_train(source, destination, seed, iterations, split="development", learner_mode=cfg["learner"])
            if inspect.isawaitable(result):
                result = await result
            _score(result)
            returned = result.get("config", {})
            if (result.get("source_sha256") != _sha(source) or returned.get("seed") != seed
                    or returned.get("iterations") != iterations or returned.get("learner_mode") != cfg["learner"]
                    or returned.get("split") != "development"):
                raise ValueError("Training callback returned mismatched source/seed/budget/learner/split")
            existing.update(status="complete", summary=result)
            save()
            return result
        except Exception as exc:
            existing.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
            save()
            raise

    async def probe_callback(*, source, source_sha256, steps_per_seed, seeds, **unused):
        async with probe_lock:
            if (source_sha256 != _sha(source) or seeds != [0] or type(steps_per_seed) is not int
                    or steps_per_seed < step_size or steps_per_seed % step_size
                    or steps_per_seed > cfg["probe_updates"] * step_size):
                raise ValueError("Probe code hash/seeds/step budget do not match the declared development protocol")
            if len(state["probes"]) >= cfg["probe_calls"] or sum(row["allocated_steps"] for row in state["probes"]) + steps_per_seed > cfg["probe_calls"] * cfg["probe_updates"] * step_size:
                raise ValueError("Aggregate controller probe budget exhausted")
            candidate_id = live["candidate"]
            if sum(row.get("candidate_id") == candidate_id for row in state["probes"]) >= 2:
                raise ValueError("At most two development probes may be admitted for one candidate")
            report = audit_candidate(incumbent["source"], source, bank, clip_abs(task), cfg["learner"])
            if not report["effective_for_learner"]:
                raise ValueError("Probe candidate does not change the learner signal on the common bank")
            index = len(state["probes"]) + 1
            row = {"id": f"probe_{index:03d}", "source_sha256": source_sha256,
                   "allocated_steps": steps_per_seed, "status": "admitted", "candidate_id": candidate_id}
            state["probes"].append(row)
            save()
        try:
            summary = await train(source, directory / "training" / row["id"], 0,
                                  steps_per_seed // step_size, "probe")
            record = _archive_job(summary, source, directory / "archive" / row["id"])
            add_archive(record)
            row.update(status="complete", score=record["score"], curve=record["curve"])
            save()
            # Only explicit append-only records from this arm are added. Already
            # registered files must retain their exact hashes.
            store = _store(state["evidence_paths"])
            harness = live["harness"]
            if harness is not None:
                entries = {entry["path"]: entry for entry in store.index()["files"]}
                if any(entries[path]["sha256"] != entry["sha256"] for path, entry in harness.entries.items()):
                    raise ValueError("An existing evidence snapshot changed during probe publication")
                harness.store, harness.entries, harness.manifest = store, entries, store.index()
                live["worker"].store = store
            records = [store.read_full(path, max_chars=256_000) for path in record["feedback_paths"]]
            result = {"status": "complete", "probe": row, "records": records,
                      "new_evidence": [entry for entry in store.index()["files"] if entry["path"] in record["paths"]]}
            if arm == "agent_incentive" and isinstance(panel, Evidence):
                result["probe_diagnostic"] = panel.observed(source, summary)
                _save(directory / "diag" / "probes" / (row["id"] + ".json"), result["probe_diagnostic"], immutable=True)
            if len(_json(result)) > 250_000:
                raise ValueError("Probe completed; complete feedback exceeds tool bound. Read the registered exact progress CSV: " + record["curve"])
            if harness is not None:
                for item in records:
                    harness._mark_exposed(item)
                harness._log("controller_probe_evidence_published", records=records)
            return result
        except Exception as exc:
            row.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
            save()
            raise

    async def generate(record, round_parent, frozen_paths, frozen_feedback, frozen_outcomes):
        if record["status"] != "new":
            # Never silently regenerate an interrupted/failed model candidate.
            if record["status"] == "generating":
                record.update(status="failed", failure_stage="interrupted_generation",
                              error="Model generation interrupted; prior outputs/history preserved without automatic regeneration")
                save()
            return
        record.update(status="generating", parent_source_sha256=_sha(round_parent["source"]))
        save()
        registration = {"candidate_id": record["id"], "arm": arm, "round": record["round"],
            "parent_source_sha256": record["parent_source_sha256"],
            "bank_sha256": _hash_bytes((ROOT / bank_path).read_bytes()),
            "protocol_sha256": _sha(_json(registered))}
        if round_feedback is not None:
            registration["parent_feedback_sha256"] = digest(round_feedback)
        _save(directory / "candidates" / record["id"] / "registration.json", registration, immutable=True)
        harness = None
        try:
            if arm == "eureka_pattern":
                # Independent one-call objects share the same frozen round
                # packet, without a lock/session serializing sibling calls.
                static = StaticReflectionBaseline(_store(frozen_paths), directory / "llm", task,
                    client=client, reasoning_effort=cfg["reasoning"], limits=StaticReflectionLimits(max_input_chars=cfg["max_static_input_chars"],
                        max_file_chars=cfg["max_bank_chars"], max_output_tokens=cfg["max_output_tokens"]))
                proposal = await static.propose(candidate_id=record["id"], task=task_packet,
                    source_paths=SOURCE_PATHS, feedback_paths=frozen_feedback,
                    parent_source=round_parent["source"], parent_outcome=_feedback(round_parent["id"], round_parent["record"]),
                    sibling_outcomes=frozen_outcomes)
            else:
                store = _store(state["evidence_paths"])
                worker = AnalysisWorker(store, directory / "analysis", limits=AnalysisLimits(max_input_chars=cfg["max_bank_chars"]))
                tools = [_module_tool(task, bank, panel, directory / "diag" / "r",
                                      report_available=arm == "agent_incentive")]
                def validate_receipts(proposal):
                    source_hash = _sha(proposal.code)
                    completed = [row for row in state["probes"] if row.get("status") == "complete" and row["source_sha256"] == source_hash]
                    if not completed:
                        raise ValueError("Before final output call run_development_probe with the EXACT final code and consume its completed learning-curve feedback. Choose already probed code if the allowance is spent; unmeasured final code cannot pass.")
                    receipt = {"completed_exact_code_probe_ids": [row["id"] for row in completed]}
                    return receipt
                harness = RewardAgentHarness(store, bank_path, round_parent["source"],
                    directory / "agent_sessions", task, arm, client=client,
                    reasoning_effort=cfg["reasoning"],
                    learner_mode=cfg["learner"], clip_abs=clip_abs(task),
                    mode="incentive" if arm == "agent_incentive" else "ordinary", analysis_worker=worker,
                    extra_tools=tools, probe_callback=probe_callback,
                    probe_budget=ProbeBudget(cfg["probe_calls"], cfg["probe_calls"] * cfg["probe_updates"] * step_size,
                                             cfg["probe_updates"] * step_size, allowed_seeds=(0,), max_calls_per_candidate=2),
                    final_validator=validate_receipts,
                    validation_id="exact_completed_probe_v1",
                    diagnostic_delivery=cfg["diagnostic_delivery"],
                    limits=HarnessLimits(max_input_chars=cfg["max_input_chars"],
                        max_bootstrap_chars=cfg["max_bootstrap_chars"], max_bank_chars=cfg["max_bank_chars"],
                        max_output_tokens=cfg["max_output_tokens"], max_model_turns=cfg["max_model_turns"],
                        max_refinements=cfg["max_refinements"]))
                live.update(harness=harness, worker=worker, candidate=record["id"])
                anchor = {"task": task_packet, "parent": _feedback(round_parent["id"], round_parent["record"]),
                          "manual_seed_scores": {str(seed): manual_records[seed]["score"] for seed in (0, 1)}}
                compacted = await _compact_if_needed(harness, client, directory / "context_compaction", cfg, anchor)
                if compacted:
                    state["compactions"].append(compacted)
                    save()
                bootstrap, excluded = _input_bootstrap(harness, state["evidence_paths"], cfg)
                _save(directory / "candidates" / record["id"] / "bootstrap.json",
                      {"included_complete_files": bootstrap, "excluded_available_files": excluded}, immutable=True)
                request = {"candidate_id": record["id"], "round": record["round"],
                    "task": task_packet, "parent": anchor["parent"],
                    "selection": "strictly higher seed-0 native task score; retain parent on ties; selected contender confirmed on seed 1",
                    "candidate_archive": [{key: value for key, value in row.items() if key in
                        {"id", "status", "score", "error", "outcome_path", "source_sha256"}} for row in state["candidates"] if row["id"] != record["id"]],
                    "excluded_bootstrap_files": excluded,
                    "operational_receipts_required": {
                        "exact_code_probe": "At least one COMPLETED real development probe of the EXACT final code, with complete curve feedback. Audit code, run probe, inspect learning and revise as needed. Maximum two probe admissions for this candidate; failed admissions consume allowance.",
                        "current_candidate_probe_limit": 2,
                        "aggregate_calls_remaining": cfg["probe_calls"] - max(len(state["probes"]), len(_sdk_probe_reservations(directory))),
                        "maximum_steps_per_probe": cfg["probe_updates"] * step_size,
                        "step_multiple": step_size,
                        "already_completed_code_hashes": [row["source_sha256"] for row in state["probes"] if row["status"] == "complete"]}}
                proposal = await harness.propose(_json(request), bootstrap_paths=bootstrap,
                    parent_diagnostic_feedback=round_feedback)
            source = proposal.code
            record.update(source=source, source_sha256=_sha(source), proposal=proposal.model_dump())
            save()
            if harness is not None:
                harness.validate_final(proposal)
            compile_shaping(source)
            audit = audit_candidate(round_parent["source"], source, bank, clip_abs(task), cfg["learner"])
            if not audit["effective_for_learner"]:
                raise ValueError("Candidate has no changed learner signal on the common recorded bank")
            record.update(status="proposed", source=source, source_sha256=_sha(source),
                          proposal=proposal.model_dump(), common_semantic_audit=audit)
            save()
        except Exception as exc:
            record.update(status="failed", failure_stage="proposal_or_validity",
                          error=type(exc).__name__ + ": " + str(exc))
            save()
        finally:
            live.update(harness=None, worker=None, candidate=None)
            if harness is not None:
                harness.close()

    def archive_candidate(record):
        path = directory / "archive" / "candidate_outcomes" / (record["id"] + ".json")
        _save(path, _ordinary({key: value for key, value in record.items() if key != "outcome_path"}), immutable=True)
        record["outcome_path"] = _relative(path)
        if record["outcome_path"] not in state["evidence_paths"]:
            state["evidence_paths"].append(record["outcome_path"])
        save()

    for round_index in range(1, cfg["rounds"] + 1):
        round_parent = dict(incumbent)
        round_feedback = None
        if cfg["diagnostic_delivery"] == "automatic_parent_v1" and arm != "eureka_pattern":
            round_feedback = _automatic_parent_feedback(task, round_parent["source"], bank, panel,
                directory, round_index, report_available=arm == "agent_incentive")
        count = cfg["static_candidates"] if arm == "eureka_pattern" else cfg["agent_candidates"]
        frozen_paths, frozen_feedback = list(state["evidence_paths"]), list(state["feedback_paths"])
        frozen_outcomes = [_ordinary(row) for row in state["candidates"] if row.get("round", 0) < round_index]
        records = []
        for slot in range(count):
            candidate_id = f"r{round_index}_c{slot}"
            record = next((row for row in state["candidates"] if row["id"] == candidate_id), None)
            if record is None:
                record = {"id": candidate_id, "round": round_index, "slot": slot, "status": "new"}
                state["candidates"].append(record)
                save()
            if record.get("parent_source_sha256") not in {None, _sha(round_parent["source"])}:
                raise ValueError("Saved candidate parent changed on resume")
            records.append(record)
        async def screen(record):
            if record["status"] in {"proposed", "training"}:
                record["status"] = "training"
                save()
                try:
                    summary = await train(record["source"], directory / "training" / record["id"], 0, cfg["iterations"], "candidate")
                    return {"summary": summary}
                except Exception as exc:
                    return {"error": type(exc).__name__ + ": " + str(exc)}
            return None

        def consume(record, outcome):
            if outcome is not None:
                if "summary" in outcome:
                    summary = outcome["summary"]
                    archived = _archive_job(summary, record["source"], directory / "archive" / record["id"])
                    add_archive(archived)
                    record.update(status="complete", score=archived["score"], summary=summary,
                                  curve=archived["curve"], archive_record=archived)
                    save()
                else:
                    record.update(status="failed", failure_stage="policy_training", error=outcome["error"])
                    save()
            if record["status"] in {"complete", "failed"}:
                archive_candidate(record)

        if arm == "eureka_pattern":
            # Freeze round inputs before all independent one-call generations,
            # then submit every valid screen concurrently. Publish results in
            # record order, so completion timing cannot alter ties or reflection.
            await asyncio.gather(*(generate(record, round_parent, frozen_paths, frozen_feedback, frozen_outcomes)
                                   for record in records))
            screened = await asyncio.gather(*(screen(record) for record in records))
            for record, outcome in zip(records, screened):
                consume(record, outcome)
        else:
            for record in records:
                await generate(record, round_parent, frozen_paths, frozen_feedback, frozen_outcomes)
                consume(record, await screen(record))
        # A parent changes only between rounds, with strict improvement required.
        for record in records:
            if record["status"] == "complete" and record["score"] > incumbent["record"]["score"]:
                incumbent = {"id": record["id"], "source": record["source"], "record": record["archive_record"]}
    manual_mean = (manual_records[0]["score"] + manual_records[1]["score"]) / 2
    selected, confirmation, contender_mean = "manual", None, manual_mean
    if incumbent["id"] != "manual":
        try:
            confirmation = await train(incumbent["source"], directory / "confirmation" / "seed_1", 1,
                                       cfg["iterations"], "confirmation")
            record = _archive_job(confirmation, incumbent["source"], directory / "archive" / "confirmation_seed_1")
            add_archive(record)
            contender_mean = (incumbent["record"]["score"] + record["score"]) / 2
            if contender_mean > manual_mean:
                selected = incumbent["id"]
        except Exception as exc:
            confirmation = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}
    source = incumbent["source"] if selected != "manual" else manual_records[0]["source"]
    candidate_max = cfg["rounds"] * (cfg["static_candidates"] if arm == "eureka_pattern" else cfg["agent_candidates"]) * cfg["iterations"] * step_size
    probe_max = 0 if arm == "eureka_pattern" else cfg["probe_calls"] * cfg["probe_updates"] * step_size
    sdk_reservations = _sdk_probe_reservations(directory)
    stage_usage = {"maximum_candidate_steps": candidate_max, "maximum_probe_steps": probe_max,
        "maximum_search_allocation": candidate_max + probe_max,
        "candidate_admitted_steps": sum(row["allocated_steps"] for row in state["training_jobs"] if row["stage"] == "candidate"),
        "probe_admitted_steps": max(sum(row["allocated_steps"] for row in state["probes"]),
                                    sum(row["steps"] for row in sdk_reservations)),
        "probe_calls_admitted": max(len(state["probes"]), len(sdk_reservations)),
        "sdk_probe_reservations": sdk_reservations,
        "confirmation_admitted_steps": sum(row["allocated_steps"] for row in state["training_jobs"] if row["stage"] == "confirmation"),
        "actual_recorded_steps_by_stage": {stage: sum(_actual_steps(ROOT / row["directory"]) for row in state["training_jobs"] if row["stage"] == stage)
                                            for stage in ("candidate", "probe", "confirmation")},
        "actual_step_limitation": "Counts completed update rows from all retained attempts; an interrupted unlogged partial rollout is not reconstructed.",
        "model_usage": _model_usage(directory), "probe_records": state["probes"],
        "failures": [{"id": row["id"], "stage": row.get("failure_stage"), "error": row.get("error")}
                     for row in state["candidates"] if row["status"] == "failed"]}
    result = {"source": source, "source_sha256": _sha(source), "arm": arm,
        "selected_candidate": selected, "seed0_contender": incumbent["id"],
        "manual_development_scores": {"0": manual_records[0]["score"], "1": manual_records[1]["score"]},
        "contender_seed0_score": incumbent["record"]["score"],
        "contender_two_seed_mean": contender_mean, "manual_two_seed_mean": manual_mean,
        "confirmation": confirmation, "protocol_label": cfg["protocol_label"],
        "selection_rule": "Strictly best seed-0 task score including manual; retain existing parent on exact ties. Confirm selected contender on seed 1; choose it only if its two-seed mean strictly exceeds the same fixed manual parent. Otherwise retain manual.",
        "final_seeds_used": [], "stage_usage": stage_usage, "archive_directory": _relative(directory / "archive"),
        "recorded_bank": bank_path, "recorded_bank_transitions": len(bank["transitions"])}
    if cfg["diagnostic_delivery"] == "automatic_parent_v1":
        result.update(diagnostic_delivery=cfg["diagnostic_delivery"], search_directory=_relative(directory))
    _save(directory / "selection.json", result)
    _save_bytes(directory / "selected_reward.py", source.encode("utf-8"), immutable=True)
    return result
