"""Persistent reward engineer using the OpenAI Agents SDK.

This module never creates a client, reads credentials, or starts training by
itself. A controller supplies the client, explicit EvidenceStore, recorded bank,
and (optionally) a budgeted development-probe callback. It retains the existing
bounded reward DSL: evidence access and semantic auditing do not make this a
general coding agent, and an observed-bank audit is not a causal incentive proof.
Sessions are complete and uncompacted. Bounds fail instead of dropping history.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Optional, Sequence

from agents import Agent, ModelSettings, OpenAIResponsesModel, RunConfig, RunHooks, Runner, SQLiteSession, function_tool
from agents.exceptions import MaxTurnsExceeded
from openai.types.shared import Reasoning
from pydantic import BaseModel, Field

from .audit import audit_candidate
from .evidence import EvidenceStore
from .incentive_audit import digest as diagnostic_digest
from .settings import MODEL, MODEL_FINGERPRINT, DEFAULT_REASONING, check_reasoning


COMMON_INSTRUCTIONS = """You are a capable reward engineer for scenario-specific cooperative MARL.
Read the task, environment/reward/learner source, complete selected bootstrap
records and paged development records. Use numerical analyses when enabled to
test learning or reward hypotheses on complete recorded data, not just final
summaries. Inspect learning curves, task return, component scale/activation,
failed candidates, task throughput and reward farming. Propose code, explain the
failure it addresses, and predict a concrete measurable change for development
testing. Inspect the actual learner and preserve the supplied reward interface.
Use audit_reward_program on the exact final code. It must change the signal
consumed by the configured learner on the nonempty recorded bank. This common
semantic validity gate is necessary but does not establish learning improvement.
Controller-enabled development probes return measured learning feedback; use
that feedback to repair remaining problems within their declared allowance.
There is no held-out evaluation, arbitrary filesystem discovery or shell.
The bounded candidate_shaping reward DSL remains in force. Optional numerical
analysis executes restricted Python in an isolated worker; it does not expand
the reward language. Cite supplied evidence paths and exact hashes. Return the
structured proposal only after the exact code passes its semantic audit.
"""
MATCHED_INSTRUCTIONS = COMMON_INSTRUCTIONS + """
Use the supplied task, code, learning and component feedback to state a concrete
reward or learning failure hypothesis, a repair, and an expected measurable
change. The shared output field incentive_failure_hypothesis names this general
hypothesis; it does not require a particular mechanism or diagnostic.
Reason about reward farming, inactive terms, clipping, task throughput, and
credit. Agent-specific redistribution with an unchanged team sum is ineffective
for a team learner. An observed signal change is not proof of improvement.
The optional request_diagnostic_report tool requests additional descriptive
feedback for exact reward code. Its content may be unavailable. Availability,
use of that tool, and any diagnostic value do not determine candidate eligibility.
Both the exact-code semantic audit and a completed controller-enabled probe of
the exact final code are required. Inspect the completed learning feedback before
returning the structured proposal. Do not claim success from syntax acceptance,
one replay audit, or an untested behavioral hypothesis.
"""
# Both agent configurations use the same instructions.
ORDINARY_INSTRUCTIONS = MATCHED_INSTRUCTIONS
INSTRUCTIONS = MATCHED_INSTRUCTIONS


def source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(exclude_none=False))
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    raise TypeError("Unsupported JSON record type: " + type(value).__name__)


def _json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


class EvidenceReference(BaseModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class RewardProposal(BaseModel):
    code: str = Field(min_length=1)
    incentive_failure_hypothesis: str = Field(min_length=12)
    evidence: list[EvidenceReference] = Field(min_length=1)
    expected_measurable_change: str = Field(min_length=12)


@dataclass(frozen=True)
class HarnessLimits:
    max_input_chars: int = 1_500_000
    max_bootstrap_chars: int = 800_000
    max_bank_chars: int = 32_000_000
    max_tool_output_chars: int = 256_000
    max_output_tokens: int = 16_000
    max_model_turns: int = 12
    max_refinements: int = 2

    def __post_init__(self):
        values = asdict(self)
        refinements = values.pop("max_refinements")
        if (any(type(v) is not int or v < 1 for v in values.values())
                or type(refinements) is not int or refinements < 0):
            raise ValueError("Harness limits must be positive integers; max_refinements can be zero")


@dataclass(frozen=True)
class ProbeBudget:
    """Aggregate limits shared by all resumptions of one study/arm.

    Steps are steps_per_seed * number of distinct seeds; failed admitted calls
    consume their reservation too. The callback must honor this exact allowance.
    """
    max_calls: int
    max_total_steps: int
    max_steps_per_seed: int
    allowed_seeds: tuple[int, ...] = (0, 1)
    max_calls_per_candidate: Optional[int] = None

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (
                self.max_calls, self.max_total_steps, self.max_steps_per_seed)):
            raise ValueError("Probe limits must be positive integers")
        if not self.allowed_seeds or any(type(s) is not int for s in self.allowed_seeds):
            raise ValueError("Explicit integer development seeds are required")
        if len(set(self.allowed_seeds)) != len(self.allowed_seeds):
            raise ValueError("Development seeds must be unique")
        if self.max_calls_per_candidate is not None and (type(self.max_calls_per_candidate) is not int or self.max_calls_per_candidate < 1):
            raise ValueError("Per-candidate probe cap must be a positive integer")


class FinalProposalRejected(ValueError):
    pass


class _TrackedSQLiteSession(SQLiteSession):
    """Close connections opened by SDK asyncio.to_thread workers on Windows."""
    def __init__(self, *args, **kwargs):
        self._connections = {}
        self._connections_lock = threading.Lock()
        self._closed = False
        super().__init__(*args, **kwargs)

    def _get_connection(self):
        with self._connections_lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            connection = super()._get_connection()
            self._connections[id(connection)] = connection
            return connection

    def close(self):
        with self._connections_lock:
            for connection in self._connections.values():
                connection.close()
            self._connections.clear()
            self._closed = True


class _LocalHooks(RunHooks):
    def __init__(self, owner):
        self.owner = owner

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.owner._check_input(input_items, system_prompt)
        self.owner._log("llm_start", instructions=system_prompt, input_items=input_items)
        self.owner._record_parent_delivery(input_items)
        self.owner._mark_bootstrap_exposure(input_items)

    async def on_llm_end(self, context, agent, response):
        self.owner._log("llm_end", response=response, accumulated_usage=context.usage)

    async def on_tool_start(self, context, agent, tool):
        self.owner._log("tool_start", name=tool.name,
                        call_id=getattr(context, "tool_call_id", None),
                        arguments=getattr(context, "tool_arguments", None))

    async def on_tool_end(self, context, agent, tool, result):
        self.owner._log("tool_end", name=tool.name, result=result)


class _ObservedResponsesModel(OpenAIResponsesModel):
    """Observe native response metadata omitted by pinned ModelResponse.

    This deliberately small protected-method override is tied to SDK 0.8.4 and
    covered by the mocked HTTP transport test. Recheck it on an SDK upgrade.
    """
    def __init__(self, client, owner):
        super().__init__(model=MODEL, openai_client=client)
        self.owner = owner

    async def _fetch_response(self, *args, **kwargs):
        response = await super()._fetch_response(*args, **kwargs)
        if hasattr(response, "output"):
            self.owner._log("native_response", response_id=getattr(response, "id", None),
                            model_fingerprint=MODEL_FINGERPRINT,
                            status=getattr(response, "status", None),
                            effective_reasoning=getattr(response, "reasoning", None),
                            incomplete_details=getattr(response, "incomplete_details", None),
                            output=response.output, usage=getattr(response, "usage", None))
            status = getattr(response, "status", None)
            if status in {"failed", "incomplete", "cancelled"}:
                raise RuntimeError("Model response did not complete: " + str(status))
        return response


class RewardAgentHarness:
    """One serialized study/arm session with immutable evidence per instance.

    Resume by constructing another instance with the same output_root/study/arm.
    The parent source and evidence manifest are supplied anew in each turn; the
    existing full conversation is retained. Separate arms get separate databases.
    A probe callback receives keyword arguments source, source_sha256,
    steps_per_seed, seeds, study_id, and arm and returns JSON-compatible records.
    It must enforce its own process/resource/time isolation. This harness never
    assumes a callback's claimed outcomes are independently verified.
    """
    def __init__(self, evidence_store: EvidenceStore, bank_path: str, parent_source: str,
                 output_root: str | Path, study_id: str, arm: str, *, client,
                 learner_mode: str = "team", clip_abs: float = 8.0,
                 limits: Optional[HarnessLimits] = None,
                 probe_callback: Optional[Callable[..., Any]] = None,
                 probe_budget: Optional[ProbeBudget] = None,
                 mode: str = "incentive", analysis_worker=None,
                 extra_tools: Sequence[Any] = (),
                 final_validator: Optional[Callable[[RewardProposal], Any]] = None,
                 validation_id: Optional[str] = None,
                 reasoning_effort: str = DEFAULT_REASONING,
                 diagnostic_delivery: str = "optional_tool_v1"):
        for label in (study_id, arm):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", label):
                raise ValueError("Use simple nonempty study/arm identifiers")
        if (probe_callback is None) != (probe_budget is None):
            raise ValueError("Probe callback and explicit budget must be supplied together")
        if mode not in {"ordinary", "incentive"}:
            raise ValueError("Harness mode must be ordinary or incentive")
        if (final_validator is None) != (validation_id is None) or (validation_id is not None and not validation_id):
            raise ValueError("Final validator and nonempty protocol validation_id must be supplied together")
        self.final_validator, self.validation_id = final_validator, validation_id
        self.reasoning_effort = check_reasoning(reasoning_effort)
        self._candidate_probe_admissions = 0
        self.mode = mode
        self.instructions = MATCHED_INSTRUCTIONS
        if diagnostic_delivery not in {"optional_tool_v1", "automatic_parent_v1"}:
            raise ValueError("Unknown diagnostic delivery protocol")
        self.diagnostic_delivery = diagnostic_delivery
        self._pending_parent_delivery = None
        if diagnostic_delivery == "automatic_parent_v1":
            self.instructions += ("\nThe controller supplies a round_parent_diagnostic slot for the exact current "
                "parent in every candidate's initial input. Its report may be empty. When present, use it as "
                "finite descriptive evidence for a testable repair hypothesis, not as a success score. "
                "Candidate eligibility and measured-learning requirements are unchanged.\n")
        self.analysis_worker = analysis_worker
        self.extra_tools = list(extra_tools)
        extra_names = [getattr(tool, "name", None) for tool in self.extra_tools]
        if any(not isinstance(name, str) or not name for name in extra_names) or len(extra_names) != len(set(extra_names)):
            raise ValueError("Extra tools need unique explicit names")
        self.store, self.bank_path, self.parent_source = evidence_store, bank_path, parent_source
        self.study_id, self.arm = study_id, arm
        self.learner_mode, self.clip_abs = learner_mode, clip_abs
        self.limits = limits or HarnessLimits()
        self.probe_callback, self.probe_budget = probe_callback, probe_budget
        self.directory = Path(output_root).resolve() / study_id / arm
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        self.manifest = evidence_store.index()
        self.entries = {entry["path"]: entry for entry in self.manifest["files"]}
        if self.entries.get(bank_path, {}).get("kind") != "development":
            raise ValueError("Recorded bank must be explicitly allowlisted development evidence")
        bank_record = self._read_full(bank_path, self.limits.max_bank_chars)
        if Path(bank_path).suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in bank_record["content"].splitlines() if line.strip()]
            if not rows or not isinstance(rows[0], dict) or "transitions" in rows[0]:
                raise ValueError("JSONL bank needs one metadata header followed by transitions")
            self.bank = {**rows[0], "transitions": rows[1:]}
        else:
            self.bank = json.loads(bank_record["content"])
        if (self.bank.get("provenance", {}).get("kind") != "recorded_transitions"
                or self.bank.get("provenance", {}).get("split") != "development"
                or not self.bank.get("transitions")):
            raise ValueError("Nonempty recorded development transitions are required")
        # Validate provenance/schema and the parent before exposing any tool.
        baseline_audit = audit_candidate(parent_source, parent_source, self.bank,
                                         clip_abs=clip_abs, learner_mode=learner_mode)
        self.audit_context = source_sha256(_json({"parent": source_sha256(parent_source),
            "bank": bank_record["sha256"], "learner_mode": learner_mode, "clip_abs": clip_abs}))
        self.bank_sha256 = baseline_audit["bank_sha256"]
        identity = {"study_id": study_id, "arm": arm, "model_fingerprint": MODEL_FINGERPRINT,
                    "reasoning_effort": self.reasoning_effort, "reasoning_context": "all_turns",
                    "probe_budget": _plain(probe_budget), "protocol_schema_version": 1,
                    "instructions_sha256": source_sha256(self.instructions),
                    "harness_source_sha256": source_sha256(Path(__file__).read_text(encoding="utf-8")),
                    "learner_mode": learner_mode, "clip_abs": clip_abs,
                    "limits": asdict(self.limits), "mode": mode,
                    "extra_tool_names": sorted(extra_names),
                    "analysis_enabled": analysis_worker is not None,
                    "analysis_limits": _plain(getattr(analysis_worker, "limits", None)),
                    "analysis_implementation_sha256": getattr(analysis_worker, "implementation_sha256", None),
                    "final_validator_enabled": final_validator is not None,
                    "validation_id": validation_id}
        identity["diagnostic_delivery"] = diagnostic_delivery
        identity_path = self.directory / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text("utf-8")) != identity:
            raise ValueError("Session identity/budget changed; choose another study/arm")
        if not identity_path.exists():
            identity_path.write_text(_json(identity), encoding="utf-8")
        self.database = self.directory / "session.sqlite3"
        self.session = _TrackedSQLiteSession(study_id + "/" + arm, self.database)
        self._lock = asyncio.Lock()
        self._init_ledger()
        self.tools = self._make_tools()
        if set(extra_names).intersection(tool.name for tool in self.tools):
            raise ValueError("Extra tool names collide with common harness tools")
        self.tools.extend(self.extra_tools)
        self.agent = Agent(name="RewardEngineer", instructions=self.instructions,
            model=_ObservedResponsesModel(client, self),
            model_settings=ModelSettings(reasoning=Reasoning(effort=self.reasoning_effort, context="all_turns"),
                response_include=["reasoning.encrypted_content"], store=False,
                parallel_tool_calls=False, max_tokens=self.limits.max_output_tokens,
                truncation="disabled"),
            output_type=RewardProposal, tools=self.tools, tool_use_behavior="run_llm_again")
        self.hooks = _LocalHooks(self)
        self._log("harness_open", identity=identity, evidence=self.manifest,
                  audit_context=self.audit_context, bank_sha256=self.bank_sha256,
                  limits=asdict(self.limits), runtime_scope=__doc__)

    def _log(self, event: str, **payload):
        record = {"event": event, "time_unix": time.time(), "study_id": self.study_id,
                  "arm": self.arm, **payload}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(_json(record) + "\n")

    def _record_parent_delivery(self, items):
        pending = self._pending_parent_delivery
        if pending is None or pending["logged"]:
            return
        for item in reversed(items):
            if item.get("role") != "user" or not isinstance(item.get("content"), str):
                continue
            try:
                packet = json.loads(item["content"])
            except ValueError:
                continue
            if not isinstance(packet, dict) or packet.get("generation") != pending["generation"]:
                continue
            feedback = packet.get("round_parent_diagnostic")
            if (diagnostic_digest(feedback) != pending["feedback_sha256"]
                    or source_sha256(packet["parent_reward"]) != feedback["parent_source_sha256"]):
                raise ValueError("Actual parent diagnostic input differs from its prepared payload")
            self._log("parent_diagnostic_delivery", generation=pending["generation"],
                parent_source_sha256=feedback["parent_source_sha256"], context_sha256=feedback["context_sha256"],
                feedback_sha256=pending["feedback_sha256"], report_present=feedback["report"] is not None,
                report_sha256=diagnostic_digest(feedback["report"]) if feedback["report"] is not None else None,
                input_sha256=source_sha256(item["content"]))
            pending["logged"] = True
            return
        raise ValueError("Current exact parent diagnostic was not present in the model input")

    def _check_input(self, items, instructions=None):
        if instructions is None:
            instructions = self.instructions
        count = len(_json(items)) + len(instructions or "")
        if count > self.limits.max_input_chars:
            raise ValueError("Full input exceeds max_input_chars; nothing was truncated")

    def _bounded_output(self, report: Any) -> str:
        result = _json(report)
        if len(result) > self.limits.max_tool_output_chars:
            raise ValueError("Tool result exceeds bound; request a smaller exact page")
        return result

    def _read_full(self, path: str, max_chars: int) -> dict:
        if path not in self.entries:
            raise ValueError("Path is outside the explicit evidence manifest")
        # Controller-side loading checks the whole immutable file once. Model
        # read tools continue to use bounded pages. Loading a bank is not an
        # instruction to inject all of its rows into the model context.
        return self.store.read_full(path, max_chars=max_chars)

    def _init_ledger(self):
        with self._ledger() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS semantic_audits (context TEXT, sha TEXT, report TEXT, PRIMARY KEY(context,sha))")
            conn.execute("CREATE TABLE IF NOT EXISTS probe_reservations (id INTEGER PRIMARY KEY, steps INTEGER NOT NULL, sha TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS evidence_exposure (path TEXT, sha TEXT, start INTEGER, end INTEGER, PRIMARY KEY(path,sha,start,end))")

    @contextmanager
    def _ledger(self):
        connection = sqlite3.connect(str(self.database))
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _mark_exposed(self, page: dict):
        entry = self.entries.get(page.get("path"))
        if entry is None or entry["sha256"] != page.get("sha256"):
            raise ValueError("Exposed evidence does not match this manifest")
        with self._ledger() as conn:
            conn.execute("INSERT OR IGNORE INTO evidence_exposure VALUES (?,?,?,?)",
                         (page["path"], page["sha256"], page["start_line"], page["end_line"]))

    def _mark_bootstrap_exposure(self, items):
        # Only the harness's top-level packet exposes bootstrap records. A path
        # appearing in the manifest or in request prose is not treated as a read.
        for item in items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if item.get("role") != "user" or not isinstance(content, str):
                continue
            try:
                packet = json.loads(content)
            except (ValueError, TypeError):
                continue
            if isinstance(packet, dict) and "evidence_manifest" in packet:
                for page in packet.get("bootstrap_records", []):
                    self._mark_exposed(page)

    def _audit(self, code: str) -> dict:
        # EvidenceStore rechecks exact bytes and access policy on every read.
        self.store.read(self.bank_path, 1, 1)
        report = audit_candidate(self.parent_source, code, self.bank,
                                 clip_abs=self.clip_abs, learner_mode=self.learner_mode)
        if report.get("candidate_source_sha256") != source_sha256(code):
            raise ValueError("Audit returned an inconsistent candidate hash")
        self._bounded_output(report)
        with self._ledger() as conn:
            conn.execute("INSERT OR REPLACE INTO semantic_audits VALUES (?,?,?)",
                         (self.audit_context, source_sha256(code), _json(report)))
        self._log("semantic_audit", report=report, audit_context=self.audit_context)
        return report

    def _reserve_probe(self, code: str, steps_per_seed: int, seeds: list[int]):
        budget = self.probe_budget
        if budget is None:
            raise ValueError("No probe budget is enabled")
        if budget.max_calls_per_candidate is not None and self._candidate_probe_admissions >= budget.max_calls_per_candidate:
            raise ValueError("Per-candidate development probe admission limit exhausted")
        if (type(steps_per_seed) is not int or not 1 <= steps_per_seed <= budget.max_steps_per_seed
                or not seeds or any(type(seed) is not int for seed in seeds)
                or len(seeds) != len(set(seeds))
                or not set(seeds).issubset(budget.allowed_seeds)):
            raise ValueError("Probe steps/seeds are outside the explicit development budget")
        steps = steps_per_seed * len(seeds)
        with self._ledger() as conn:
            conn.execute("BEGIN IMMEDIATE")
            calls, used = conn.execute("SELECT COUNT(*), COALESCE(SUM(steps),0) FROM probe_reservations").fetchone()
            if calls + 1 > budget.max_calls or used + steps > budget.max_total_steps:
                raise ValueError("Aggregate development probe budget exhausted")
            conn.execute("INSERT INTO probe_reservations (steps,sha) VALUES (?,?)", (steps, source_sha256(code)))
        self._candidate_probe_admissions += 1
        self._log("probe_reserved", source_sha256=source_sha256(code), steps=steps, seeds=seeds)

    def _make_tools(self):
        def read_kind(path, start_line, max_lines, kind):
            if self.entries.get(path, {}).get("kind") != kind:
                raise ValueError("Path has the wrong evidence kind or is not allowlisted")
            page = self.store.read(path, start_line, max_lines)
            rendered = self._bounded_output(page)
            self._log("evidence_read", page=page)
            self._mark_exposed(page)
            return rendered

        @function_tool
        def read_source(path: str, start_line: int = 1, max_lines: int = 100) -> str:
            """Read an exact page of an allowlisted source/specification file.

            Bounds are explicit; use has_more and end_line to request the next page.
            """
            return read_kind(path, start_line, max_lines, "source")

        @function_tool
        def read_training_record(path: str, start_line: int = 1, max_lines: int = 100) -> str:
            """Read an exact page of an allowlisted development training record.

            Complete records remain available by pagination; there is no summary-only substitute.
            """
            return read_kind(path, start_line, max_lines, "development")

        @function_tool
        def audit_reward_program(code: str) -> str:
            """Audit exact reward code on the recorded development bank and learner signal.

            A final program must have effective_for_learner=true; this is not a learning guarantee.
            """
            return self._bounded_output(self._audit(code))

        tools = [read_source, read_training_record, audit_reward_program]
        if self.analysis_worker is not None:
            @function_tool
            async def analyze_recorded_data(code: str, paths: list[str]) -> str:
                """Execute model-written numerical Python on complete allowlisted development data.

                Assign result using records[path] (metadata plus parsed data) or data[path]
                (parsed data only). CSV data is a list of dictionaries; component JSON cells
                are parsed. JSONL transition banks expose data[path]['transitions']. NumPy
                statistics, numeric arrays, small functions, loops and comprehensions are
                supported. No imports, filesystem, network, reflection or process APIs.
                Execution occurs in a credential-free subprocess with CPU/memory/time and
                output bounds. Returns exact code, evidence hashes and numerical results.
                """
                if not paths or len(paths) != len(set(paths)):
                    raise ValueError("Request unique explicit development paths")
                for path in paths:
                    if self.entries.get(path, {}).get("kind") != "development":
                        raise ValueError("Analysis path is outside this arm's development manifest")
                    self.store.read(path, 1, 1)
                report = await self.analysis_worker.arun(code, paths)
                rendered = self._bounded_output(report)
                for record in report.get("evidence", []):
                    if record.get("path") not in paths or self.entries[record["path"]]["sha256"] != record.get("sha256"):
                        raise ValueError("Numerical analysis provenance differs from the visible manifest")
                if report.get("ok"):
                    for path in paths:
                        entry = self.entries[path]
                        self._mark_exposed({**entry, "start_line": 1, "end_line": entry["total_lines"]})
                self._log("numerical_analysis", report=report)
                return rendered
            tools.append(analyze_recorded_data)
        if self.probe_callback is not None:
            @function_tool
            async def run_development_probe(code: str, steps_per_seed: int, seeds: list[int]) -> str:
                """Run a controller-supplied development probe inside the declared aggregate budget.

                Steps and unique seeds must satisfy the controller allowance. Failed admitted calls
                consume budget. The exact code must first pass a semantic audit tool call.
                """
                self._require_audit(code)
                self._reserve_probe(code, steps_per_seed, seeds)
                result = self.probe_callback(source=code, source_sha256=source_sha256(code),
                    steps_per_seed=steps_per_seed, seeds=seeds, study_id=self.study_id, arm=self.arm)
                if inspect.isawaitable(result):
                    result = await result
                rendered = self._bounded_output(result)
                self._log("probe_result", source_sha256=source_sha256(code), result=result)
                return rendered
            tools.append(run_development_probe)
        return tools

    def _require_audit(self, code: str) -> dict:
        with self._ledger() as conn:
            row = conn.execute("SELECT report FROM semantic_audits WHERE context=? AND sha=?",
                               (self.audit_context, source_sha256(code))).fetchone()
        if row is None:
            raise FinalProposalRejected("Exact final code has not passed the semantic audit tool")
        report = json.loads(row[0])
        if (report.get("effective_for_learner") is not True
                or report.get("bank_sha256") != self.bank_sha256
                or report.get("candidate_source_sha256") != source_sha256(code)
                or report.get("parent_source_sha256") != source_sha256(self.parent_source)):
            raise FinalProposalRejected("Exact code is ineffective or has inconsistent audit provenance")
        return report

    def validate_final(self, proposal: RewardProposal) -> dict:
        """Gate final output against an earlier tool audit, then recompute it."""
        self._require_audit(proposal.code)
        report = audit_candidate(self.parent_source, proposal.code, self.bank,
                                 clip_abs=self.clip_abs, learner_mode=self.learner_mode)
        self.store.read(self.bank_path, 1, 1)
        if report.get("effective_for_learner") is not True or report.get("bank_sha256") != self.bank_sha256:
            raise FinalProposalRejected("Final semantic re-audit did not pass")
        for reference in proposal.evidence:
            entry = self.entries.get(reference.path)
            if entry is None or entry["sha256"] != reference.sha256:
                raise FinalProposalRejected("Evidence citation does not match the explicit manifest")
            with self._ledger() as conn:
                exposed = conn.execute("SELECT 1 FROM evidence_exposure WHERE path=? AND sha=? LIMIT 1",
                                       (reference.path, reference.sha256)).fetchone()
            if not exposed:
                raise FinalProposalRejected("Cited evidence has not been exposed through bootstrap input or a read tool")
            self.store.read(reference.path, 1, 1)
        if self.final_validator is not None:
            receipt = self.final_validator(proposal)
            if inspect.isawaitable(receipt):
                raise FinalProposalRejected("Final validator must be synchronous")
            if receipt is False:
                raise FinalProposalRejected("Controller final receipt validation failed")
            self._log("controller_final_validation", validation_id=self.validation_id,
                      source_sha256=source_sha256(proposal.code), receipt=receipt)
        return report

    async def propose(self, request: str, bootstrap_paths: Sequence[str] = (),
                      parent_diagnostic_feedback: Optional[dict] = None) -> RewardProposal:
        """Continue one candidate within a shared bounded segment allowance.

        Bootstrap file contents are fully rendered into the actual input. The
        complete history is retained after a rejected final or a segment's
        MaxTurnsExceeded. Both consume the SAME max_refinements+1 segments; each
        segment has at most max_model_turns model calls. Only a short new input
        is appended on continuation; the SDK reads the existing SQLite history
        once, without embedding the original packet/transcript in that new input.
        """
        async with self._lock:
            bootstrap = [self._read_full(path, self.limits.max_bootstrap_chars) for path in bootstrap_paths]
            if len(_json(bootstrap)) > self.limits.max_bootstrap_chars:
                raise ValueError("Combined bootstrap exceeds bound; nothing was truncated")
            packet = {"request": request, "parent_reward": self.parent_source,
                      "evidence_manifest": self.manifest, "bootstrap_records": bootstrap,
                      "recorded_bank": self.entries[self.bank_path],
                      "learner_mode": self.learner_mode, "clip_abs": self.clip_abs,
                       "interface": "matched_reward_search_v1",
                      "probe_budget": _plain(self.probe_budget),
                      "runtime_scope": "bounded reward DSL; replay audit is not causal validation; no default training or shell"}
            if self.diagnostic_delivery == "automatic_parent_v1":
                feedback = parent_diagnostic_feedback
                generation_request = json.loads(request)
                if (not isinstance(feedback, dict) or feedback.get("schema_version") != 1
                        or feedback.get("scope") != "round_parent"
                        or feedback.get("parent_source_sha256") != source_sha256(self.parent_source)
                        or feedback.get("round") != generation_request.get("round")
                        or (feedback.get("report") is not None) != (self.mode == "incentive")
                        or not re.fullmatch(r"[a-f0-9]{64}", feedback.get("context_sha256", ""))
                        or (feedback.get("report") is not None and
                            (feedback["report"].get("source_sha256") != source_sha256(self.parent_source)
                             or feedback["report"].get("panel_sha256", feedback["report"].get("bank_sha256")) != feedback["context_sha256"]))):
                    raise ValueError("Automatic delivery requires the exact attributed current parent feedback")
                generation = {"candidate_id": generation_request["candidate_id"], "round": generation_request["round"]}
                packet.update(generation=generation, round_parent_diagnostic=feedback)
                self._pending_parent_delivery = {"generation": generation,
                    "feedback_sha256": diagnostic_digest(feedback), "logged": False}
            elif parent_diagnostic_feedback is not None:
                raise ValueError("Parent feedback is only allowed in the declared automatic protocol")
            next_input = _json(packet)
            for refinement in range(self.limits.max_refinements + 1):
                self._check_input((await self.session.get_items()) + [{"role": "user", "content": next_input}])
                try:
                    result = await Runner.run(self.agent, next_input, session=self.session,
                        hooks=self.hooks, max_turns=self.limits.max_model_turns,
                        run_config=RunConfig(tracing_disabled=True, workflow_name="incentive-reward-design"))
                except MaxTurnsExceeded as exc:
                    run_data = getattr(exc, "run_data", None)
                    wrapper = getattr(run_data, "context_wrapper", None)
                    self._log("max_turns_exceeded", error_type=type(exc).__name__, error=str(exc),
                        segment=refinement + 1, maximum_segments=self.limits.max_refinements + 1,
                        max_turns_per_segment=self.limits.max_model_turns,
                        remaining_segments=self.limits.max_refinements - refinement,
                        usage=getattr(wrapper, "usage", None),
                        response_ids=[getattr(response, "response_id", None)
                                      for response in getattr(run_data, "raw_responses", [])],
                        completed_new_items=len(getattr(run_data, "new_items", [])),
                        persisted_session_items=len(await self.session.get_items()))
                    if refinement == self.limits.max_refinements:
                        exhausted = MaxTurnsExceeded(
                            "Candidate exhausted " + str(self.limits.max_refinements + 1)
                            + " bounded segments of at most " + str(self.limits.max_model_turns)
                            + " model turns; complete SQLite history, tool results and budget ledgers are preserved")
                        exhausted.run_data = run_data
                        raise exhausted from exc
                    next_input = _json({"continue_existing_candidate":
                        "The previous segment reached its model-turn limit. Continue from the stored conversation and completed tool results. Do not repeat completed training probes. Finish the current candidate using existing evidence and receipts; request another probe only if its code and remaining allowance require it."})
                    continue
                proposal = result.final_output
                if not isinstance(proposal, RewardProposal):
                    proposal = RewardProposal.model_validate(proposal)
                try:
                    report = self.validate_final(proposal)
                except ValueError as exc:
                    self._log("final_rejected", reason=str(exc), proposal=proposal, refinement=refinement,
                              segment=refinement + 1)
                    if refinement == self.limits.max_refinements:
                        raise FinalProposalRejected(str(exc)) from exc
                    next_input = _json({"repair_required": str(exc), "instruction":
                        "Inspect recorded evidence, repair code if necessary, call the exact semantic audit, then return the proposal."})
                    continue
                self._log("proposal_accepted", proposal=proposal, semantic_audit=report,
                          usage=result.context_wrapper.usage, refinement=refinement,
                          segment=refinement + 1)
                return proposal
            raise AssertionError("Unreachable refinement loop")

    def close(self):
        self.session.close()
