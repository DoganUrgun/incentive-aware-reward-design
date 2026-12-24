"""Modern-model Eureka-pattern baseline: one prepared prompt, one code output.

The external controller performs selection and reflection between candidates.
There are no tools, SDK runner, session, hidden conversational history, or model
repair calls inside a candidate. This is an adaptation of the prompt/reflection
pattern, not a reproduction of Eureka's original models, environments or budget.
"""
from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import time
from typing import Mapping, Optional, Sequence

from agents.agent_output import AgentOutputSchema
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, ConfigDict, Field

from .evidence import EvidenceStore
from .settings import MODEL, DEFAULT_REASONING, check_reasoning


METHOD_LABEL = "modern-model Eureka-pattern adaptation"
INSTRUCTIONS = """Design a scenario-specific cooperative MARL shaping reward.
You receive the environment, reward interface, learner source, task specification,
all ordinary learning-curve rows and reward-component feedback selected by the
controller, and parent/sibling development outcomes including failures.
Use that information to return one improved candidate_shaping program conforming
to the supplied reward interface. Reflect on what learned, what stalled, component
scale/activation, and task return. Preserve task completion and avoid reward
farming. Treat expected improvements as hypotheses until tested by the controller.
This is a single-prompt candidate generation step. There are no interactive tools,
policy probes, or conversation history. Return the requested structured output.
The controller validates, trains, compares, and constructs the next round's prompt.
Return code and an optional short reflection. Input provenance is recorded
automatically; narrative or citation metadata does not determine code validity.
"""

_DIAGNOSTIC = re.compile(
    r"payoff_imbalance|incentive_alignment|action_coupling|fixed_incentive|"
    r"semantic_audit|counterfactual|incentive_audit|incentive_report|"
    r"transition_bank|raw_trajector|bank_provenance|bank_sha256|^eval_behavior$", re.I)
_HELDOUT = {"final", "heldout", "held_out", "held-out", "test", "final_seeds"}


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ordinary(value):
    """Keep every ordinary value/row; remove only named fixed diagnostic fields."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"split", "stage"} and isinstance(item, str) and item.lower() in _HELDOUT:
                raise ValueError("Held-out/final outcomes cannot enter development reflection")
        return {key: _ordinary(item) for key, item in value.items() if not _DIAGNOSTIC.search(key)}
    if isinstance(value, (list, tuple)):
        return [_ordinary(item) for item in value]
    return value


class StaticEvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = ""
    sha256: str = ""


class StaticRewardProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1)
    rationale: str = ""
    evidence: list[StaticEvidenceReference] = Field(default_factory=list)
    expected_measurable_change: str = ""


class _StaticCodeOutput(BaseModel):
    """Only code is scientifically required; optional reflection may be null."""
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1)
    reflection: Optional[str] = None


@dataclass(frozen=True)
class StaticReflectionLimits:
    max_input_chars: int = 2_000_000
    max_file_chars: int = 8_000_000
    max_output_tokens: int = 16_000
    max_transport_retries: int = 1
    retry_delay_seconds: float = 0.25

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (
                self.max_input_chars, self.max_file_chars, self.max_output_tokens)):
            raise ValueError("Reflection input/output bounds must be positive integers")
        if type(self.max_transport_retries) is not int or not 0 <= self.max_transport_retries <= 3:
            raise ValueError("Use between zero and three transport retries")
        if not 0 <= self.retry_delay_seconds <= 2:
            raise ValueError("Transport retry delay must be between zero and two seconds")


class StaticCandidateFailure(RuntimeError):
    """A failed candidate remains an outcome; it is not silently regenerated."""


def _feedback_record(record: dict) -> dict:
    text, path = record["content"], record["path"]
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Feedback CSV needs unique column names")
        columns = [column for column in reader.fieldnames if not _DIAGNOSTIC.search(column)]
        rows = []
        for row in reader:
            if None in row:
                raise ValueError("Feedback CSV row has more values than columns")
            projected = {}
            for column in columns:
                value = row[column]
                # Component dictionaries are ordinary feedback; recursively drop
                # only explicitly named fixed diagnostic modules if present.
                if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
                    try:
                        value = _ordinary(json.loads(value))
                    except json.JSONDecodeError:
                        pass
                projected[column] = value
            rows.append(projected)
        payload = {"format": "csv_rows", "columns": columns, "rows": rows,
                   "row_count": len(rows), "withheld_diagnostic_columns":
                   [column for column in reader.fieldnames if column not in columns]}
    elif suffix == ".json":
        payload = {"format": "json", "data": _ordinary(json.loads(text))}
    elif suffix == ".jsonl":
        payload = {"format": "jsonl_rows", "rows": [_ordinary(json.loads(line))
                   for line in text.splitlines() if line.strip()]}
        payload["row_count"] = len(payload["rows"])
    else:
        raise ValueError("Ordinary feedback must be complete CSV, JSON or JSONL records")
    return {"path": path, "kind": record["kind"], "sha256": record["sha256"],
            "original_total_lines": record["total_lines"], "complete_ordinary_projection": True,
            "projection_sha256": _hash(_json(payload)), **payload}


def build_reflection_packet(store: EvidenceStore, *, task: dict,
        source_paths: Mapping[str, Sequence[str]], feedback_paths: Sequence[str],
        parent_source: str, parent_outcome: Optional[dict] = None,
        sibling_outcomes: Sequence[dict] = (), limits: Optional[StaticReflectionLimits] = None,
        reasoning_effort: str = DEFAULT_REASONING) -> dict:
    """Automatically render specified source roles and every ordinary feedback row.

    Source roles must include environment/reward/learner; task_spec is optional.
    The controller chooses development artifacts, not a manually composed prompt.
    Named diagnostic fields are projected out and disclosed, never row-sampled.
    """
    limits = limits or StaticReflectionLimits()
    check_reasoning(reasoning_effort)
    if not isinstance(task, dict) or not task:
        raise ValueError("A concrete task specification is required")
    if (not {"environment", "reward", "learner"}.issubset(source_paths)
            or set(source_paths) - {"environment", "reward", "learner", "task_spec"}
            or any(not paths or isinstance(paths, str) for paths in source_paths.values())):
        raise ValueError("Provide nonempty source path lists for environment, reward and learner")
    source = []
    for role in sorted(source_paths):
        for path in source_paths[role]:
            record = store.read_full(path, max_chars=limits.max_file_chars)
            if record["kind"] != "source":
                raise ValueError("Source roles must reference allowlisted source evidence")
            source.append({"role": role, **record})
    feedback = []
    for path in feedback_paths:
        record = store.read_full(path, max_chars=limits.max_file_chars)
        if record["kind"] != "development":
            raise ValueError("Feedback must reference allowlisted development records")
        feedback.append(_feedback_record(record))
    packet = {"method": METHOD_LABEL, "task": _ordinary(task), "source": source,
              "ordinary_feedback": feedback, "parent_reward": parent_source,
              "parent_development_outcome": _ordinary(parent_outcome),
              "sibling_development_outcomes": _ordinary(list(sibling_outcomes)),
              "protocol": {"model": MODEL, "reasoning_effort": reasoning_effort,
                  "reasoning_context": "current_turn", "tools": [], "history": False,
                  "single_candidate_output": True, "ordinary_feedback_rows_truncated": False}}
    if len(_json(packet)) + len(INSTRUCTIONS) > limits.max_input_chars:
        raise ValueError("Complete static prompt exceeds input bound; nothing was truncated")
    return packet


class StaticReflectionBaseline:
    """One logical Responses request per candidate with bounded identical transport retries.

    A fixed idempotency header and exact payload are retained across retry attempts.
    This records retry identity, not a claim about provider-side billing/deduplication.
    SDK implicit retries are disabled. Invalid/refused/incomplete outputs are failed
    candidates and never trigger a second model proposal. Output validation and
    downstream reward compilation are controller-visible outcomes.
    """
    def __init__(self, evidence_store: EvidenceStore, output_root: str | Path,
                 study_id: str, *, client, arm: str = "eureka_pattern",
                 limits: Optional[StaticReflectionLimits] = None,
                 reasoning_effort: str = DEFAULT_REASONING):
        for value in (study_id, arm):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
                raise ValueError("Use simple study/arm identifiers")
        self.store, self.study_id, self.arm = evidence_store, study_id, arm
        self.reasoning_effort = check_reasoning(reasoning_effort)
        self.client = client.with_options(max_retries=0)
        self.limits = limits or StaticReflectionLimits()
        self.directory = Path(output_root).resolve() / study_id / arm
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def propose(self, *, candidate_id: str, task: dict,
            source_paths: Mapping[str, Sequence[str]], feedback_paths: Sequence[str],
            parent_source: str, parent_outcome: Optional[dict] = None,
            sibling_outcomes: Sequence[dict] = ()) -> StaticRewardProposal:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", candidate_id):
            raise ValueError("Use a simple candidate identifier")
        async with self._lock:
            packet = build_reflection_packet(self.store, task=task, source_paths=source_paths,
                feedback_paths=feedback_paths, parent_source=parent_source,
                parent_outcome=parent_outcome, sibling_outcomes=sibling_outcomes, limits=self.limits,
                reasoning_effort=self.reasoning_effort)
            schema = AgentOutputSchema(_StaticCodeOutput).json_schema()
            request = {"model": MODEL, "instructions": INSTRUCTIONS,
                "input": [{"role": "user", "content": _json(packet)}],
                "reasoning": {"effort": self.reasoning_effort, "context": "current_turn"},
                "store": False, "tools": [], "parallel_tool_calls": False,
                "truncation": "disabled", "max_output_tokens": self.limits.max_output_tokens,
                "text": {"format": {"type": "json_schema", "name": "StaticCodeOutput",
                                      "schema": schema, "strict": True}}}
            identity = _hash(_json({"study": self.study_id, "arm": self.arm,
                "candidate": candidate_id, "request": request, "limits": asdict(self.limits),
                "implementation": _hash(Path(__file__).read_text(encoding="utf-8"))}))
            directory = self.directory / candidate_id
            directory.mkdir(exist_ok=True)
            state_path = directory / "state.json"
            state = {"identity": identity, "status": "prepared", "transport_attempts": 0}
            if state_path.exists():
                state = json.loads(state_path.read_text("utf-8"))
                if state["identity"] != identity:
                    raise ValueError("Candidate prompt/protocol changed; use a new candidate identifier")
                if state["status"] == "complete":
                    return StaticRewardProposal.model_validate_json((directory / "proposal.json").read_text("utf-8"))
                if state["status"] == "failed":
                    raise StaticCandidateFailure("Preserved failed candidate: " + state["error"])
                if state["status"] == "in_flight":
                    state.update(status="failed", error="Interrupted request has an ambiguous outcome; no automatic regeneration")
                    state_path.write_text(_json(state), encoding="utf-8")
                    raise StaticCandidateFailure(state["error"])
            (directory / "request.json").write_text(_json(request), encoding="utf-8")
            (directory / "packet.json").write_text(_json(packet), encoding="utf-8")
            idempotency_key = "static-reward-" + identity
            started = time.monotonic()
            while state["transport_attempts"] <= self.limits.max_transport_retries:
                state.update(status="in_flight", transport_attempts=state["transport_attempts"] + 1,
                             idempotency_key=idempotency_key)
                state_path.write_text(_json(state), encoding="utf-8")
                try:
                    response = await self.client.responses.create(**request,
                        extra_headers={"Idempotency-Key": idempotency_key})
                except (APIConnectionError, APIStatusError) as exc:
                    status_code = getattr(exc, "status_code", None)
                    retryable = isinstance(exc, APIConnectionError) or status_code in {408, 409, 429} or (status_code is not None and status_code >= 500)
                    record = {"attempt": state["transport_attempts"], "retryable": retryable,
                              "error_type": type(exc).__name__, "status_code": status_code,
                              "response_body": getattr(exc, "body", None),
                              "request_id": getattr(exc, "request_id", None)}
                    with (directory / "transport_errors.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(_json(record) + "\n")
                    if retryable and state["transport_attempts"] <= self.limits.max_transport_retries:
                        await asyncio.sleep(self.limits.retry_delay_seconds)
                        continue
                    state.update(status="failed", error="transport: " + type(exc).__name__,
                                 elapsed_seconds=time.monotonic() - started)
                    state_path.write_text(_json(state), encoding="utf-8")
                    raise StaticCandidateFailure(state["error"]) from exc
                # Persist the complete native output, opaque reasoning and usage
                # before parsing. No output is replayed into the next candidate.
                native = response.model_dump(exclude_none=False)
                (directory / "response.json").write_text(_json(native), encoding="utf-8")
                try:
                    if response.status != "completed":
                        raise ValueError("Response status is " + str(response.status))
                    if any(getattr(item, "type", None) not in {"reasoning", "message"} for item in response.output):
                        raise ValueError("Static baseline returned an unexpected tool/action output")
                    text = response.output_text
                    raw = json.loads(text)
                    if not isinstance(raw, dict) or not isinstance(raw.get("code"), str) or not raw["code"].strip():
                        raise ValueError("Response must contain a nonempty reward-code string")
                    warnings = []
                    evidence = []
                    for item in raw.get("evidence", []) if isinstance(raw.get("evidence", []), list) else []:
                        try:
                            evidence.append(StaticEvidenceReference.model_validate(item))
                        except Exception:
                            warnings.append("Ignored malformed auxiliary evidence reference")
                    rationale = raw.get("rationale", raw.get("reflection"))
                    expected = raw.get("expected_measurable_change")
                    proposal = StaticRewardProposal(code=raw["code"],
                        rationale=rationale if isinstance(rationale, str) else "",
                        evidence=evidence, expected_measurable_change=expected if isinstance(expected, str) else "")
                    exposed = {record["path"]: record["sha256"]
                               for record in packet["source"] + packet["ordinary_feedback"]}
                    for reference in proposal.evidence:
                        if exposed.get(reference.path) != reference.sha256:
                            warnings.append("Auxiliary citation does not match prepared input: " + reference.path)
                except Exception as exc:
                    state.update(status="failed", error=type(exc).__name__ + ": " + str(exc),
                                 elapsed_seconds=time.monotonic() - started)
                    state_path.write_text(_json(state), encoding="utf-8")
                    raise StaticCandidateFailure(state["error"]) from exc
                (directory / "proposal.json").write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
                state.update(status="complete", elapsed_seconds=time.monotonic() - started,
                             response_id=response.id, usage=native.get("usage"),
                             effective_reasoning=native.get("reasoning"), metadata_warnings=warnings)
                state_path.write_text(_json(state), encoding="utf-8")
                return proposal
            raise StaticCandidateFailure("Stored candidate exhausted its transport-attempt allowance")
