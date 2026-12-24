"""Read-only measurements for the existing private diagnostic channel."""
from hashlib import sha256
from pathlib import Path
import json
from .incentive_audit import digest

ROOT = Path(__file__).resolve().parents[1]
from . import aa_diagnostic as cooking
from . import lbf_diagnostic as foraging


def trace_rows(root, task, path, expected, seed):
    """Accept only hashed, complete development trajectories for this task."""
    path = (root / path).resolve()
    if not path.is_relative_to((root / "runs").resolve()) or seed not in (0, 1):
        raise ValueError("Unexpected trace location or training seed")
    checksum = sha256()
    with path.open("rb") as stream:
        first = stream.readline()
        checksum.update(first)
        header = json.loads(first)
        provenance = header["provenance"]
        if provenance["split"] != "development" or provenance["task"] != task:
            raise ValueError("Only task-matched development traces are permitted")
        total = 0
        for line in stream:
            checksum.update(line)
            if line.strip():
                row = json.loads(line)
                row["source_training_seed"] = seed
                total += 1
                yield row
        if (expected != checksum.hexdigest()
                or total != sum(v["length"] for v in header["episode_outcomes"])):
            raise ValueError("Incomplete or modified development trajectory")


class Evidence:
    """Fixed evaluation of immediate credit and separate observed policy behavior."""

    def __init__(self, root, task, bank):
        self.task = task
        self.root = root
        refs = bank["provenance"]["source_traces"]
        if sorted(r["training_seed"] for r in refs) != [0, 1]:
            raise ValueError("Both manual seeds are required")
        stream = (r for ref in refs for r in trace_rows(
            root, task, ref["path"], ref["sha256"], ref["training_seed"]))
        self.context = {"task": task, "manual_trace_hashes": [r["sha256"] for r in refs],
                        "bank_hash": digest(bank), "revision": "credit_and_behavior"}
        if task == cooking.TASK:
            self.manual = cooking.recorded_behavior(stream)
            self.prepared = cooking.prepare(bank["transitions"])
        elif task == "lbf_10x10_3food":
            self.prepared = list(stream)
        else:
            raise ValueError("Unsupported diagnostic task")
        self.context_hash = digest(self.context)

    def report(self, source):
        if self.task == cooking.TASK:
            metrics = cooking.analyze_prepared(self.prepared, source)
            metrics["recorded_policy"] = self.manual
            metrics["credit_sample"] = "Immediate gaps use two episodes per manual seed. Behavior spans all manual episodes."
            for event in metrics["reward_replay"]["events"].values():
                own = event["actor"] - event["task_each"]
                partner = event["partner"] - event["task_each"]
                if own >= 0 and partner >= 0 and own + partner > 0:
                    event["actor_share_of_positive_shaping"] = round(own / (own + partner), 4)
            metrics["credit_balance"] = ("Actor share excludes the equal native reward. A share of 0.5 means "
                "the actor and partner receive the same marginal shaping, even for a specialized role. "
                "Placements, useful dish pickups and valid soup pickups are reported separately.")
        else:
            metrics = foraging.analyze(self.prepared, source)
            metrics["credit_balance"] = ("Target replacement at collection can reverse the sign of credit. "
                "Nearest-food and common-target progress can disagree between collections. "
                "Movement comparisons use the same food before and after the action.")
        return {"source_sha256": sha256(source.encode()).hexdigest(),
                "bank_sha256": self.context_hash, "context": self.context,
                "basis": "Immediate credit of this program replayed on fixed manual development data",
                "measurements": metrics}

    def observed(self, source, summary):
        trace = summary["final_eval"]["trace"]
        stream = trace_rows(self.root, self.task, trace["file"], trace["sha256"], summary["config"]["seed"])
        result = (cooking.recorded_behavior(stream) if self.task == cooking.TASK
                  else foraging.analyze(list(stream), source))
        return {"source_sha256": sha256(source.encode()).hexdigest(), "trace_sha256": trace["sha256"],
                "basis": "Observed in this short development probe. This is not a prediction of final return.",
                "measurements": result}
