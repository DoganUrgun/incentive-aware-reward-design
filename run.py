"""Small command-line entry point for reward-design reproduction.

Start with ``python run.py list`` or add ``--plan`` to preview a run. Frozen
reward reproduction uses no LLM. Only the ``search`` command calls OpenAI.
"""
from __future__ import annotations

# Set these before importing NumPy or PyTorch. Each training process has its
# own environments, so one numerical-library thread per process is sufficient.
import os
for option in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "1"

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
METHODS = {"eureka": "eureka_pattern", "agent": "agent_ordinary", "incentive": "agent_incentive"}
SCENARIOS = {"forced_coordination": "fc", "asymmetric_advantages": "aa", "lbf_10x10_3food": "lbf"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value, *, immutable=False):
    """Keep the original request when resuming an identical run."""
    path = Path(path)
    if immutable and path.exists():
        if read_json(path) != value:
            raise ValueError("Run settings changed. Choose a new --output folder.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_study(name):
    path = ROOT / "configs" / (name + ".json")
    if not path.is_file():
        raise ValueError("Unknown study. Run: python run.py list")
    return read_json(path)


def reward_source(entry):
    """Verify exact reward bytes before using a published selected program."""
    path = (ROOT / entry["reward"]).resolve()
    if not path.is_relative_to(ROOT / "rewards"):
        raise ValueError("Reward path must be inside rewards/.")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != entry["source_sha256"]:
        raise ValueError("Frozen reward changed: " + entry["reward"])
    return payload.decode("utf-8")


def output_folder(value, default):
    path = Path(value) if value else Path("runs") / default
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if path == ROOT / "runs" or not path.is_relative_to(ROOT / "runs"):
        raise ValueError("Use an output folder inside this repository's runs/ folder.")
    return path


def train_worker(payload):
    """The worker needs simulator/learner packages, never an API credential."""
    for name in list(os.environ):
        if name.startswith(("OPENAI_", "AZURE_OPENAI_")):
            os.environ.pop(name, None)
    from incentive_aware.trainer import TrainConfig, train_job
    config, source, directory = payload
    return train_job(TrainConfig(**config), source, Path(directory))


def checkpoint_worker(payload):
    from incentive_aware.checkpoints import evaluate_checkpoint
    job, update, output = payload
    metrics = evaluate_checkpoint(job, update, output)
    if Path(job).parents[2].joinpath("request.json").is_file():
        task = read_json(Path(job).parents[2] / "request.json")["task"]
        if task == "forced_coordination":
            evaluate_checkpoint(job, update, Path(job)/"assessments"/"curve_B", periodic=True)
    return metrics


def configuration(study, seed, *, cuda=False):
    """The saved study contains every learner setting except seed-dependent ones."""
    settings = dict(study["training"])
    settings.update(seed=seed, eval_seed=study["evaluation"]["seed_base"]
                    + study["evaluation"]["seed_multiplier"] * seed)
    if cuda:
        settings["prefer_cuda"] = True
    return settings


def list_studies(args):
    for path in sorted((ROOT / "configs").glob("*.json")):
        study = read_json(path)
        print(study["study_id"] + ": " + study["description"])
        print("  methods: " + ", ".join(study["methods"]))


def check_installation(args):
    """Check imports, native simulator source, and frozen reward integrity offline."""
    from importlib.metadata import version, PackageNotFoundError
    from incentive_aware.settings import MODEL, DEFAULT_REASONING
    from incentive_aware.environments import make_environment
    from incentive_aware.rewards import ProgramReward, clip_abs
    from incentive_aware.evidence import EvidenceStore
    sources = ["incentive_aware/trainer.py", "incentive_aware/environments.py", "incentive_aware/rewards.py",
               "incentive_aware/individual_mappo.py", "mappo/mappo.py", "overcooked/envs.py"]
    EvidenceStore(ROOT, {p: "source" for p in sources}).index()
    for path in sorted((ROOT / "configs").glob("*.json")):
        study = read_json(path)
        for entry in study["methods"].values():
            ProgramReward(reward_source(entry), clip_abs=clip_abs(study["task"]), n_agents=2)
    for task in SCENARIOS:
        env = make_environment(task, horizon=4)
        try:
            env.reset(seed=0)
            env.step([0, 0])
        finally:
            env.close()
    packages = {name: version(name) for name in ("torch", "numpy", "overcooked-ai", "lbforaging")}
    for name in ("openai", "openai-agents"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed (needed only for search)"
    print(json.dumps({"status": "ready", "model_configured": bool(MODEL), "reasoning": DEFAULT_REASONING,
                      "packages": packages, "api_called": False}, indent=2))


def reproduce(args):
    study = load_study(args.study)
    methods = args.methods or list(study["methods"])
    if args.adjusted:
        if args.study != "aa":
            raise ValueError("--adjusted applies only to Asymmetric Advantages.")
        methods += [m for m in study["methods"] if m.startswith("adjusted_") and m not in methods]
    seeds = args.seeds or study["seeds"]
    if len(set(methods)) != len(methods) or set(methods) - set(study["methods"]):
        raise ValueError("Choose distinct methods listed for this study.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Policy seeds must be distinct.")
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")
    directory = output_folder(args.output, args.study)
    request = {"study_id": args.study, "task": study["task"], "methods": methods, "seeds": seeds,
               "training": study["training"], "evaluation": study["evaluation"], "cuda_requested": args.cuda,
               "reward_hashes": {m: study["methods"][m]["source_sha256"] for m in methods}}
    jobs = []
    # When a search retained the manual reward, both labels use one trained policy.
    seen = set()
    for method in methods:
        source = reward_source(study["methods"][method])
        digest = request["reward_hashes"][method]
        if digest in seen:
            continue
        seen.add(digest)
        for seed in seeds:
            jobs.append((configuration(study, seed, cuda=args.cuda), source,
                         str(directory / study["training"]["split"] / method / f"seed_{seed}")))
    steps = study["training"]["iterations"] * study["training"]["n_envs"] * study["training"]["rollout_len"]
    print(json.dumps({"study": args.study, "methods": methods, "policy_jobs": len(jobs), "transitions_per_policy": steps,
                      "training_transitions": len(jobs) * steps, "api_calls": 0,
                      "checkpoints": study["evaluation"]["checkpoints"], "output": str(directory)}, indent=2), flush=True)
    if args.plan:
        return
    save_json(directory / "request.json", request, immutable=True)
    # Spawn avoids inheriting a CUDA context or simulator state from the parent.
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for summary in pool.map(train_worker, jobs):
            print(json.dumps({"policy_complete": summary["progress_csv"],
                              "native_return": summary["final_eval"]["eval_task_score_mean"]}), flush=True)
        assessments = []
        for _, _, job in jobs:
            for update in study["evaluation"]["checkpoints"]:
                if update < study["training"]["iterations"]:
                    assessments.append((job, update, str(Path(job) / "assessments" / f"update_{update:06d}")))
        for result in pool.map(checkpoint_worker, assessments):
            print(json.dumps({"checkpoint_evaluated": result["training_update"]}), flush=True)
    from summarize import summarize_run
    summarize_run(directory)
    save_json(directory / "completion.json", {"status": "complete", "policy_jobs": len(jobs),
                                               "checkpoint_assessments": len(assessments)})
    print("Results in " + str(directory / "report"))


def task_packet(task):
    """Describe only the task and reward interface, without final-policy data."""
    from incentive_aware.environments import make_environment, FEATURE_SCHEMA
    from incentive_aware.rewards import clip_abs, features_from_info
    env = make_environment(task, horizon=50 if task.startswith("lbf") else 400)
    try:
        env.reset(seed=0)
        _, reward, _, info = env.step([0, 0] if task.startswith("lbf") else [4, 4])
        features = features_from_info(reward, info)
        return {"task": task, "horizon": env.horizon, "n_agents": 2, "actions": list(env.action_meanings),
                "clip_abs": clip_abs(task), "feature_schema": FEATURE_SCHEMA,
                "fixture": {key: value.tolist() for key, value in features.items()},
                "objective": "native task return; shaping is logged separately",
                "reward_contract": "Define candidate_shaping(features,n_agents), returning 1..12 fixed named additive per-agent vectors. "
                    "Use safe features.get(name,np.zeros(n_agents)). Straight-line NumPy expressions and optional if/else; "
                    "no imports, loops, helpers, mutation, I/O, memory or randomness. Return shaping only: "
                    "the wrapper adds native task reward/2 per agent and clips shaping to the common bound.",
                "learner": "shared actor; per-agent centralized values, GAE, and actor advantages"}
    finally:
        env.close()


def run_search(args, directory, protocol):
    if not args.parents_only:
        import httpx
        from openai import AsyncOpenAI
        from incentive_aware.search import search_task
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise ValueError("Set OPENAI_API_KEY before starting a reward search.")
    study = load_study(SCENARIOS[args.scenario])
    source = reward_source(study["methods"]["manual"])
    packet = task_packet(args.scenario)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        def training_job(source, destination, seed=0, iterations=200, split="development", learner_mode="individual"):
            settings = configuration(study, seed, cuda=args.cuda)
            settings.update(iterations=iterations, task=args.scenario, horizon=packet["horizon"],
                            split=split, learner_mode=learner_mode, record_snapshots=True, save_every=0)
            return settings, source, str(destination)

        parent_jobs = [
            training_job(source, directory / "development" / args.scenario / "manual" / f"seed_{seed}", seed=seed)
            for seed in (0, 1)
        ]
        parents = dict(zip((0, 1), pool.map(train_worker, parent_jobs)))
        if args.parents_only:
            if any(s["status"] != "complete" for s in parents.values()):
                raise RuntimeError("Incomplete development parents")
            print("Shared development parents ready.")
            return

        async def train(source, destination, seed=0, iterations=200, split="development", learner_mode="individual"):
            payload = training_job(source, destination, seed, iterations, split, learner_mode)
            return await asyncio.get_running_loop().run_in_executor(pool, train_worker, payload)

        async def search_candidates():
            async with AsyncOpenAI(base_url="https://api.openai.com/v1",
                                   http_client=httpx.AsyncClient(trust_env=False, timeout=600), max_retries=0) as client:
                return await search_task(task=args.scenario, task_packet=packet, output_root=directory,
                                         client=client, submit_train=train, parent_results=parents, config=protocol)

        selections = asyncio.run(search_candidates())
    save_json(directory / "selections.json", selections)
    print("Selected reward programs: " + str(directory / "selections.json"))


def search(args):
    from incentive_aware.settings import MODEL, MODEL_FINGERPRINT, DEFAULT_REASONING
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")
    if args.initial_reports and args.scenario == "forced_coordination":
        raise ValueError("The alternative diagnostic reports apply only to AA and Foraging.")
    arms = list(METHODS.values()) if args.method == "all" else [METHODS[args.method]]
    directory = output_folder(args.output, "search_" + args.scenario)
    protocol = {"model_fingerprint": MODEL_FINGERPRINT, "reasoning": DEFAULT_REASONING, "iterations": 200,
                "rounds": 2, "static_candidates": 3, "agent_candidates": 2,
                "probe_calls": 8, "probe_updates": 50, "n_envs": 8, "rollout_len": 256,
                "learner": "individual", "development_seeds": [0, 1], "arms": arms,
                "diagnostic_delivery": "automatic_parent_v1", "initial_reports": args.initial_reports}
    budget = protocol["iterations"] * protocol["n_envs"] * protocol["rollout_len"]
    print(json.dumps({"scenario": args.scenario, "model": MODEL, "protocol": protocol, "output": str(directory),
                      "parent": "manual potential" if args.scenario.startswith("lbf") else "team-shared manual",
                      "max_transitions_per_search_including_confirmation": 7 * budget,
                      "shared_parent_development_transitions": 2 * budget,
                      "does_call_api": args.execute and not (args.plan or args.parents_only), "final_policy_seeds_used": []}, indent=2), flush=True)
    if args.plan:
        return
    request = {"task": args.scenario, "protocol": protocol, "cuda_requested": args.cuda}
    if not args.parents_only and not args.execute:
        raise ValueError("A search uses paid API calls. Add --execute to start or --plan to preview.")
    save_json(directory / "request.json", request, immutable=True)
    run_search(args, directory, protocol)


def report(args):
    from summarize import summarize_run
    summarize_run(output_folder(args.output, args.study))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the saved reproduction protocols.").set_defaults(action=list_studies)
    commands.add_parser("check", help="Check packages, simulators, and reward files offline.").set_defaults(action=check_installation)
    reproduce_parser = commands.add_parser("reproduce", help="Train new policies from frozen rewards; no LLM calls.")
    reproduce_parser.add_argument("study", choices=[p.stem for p in sorted((ROOT / "configs").glob("*.json"))])
    reproduce_parser.add_argument("--methods", nargs="+")
    reproduce_parser.add_argument("--adjusted", action="store_true",
                                  help="Add all three post-selection AA programs to --methods. A full AA run includes them by default.")
    reproduce_parser.add_argument("--seeds", nargs="+", type=int)
    reproduce_parser.add_argument("--jobs", type=int, default=1)
    reproduce_parser.add_argument("--cuda", action="store_true", help="Request a GPU instead of the saved CPU setting.")
    reproduce_parser.add_argument("--output")
    reproduce_parser.add_argument("--plan", action="store_true", help="Print the plan without training.")
    reproduce_parser.set_defaults(action=reproduce)
    search_parser = commands.add_parser("search", help="Design new rewards with the LLM; uses the API.")
    search_parser.add_argument("scenario", choices=list(SCENARIOS))
    search_parser.add_argument("--method", choices=["all", *METHODS], default="all")
    search_parser.add_argument("--initial-reports", action="store_true",
                               help="Use the original recipe or joint-credit report for AA or Foraging.")
    search_parser.add_argument("--execute", action="store_true", help="Enable paid API requests.")
    search_parser.add_argument("--jobs", type=int, default=1)
    search_parser.add_argument("--cuda", action="store_true")
    search_parser.add_argument("--output")
    search_parser.add_argument("--plan", action="store_true")
    search_parser.add_argument("--parents-only", action="store_true", help="Train the two shared development parents locally.")
    search_parser.set_defaults(action=search)
    report_parser = commands.add_parser("report", help="Regenerate tables from a completed reproduction run.")
    report_parser.add_argument("study", choices=[p.stem for p in sorted((ROOT / "configs").glob("*.json"))])
    report_parser.add_argument("--output")
    report_parser.set_defaults(action=report)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, str(error) + "\n")
    except ModuleNotFoundError as error:
        parser.exit(2, str(error) + ". Install dependencies: python -m pip install -r requirements.txt\n")


if __name__ == "__main__":
    main()
