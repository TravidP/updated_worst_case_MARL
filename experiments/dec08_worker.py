"""One reproducible December 8 controller, WCE training, or held-out test task."""
import argparse
import fcntl
import json
from pathlib import Path
import os
import time
from types import SimpleNamespace

from experiments.runtime import configure_threads
from experiments.storage import atomic_json
from experiments.parallel_worker import configure_model, evaluate_role


def parent_path(reference):
    from experiments.checkpoint import inspect_checkpoint
    cp = Path(reference["checkpoint"])
    meta = inspect_checkpoint(cp)
    if meta["kind"] != "full" or meta["hash"] != reference["hash"]:
        raise ValueError(f"Parent checkpoint identity changed: {cp}")
    return cp


def train(request, run, source):
    from experiments import runner
    from experiments.core import digest, file_hash
    from experiments.demand import profiles
    from experiments.protocol import scientific_protocol
    from experiments.validation import load_manifest
    task, smoke = request["task"], request["smoke"]
    net, stage, algo = task["map"], task["kind"], task["algorithm"]
    family = "dql" if algo == "ddqn" else algo
    config = run/"controller.ini"
    ctrl_ref = request.get("controller_parent")
    wce_ref = request.get("wce_parent")
    parent = parent_path(ctrl_ref) if ctrl_ref else None
    wce = parent_path(wce_ref) if wce_ref else None
    if wce:
        wce_origin = json.loads((wce.parent.parent/"manifest.json").read_text())
        expected = dict(hash=ctrl_ref["hash"],name=parent.name)
        if wce_origin.get("parents",{}).get("controller") != expected:
            raise ValueError("Selected WCE was trained on a different frozen controller")
    if parent:
        origin = Path(ctrl_ref["config"])
        if file_hash(origin) != ctrl_ref["config_hash"]:
            raise ValueError("Parent controller configuration changed")
        contents = origin.read_bytes()
        if config.exists() and config.read_bytes() != contents:
            raise ValueError("Run controller configuration changed")
        if not config.exists():
            tmp = run/"controller.ini.tmp"
            tmp.write_bytes(contents)
            os.replace(tmp, config)
    else:
        suffix = "large" if net == "grid" else "real"
        configure_model(dict(task, reward_mode="ma2c_neighborhood"),
                        source/"selection"/f"config_{family}_{suffix}.ini", config, smoke)
    base_manifest, _ = load_manifest(source/(net+"_validation.json"), net, True)
    low = 3000. if net == "grid" else 2383.3333
    manifest = (base_manifest if task["flow"] == low else
                dict(base_manifest, profiles_hash=digest(profiles(net, task["flow"])), demand_veh_h=task["flow"]))
    # Persist the exact design used by workers, including the rate and profile hash.
    frozen = run/"validation_design.json"
    if frozen.exists() and json.loads(frozen.read_text()) != manifest:
        raise ValueError("Frozen validation design changed")
    if not frozen.exists(): atomic_json(frozen, manifest)
    _, checked_hash = load_manifest(frozen, net, True)
    if checked_hash != digest(manifest): raise ValueError("Validation design hash mismatch")
    protocol = scientific_protocol()
    protocol.update(continuation_controller_init="ddqn_full_parent_others_weights_v1",
                    continuation_early_diagnostic=True,
                    validation_repeats=1 if smoke else 3, wce_validation_repeats=1 if smoke else 3,
                    validation_every=1 if smoke else 100, checkpoint_every=1 if smoke else 10)
    protocol["max_episodes"][stage] = task["target_episodes"]
    if smoke: protocol.update(training_seconds=55, demand_seconds=5)
    roles_path = run/"references.json"
    resume = roles_path.is_file() and bool(json.loads(roles_path.read_text())["roles"].get("latest"))
    args = SimpleNamespace(network=net, controller=family, seed=task["seed"], stage=stage, method=task["method"],
                           parent=str(parent) if parent else None, wce=str(wce) if wce else None, pilot=smoke,
                           resume=resume, config=str(config), audit=False, pilot_block_seconds=5 if smoke else None,
                           pilot_stop_after=None, segment_seconds=0)
    spec = dict(kind=stage, task_id=task["id"], target_episodes=task["target_episodes"],
                episode_offset=0, demand_veh_h=task["flow"])
    if ctrl_ref: spec.update(parent_task_id=ctrl_ref["task_id"], parent_episode=ctrl_ref["episode"])
    if wce_ref: spec.update(wce_task_id=wce_ref["task_id"], wce_role=wce_ref["role"])
    return runner._run(args, run, protocol, manifest, digest(manifest), parallel=spec)


def work(request):
    configure_threads(1,1)
    run = Path(request["run_dir"])
    run.mkdir(parents=True, exist_ok=True)
    source = Path(request["source_workflow"])
    with (run/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            kind = request["task"]["kind"]
            if kind == "evaluate":
                result = evaluate_role(request, run, source)
            elif kind == "wce_test":
                from experiments.wce_holdout import run_holdout
                parent = parent_path(request["controller_parent"])
                result = run_holdout(Path(request["train_dir"]), parent, run,
                                     pilot_block_seconds=5 if request["smoke"] else None)
            else:
                result = train(request, run, source)
            atomic_json(run/"result.json", result)
            return result
        except Exception as exc:
            atomic_json(run/"worker_error.json", dict(error=repr(exc), wall_time=time.time()))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    work(json.loads(parser.parse_args().request.read_text()))
