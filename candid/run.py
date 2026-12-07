"""Run CANDID on OSWorld.

Run from the root of an OSWorld checkout (so ``desktop_env``, ``mm_agents`` and
``lib_run_single`` are importable)::

    cd OSWorld
    python -m candid.run --preset qwen3vl-30b --model Qwen/Qwen3-VL-30B-A3B-Instruct \
        --base_url http://localhost:8000/v1 --provider_name docker --headless --num_envs 8

Results follow the OSWorld layout ``<result_dir>/pyautogui/screenshot/<run_name>/<domain>/<task>/``;
each task directory additionally contains ``candid.jsonl`` with one control record per step.
"""

import argparse
import datetime
import json
import logging
import os
import signal
import sys
import time
import traceback
from multiprocessing import Manager, Process, current_process
from typing import Dict, List, Tuple

sys.path.insert(0, os.getcwd())  # OSWorld root

from candid.presets import PRESETS, build_configs

logger = logging.getLogger("desktopenv.experiment")
DEFAULT_TASKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "evaluation_examples", "test_nogdrive_paper.json")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CANDID on OSWorld")
    # model / control
    p.add_argument("--preset", choices=sorted(PRESETS), required=True, help="paper configuration")
    p.add_argument("--model", required=True, help="model name served by vLLM")
    p.add_argument("--base_url", default="http://localhost:8000/v1", help="vLLM OpenAI-compatible endpoint")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--loop_recovery", choices=["preset", "on", "off"], default="preset")
    p.add_argument("--done_gating", choices=["preset", "on", "off"], default="preset")
    p.add_argument("--num_candidates", type=int, default=None, help="override k for both modules")
    p.add_argument("--profile", action="store_true",
                   help="profiling rollout: no intervention; DONE proposals are probed with k samples")
    p.add_argument("--run_name", default=None, help="result sub-directory (default: derived from preset)")
    # environment
    p.add_argument("--provider_name", default="docker",
                   choices=["aws", "virtualbox", "vmware", "docker", "azure", "aliyun", "pyromind"])
    p.add_argument("--path_to_vm", default=None)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--enable_proxy", action="store_true")
    p.add_argument("--client_password", default="")
    p.add_argument("--screen_width", type=int, default=1920)
    p.add_argument("--screen_height", type=int, default=1080)
    p.add_argument("--sleep_after_execution", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--num_envs", type=int, default=1)
    # tasks / output
    p.add_argument("--test_config_base_dir", default="evaluation_examples")
    p.add_argument("--test_all_meta_path", default=DEFAULT_TASKS,
                   help="task list (default: the 361 tasks used in the paper)")
    p.add_argument("--domain", default="all")
    p.add_argument("--result_dir", default="./results_candid")
    p.add_argument("--log_level", default="INFO")
    args = p.parse_args(argv)
    args.action_space, args.observation_type = "pyautogui", "screenshot"
    return args


def build_agent(args):
    def toggle(value):
        return None if value == "preset" else value == "on"

    overrides = {}
    if args.num_candidates is not None:
        overrides = {"loop": {"num_candidates": args.num_candidates},
                     "done": {"num_candidates": args.num_candidates}}
    enable_loop, enable_done = toggle(args.loop_recovery), toggle(args.done_gating)
    if args.profile:
        enable_loop, enable_done = False, True
    agent_name, agent_kwargs, loop_cfg, done_cfg = build_configs(args.preset, enable_loop, enable_done, overrides)
    done_cfg.probe_only = args.profile

    common = dict(model=args.model, base_url=args.base_url, api_key=args.api_key,
                  loop_recovery=loop_cfg, done_gating=done_cfg, **agent_kwargs)
    if agent_name == "qwen3vl":
        from candid.agents.qwen3vl import Qwen3VLCandidAgent
        return Qwen3VLCandidAgent(**common)
    from candid.agents.opencua import OpenCUACandidAgent
    return OpenCUACandidAgent(max_steps=args.max_steps,
                              screen_size=(args.screen_width, args.screen_height), **common)


def run_name(args) -> str:
    if args.run_name:
        return args.run_name
    tag = "profile" if args.profile else f"candid-loop_{args.loop_recovery}-done_{args.done_gating}"
    return f"{args.preset}-s{args.max_steps}-{tag}"


def worker(task_queue, args, scores):
    import lib_run_single
    from desktop_env.desktop_env import DesktopEnv

    env = None
    try:
        snapshot_name = "init_state"
        screen_size = (args.screen_width, args.screen_height)
        if args.provider_name == "aws":
            from desktop_env.providers.aws.manager import IMAGE_ID_MAP
            snapshot_name = IMAGE_ID_MAP[args.region].get(screen_size, IMAGE_ID_MAP[args.region][(1920, 1080)])
        env = DesktopEnv(
            path_to_vm=args.path_to_vm, action_space=args.action_space, provider_name=args.provider_name,
            region=args.region, snapshot_name=snapshot_name, screen_size=screen_size, headless=args.headless,
            os_type="Ubuntu", require_a11y_tree=False, enable_proxy=args.enable_proxy,
            client_password=args.client_password,
        )
        agent = build_agent(args)
        run_example = (lib_run_single.run_single_example_opencua
                       if PRESETS[args.preset]["agent"] == "opencua" else lib_run_single.run_single_example)
        while True:
            try:
                domain, example_id = task_queue.get(timeout=5)
            except Exception:
                break
            config_file = os.path.join(args.test_config_base_dir, "examples", domain, f"{example_id}.json")
            with open(config_file, "r", encoding="utf-8") as f:
                example = json.load(f)
            result_dir = os.path.join(args.result_dir, args.action_space, args.observation_type,
                                      run_name(args), domain, example_id)
            os.makedirs(result_dir, exist_ok=True)
            agent.set_result_dir(result_dir)
            logger.info("[%s] %s/%s: %s", current_process().name, domain, example_id, example["instruction"])
            try:
                run_example(agent, env, example, args.max_steps, example["instruction"], args, result_dir, scores)
            except Exception as err:
                logger.error("Exception in %s/%s: %s\n%s", domain, example_id, err, traceback.format_exc())
                try:
                    env.controller.end_recording(os.path.join(result_dir, "recording.mp4"))
                except Exception:
                    pass
                with open(os.path.join(result_dir, "traj.jsonl"), "a") as f:
                    f.write(json.dumps({"Error": f"{domain}/{example_id} - {err}"}) + "\n")
    except Exception as err:
        logger.error("Process-level error in %s: %s\n%s", current_process().name, err, traceback.format_exc())
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as err:
                logger.error("Error closing environment: %s", err)


def unfinished_tasks(args, meta: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    base = os.path.join(args.result_dir, args.action_space, args.observation_type, run_name(args))
    tasks = []
    for domain, examples in meta.items():
        for example_id in examples:
            config_file = os.path.join(args.test_config_base_dir, "examples", domain, f"{example_id}.json")
            if not os.path.exists(config_file):
                logger.warning("Skipping %s/%s: task config not found in this OSWorld version", domain, example_id)
                continue
            task_dir = os.path.join(base, domain, example_id)
            if os.path.exists(os.path.join(task_dir, "result.txt")):
                continue
            if os.path.isdir(task_dir):  # partial run: start the task over
                for name in os.listdir(task_dir):
                    path = os.path.join(task_dir, name)
                    if os.path.isfile(path):
                        os.remove(path)
            tasks.append((domain, example_id))
    return tasks


def setup_logging(args) -> None:
    os.makedirs("logs", exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, args.log_level.upper()))
    stamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
    fmt = logging.Formatter("[%(asctime)s %(levelname)s %(module)s/%(lineno)d-%(processName)s] %(message)s")
    for handler in (logging.FileHandler(os.path.join("logs", f"candid-{stamp}.log"), encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        root.addHandler(handler)


def main(argv=None) -> None:
    args = parse_args(argv)
    setup_logging(args)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    out_dir = os.path.join(args.result_dir, args.action_space, args.observation_type, run_name(args))
    os.makedirs(out_dir, exist_ok=True)
    agent = build_agent(args)  # validates the configuration before starting VMs
    with open(os.path.join(out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "candid": agent.candid_config()}, f, indent=2)

    with open(args.test_all_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if args.domain != "all":
        meta = {args.domain: meta[args.domain]}
    tasks = unfinished_tasks(args, meta)
    logger.info("Run %s: %d tasks left", run_name(args), len(tasks))

    processes: List[Process] = []

    def shutdown(signum, frame):
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    with Manager() as manager:
        scores, queue = manager.list(), manager.Queue()
        for task in tasks:
            queue.put(task)
        for i in range(args.num_envs):
            proc = Process(target=worker, args=(queue, args, scores), name=f"EnvProcess-{i + 1}", daemon=True)
            proc.start()
            processes.append(proc)
            time.sleep(5)  # stagger VM start-up (port allocation)
        for proc in processes:
            proc.join()
        scores = list(scores)
    logger.info("Finished %d tasks this session; mean score %.4f",
                len(scores), sum(scores) / len(scores) if scores else 0.0)


if __name__ == "__main__":
    main()
