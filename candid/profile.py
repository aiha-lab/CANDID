"""Label-free profiling: choose CANDID modules for a model from one rollout.

Run a profiling rollout first (no intervention; DONE proposals are probed with k samples)::

    python -m candid.run --preset <preset> --model <served name> --profile ...

then summarize it::

    python -m candid.profile results_candid/pyautogui/screenshot/<preset>-s50-profile

Statistics (task success is never read):
* exact-action loop rate: fraction of steps (after an episode's first step) whose executed
  action string equals the immediately preceding step's;
* DONE unanimity: fraction of DONE proposals for which all k new samples are also DONE.

Rule: enable Loop Recovery if loop rate >= 15%; enable DONE gating if unanimity < 83%.
"""

import argparse
import glob
import json
import os
from typing import Dict

LOOP_RATE_THRESHOLD = 0.15
UNANIMITY_THRESHOLD = 0.83


def summarize(run_dir: str) -> Dict:
    steps = repeats = done_events = unanimous = 0
    episodes = 0
    for path in glob.glob(os.path.join(run_dir, "*", "*", "candid.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if not records:
            continue
        episodes += 1
        previous = None
        for record in records:
            code = (record.get("final_code") or [""])[0]
            if previous is not None:
                steps += 1
                repeats += int(code == previous)
            previous = code
            gate = record.get("done_gating") or {}
            if gate.get("triggered"):
                done_events += 1
                unanimous += int(bool(gate.get("unanimous")))
    loop_rate = repeats / steps if steps else 0.0
    unanimity = unanimous / done_events if done_events else 1.0
    return {
        "episodes": episodes,
        "steps_with_predecessor": steps,
        "exact_action_loop_rate": loop_rate,
        "done_proposals": done_events,
        "done_unanimity": unanimity,
        "enable_loop_recovery": loop_rate >= LOOP_RATE_THRESHOLD,
        "enable_done_gating": unanimity < UNANIMITY_THRESHOLD,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="result directory of a --profile rollout")
    stats = summarize(parser.parse_args().run_dir)
    print(json.dumps(stats, indent=2))
    on_off = lambda flag: "on" if flag else "off"
    print(f"\n--loop_recovery {on_off(stats['enable_loop_recovery'])} "
          f"--done_gating {on_off(stats['enable_done_gating'])}")


if __name__ == "__main__":
    main()
