# CANDID

**Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents** (AAAI 2027)

[![arXiv](https://img.shields.io/badge/arXiv-2611.24977-b31b1b.svg)](https://arxiv.org/abs/2611.24977)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview_dark.png">
    <img src="assets/overview_light.png" width="900" alt="CANDID overview: ordinary steps run unchanged; a step that would repeat a loop goes to Loop Recovery, and a DONE proposal goes to unanimous DONE gating">
  </picture>
</p>

CANDID is an inference-time execution controller for local computer-use agents (CUAs). It leaves the
agent's normal step untouched and intervenes only at two failure-prone points, reusing the agent's own
model to sample *candidate actions*:

- **Loop Recovery.** A rule-based detector flags a proposed action that would repeat a recent pattern
  (same action type within τ pixels, repeated scroll/wait or key/type, or a short cycle; window `w=5`,
  repeats `r=3`, `τ=80` px). The model first confirms the loop. CANDID then samples `k` new actions
  from a recovery prompt, filters out malformed, `DONE`, and loop-repeating candidates, and executes the
  survivor (a model-based selector picks one if several survive). If none survive, the original action
  is kept.
- **Unanimous DONE gating.** When the agent proposes `DONE`, CANDID samples `k` new actions from the
  unchanged prompt and terminates only if all of them are `DONE`. Otherwise it continues with a
  non-`DONE` candidate.

`k` counts new samples. The original proposal is never a recovery candidate.

<p align="center">
  <img src="assets/candid_demo.gif" width="820" alt="CANDID on OSWorld: Loop Recovery and unanimous DONE gating">
</p>
<p align="center"><sub>Two real OSWorld episodes of Qwen3-VL-30B-A3B with CANDID. First, repeated clicks on the
terminal icon trigger Loop Recovery, which switches to the Ctrl+Alt+T shortcut. Then a premature
DONE is rejected because one of four new samples disagrees; the agent continues and finishes the task.</sub></p>

Which modules a model uses is decided once from a label-free profiling rollout: Loop Recovery if the
exact-action loop rate is ≥ 15%, DONE gating if DONE unanimity is < 83%.

## Repository layout

```
candid/
  controller.py        # model-agnostic Loop Recovery + DONE gating
  detector.py          # rule-based loop detector and candidate filter
  config.py, presets.py# module settings; paper presets (qwen3vl-30b, qwen3vl-8b, opencua-7b)
  agents/qwen3vl.py    # adapter for OSWorld's Qwen3-VL agent
  agents/opencua.py    # adapter for OSWorld's OpenCUA agent
  run.py               # OSWorld runner (multi-environment)
  profile.py           # profiling statistics -> module choice
evaluation_examples/test_nogdrive_paper.json   # the 361 OSWorld tasks used in the paper
scripts/run_paper.sh   # main-result runs
tests/                 # unit tests (no OSWorld or GPU needed)
assets/                # README figures
```

CANDID is a plug-in for [OSWorld](https://github.com/xlang-ai/OSWorld): the adapters subclass OSWorld's
agents and the runner uses OSWorld's environment and `lib_run_single`, without modifying OSWorld.

## Setup

1. **OSWorld.** Clone OSWorld and set up its Docker provider following its README. We tested this
   release against commit `98c0c70` (2026-11-29).

   ```bash
   git clone https://github.com/xlang-ai/OSWorld.git && cd OSWorld
   git checkout 98c0c70
   pip install -r requirements.txt
   ```

2. **CANDID.**

   ```bash
   git clone https://github.com/aiha-lab/CANDID.git
   pip install -e CANDID
   ```

3. **Model server.** CANDID talks to an OpenAI-compatible [vLLM](https://github.com/vllm-project/vllm)
   server. The `--model` passed to CANDID must match the served model name.

   ```bash
   vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --port 8000 --trust-remote-code --max-model-len 65536
   vllm serve Qwen/Qwen3-VL-8B-Instruct     --port 8000 --trust-remote-code
   vllm serve xlangai/OpenCUA-7B            --port 8000 --trust-remote-code
   ```

## Running

Run from the OSWorld root:

```bash
cd OSWorld
python -m candid.run --preset qwen3vl-30b --model Qwen/Qwen3-VL-30B-A3B-Instruct \
    --base_url http://localhost:8000/v1 --provider_name docker --headless --num_envs 8
```

| Preset | Agent | Modules (paper) | Decoding |
|---|---|---|---|
| `qwen3vl-30b` | Qwen3-VL-30B-A3B-Instruct | Loop Recovery + DONE gating | T=0.7, top-p=0.8 |
| `qwen3vl-8b` | Qwen3-VL-8B-Instruct | Loop Recovery | T=0.7, top-p=0.8 |
| `opencua-7b` | OpenCUA-7B | DONE gating | greedy |

- Override modules with `--loop_recovery {on,off}` and `--done_gating {on,off}`. Both `off` gives the
  baseline agent.
- Override `k` for both modules with `--num_candidates`.
- `scripts/run_paper.sh` wraps the main-result runs (`RUNS=5`, and `BASELINE=1` for baselines).

Results use the OSWorld layout `<result_dir>/pyautogui/screenshot/<run_name>/<domain>/<task_id>/`.
Each task directory also has `candid.jsonl`, with one record per step:
- the rule trigger, model confirmation, candidates with filter reasons, and selector output;
- DONE unanimity;
- the final action;
- control-token usage.

## Profiling a new model

```bash
python -m candid.run --preset qwen3vl-8b --model <served name> --profile ...   # no intervention
python -m candid.profile results_candid/pyautogui/screenshot/qwen3vl-8b-s50-profile
```

The profiling rollout executes the agent's own actions. At each `DONE` proposal it only *probes* `k`
samples to measure unanimity. `candid.profile` reports the exact-action loop rate and DONE unanimity
and prints the corresponding `--loop_recovery/--done_gating` flags. Task success is never used.

## Notes on reproducing the paper

- Paper numbers were obtained on an OSWorld snapshot from November 2025 with the 361 tasks in
  `evaluation_examples/test_nogdrive_paper.json`. OSWorld has since fixed several task configurations
  and evaluators, so absolute success rates on the current OSWorld can differ from the paper. Compare
  CANDID and its baseline on the same OSWorld version.
- To match the paper runs, the adapters keep three settings that differ from current upstream defaults:
  - Qwen3-VL receives the screenshot at native resolution (`resize_screenshot=False`) and is decoded with
    top-k 20 and presence penalty 1.5.
  - OpenCUA keeps the four most recent screenshots and folds older steps into text.
  - OpenCUA parses normalized `qwen25` coordinates in screen space (`agents/opencua_parsing.py`).
- We verified that, with scripted model responses, the release adapters send byte-identical prompts
  with identical sampling parameters to the implementation used for the paper.

## Tests

```bash
pytest tests
```

## Citation

Paper: [arXiv:2611.24977](https://arxiv.org/abs/2611.24977)

```bibtex
@inproceedings{lee2027candid,
  title     = {{CANDID}: Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents},
  author    = {Lee, Woongkyu and Choi, Jungwook},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Apache-2.0. Parts of `candid/agents/` are adapted from OSWorld (Apache-2.0).
