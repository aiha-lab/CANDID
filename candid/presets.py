"""Paper configurations (OSWorld, 50-step budget).

Modules per model follow the label-free profiling rule (Section 3.3):
Loop Recovery if the exact-action loop rate is >= 15%, DONE gating if DONE unanimity < 83%.
"""

from candid.config import DoneGatingConfig, LoopRecoveryConfig

QWEN_LOOP = dict(
    window=5, min_repeats=3, target_tolerance=80, num_candidates=4, candidate_temperature=1.0,
    candidate_history_n=0, confirmation_max_tokens=1024, confirmation_temperature=0.7,
    selector_max_tokens=512, selector_temperature=0.7, trajectory_history_n=8,
)
QWEN_DONE = dict(
    num_candidates=4, candidate_temperature=0.7, selector_max_tokens=512, selector_temperature=0.7,
    trajectory_history_n="full",
)
OPENCUA_LOOP = dict(
    window=5, min_repeats=3, target_tolerance=80, num_candidates=4, candidate_temperature=0.7,
    candidate_max_tokens=2048, candidate_history_n=0, confirmation_max_tokens=1024,
    confirmation_temperature=0.5, selector_max_tokens=2048, selector_temperature=0.5, trajectory_history_n=4,
)
OPENCUA_DONE = dict(
    num_candidates=4, candidate_temperature=0.7, candidate_max_tokens=512, selector_max_tokens=512,
    selector_temperature=0.0, trajectory_history_n="full",
)

# agent kwargs + which modules are enabled in the paper's main results (Table 3).
PRESETS = {
    "qwen3vl-30b": dict(
        agent="qwen3vl",
        agent_kwargs=dict(max_tokens=16384, top_p=0.8, temperature=0.7, history_n=4),
        loop=QWEN_LOOP, done=QWEN_DONE, enable_loop=True, enable_done=True,
    ),
    "qwen3vl-8b": dict(
        agent="qwen3vl",
        agent_kwargs=dict(max_tokens=16384, top_p=0.8, temperature=0.7, history_n=4),
        loop=QWEN_LOOP, done=QWEN_DONE, enable_loop=True, enable_done=False,
    ),
    "opencua-7b": dict(
        agent="opencua",
        agent_kwargs=dict(max_tokens=2048, top_p=0.9, temperature=0.0, max_image_history_length=4,
                          coordinate_type="qwen25", use_old_sys_prompt=True, history_type="action_history"),
        loop=OPENCUA_LOOP, done=OPENCUA_DONE, enable_loop=False, enable_done=True,
    ),
}


def build_configs(preset: str, enable_loop=None, enable_done=None, overrides=None):
    """Return (agent name, agent kwargs, LoopRecoveryConfig, DoneGatingConfig) for a preset."""
    spec = PRESETS[preset]
    overrides = overrides or {}
    loop = LoopRecoveryConfig(**{**spec["loop"], **overrides.get("loop", {})})
    done = DoneGatingConfig(**{**spec["done"], **overrides.get("done", {})})
    loop.enabled = spec["enable_loop"] if enable_loop is None else enable_loop
    done.enabled = spec["enable_done"] if enable_done is None else enable_done
    return spec["agent"], dict(spec["agent_kwargs"]), loop, done
