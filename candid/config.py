"""Configuration for the two CANDID control modules."""

from dataclasses import asdict, dataclass
from typing import Optional, Union


@dataclass
class LoopRecoveryConfig:
    """Loop Recovery: rule trigger -> model confirmation -> k new candidates -> filter -> selector."""

    enabled: bool = False
    # Rule-based detector.
    window: int = 5  # w: number of recent executed actions inspected
    min_repeats: int = 3  # r: repeats (including the proposal) needed to fire
    target_tolerance: float = 80.0  # tau: screen-pixel radius for "same target"
    # Candidate generation. k counts new samples only; the original proposal is never a candidate.
    num_candidates: int = 4
    candidate_temperature: float = 1.0
    candidate_max_tokens: Optional[int] = None  # None -> agent max_tokens
    candidate_history_n: int = 0  # screenshots of history in the recovery prompt
    # Model confirmation of a rule trigger.
    confirmation_max_tokens: int = 1024
    confirmation_temperature: float = 0.7
    confirmation_include_screenshot: bool = True
    # LLM selector, used only when two or more candidates survive the filter.
    selector_max_tokens: int = 512
    selector_temperature: float = 0.7
    trajectory_history_n: Union[int, str] = 8  # steps of text trajectory in confirmation/selector prompts
    # Filter.
    block_recent_target: bool = True  # block candidates repeating the looping type near the looping target
    disallow_done: bool = True  # DONE is never accepted as a recovery action


@dataclass
class DoneGatingConfig:
    """Unanimous DONE gating: accept DONE only if the original proposal and all k new samples are DONE."""

    enabled: bool = False
    num_candidates: int = 4  # k new samples drawn from the unchanged action prompt
    candidate_temperature: float = 0.7
    candidate_max_tokens: Optional[int] = None
    selector_max_tokens: int = 512
    selector_temperature: float = 0.7
    trajectory_history_n: Union[int, str] = "full"
    require_unanimous: bool = True
    # Profiling: sample the k candidates and record unanimity, but always keep the original action.
    probe_only: bool = False


def to_dict(config) -> dict:
    return asdict(config)
