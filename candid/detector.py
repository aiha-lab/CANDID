"""Rule-based loop detector shared by all CANDID agents.

The detector inspects executed pyautogui code (screen-pixel coordinates), not the
model's natural-language action, and fires when the *proposed* action would repeat
a recent pattern. It never calls a model; firing only proposes a loop that the
agent's own model must confirm before any candidate is generated.
"""

import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Target = Optional[Tuple[int, int]]

POINTER_TYPES = {"click", "rightclick", "middleclick", "doubleclick", "mouse_move", "drag"}


def normalize_action(action: str) -> str:
    return re.sub(r"\s+", " ", str(action or "").strip().lower())


def target_distance(a: Target, b: Target) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class LoopDetector:
    """Detects whether a proposed action continues a local loop.

    Firing rules, checked in order (r = min_repeats, recent = last w executed actions):
      1. same action type within tau pixels of the proposed target at least r-1 times
      2. scroll/wait repeated at least r-1 times
      3. identical key/type action at least r-1 times
      4. (optional) identical consecutive model responses with a same-type recent action
      5. a repeated cyclic pattern (length 2-4) over the last max(w, 8) actions plus the proposal

    Model-specific parsing is injected through ``action_type_fn``, ``target_fn`` and
    ``is_terminal_fn`` so the same rules apply to different action grammars.
    """

    def __init__(
        self,
        window: int,
        min_repeats: int,
        target_tolerance: float,
        action_type_fn: Callable[[str], str],
        target_fn: Callable[[str], Target],
        is_terminal_fn: Callable[[Sequence[str]], bool],
        use_response_repeat_rule: bool = True,
    ):
        self.window = window
        self.min_repeats = min_repeats
        self.target_tolerance = target_tolerance
        self.action_type_fn = action_type_fn
        self.target_fn = target_fn
        self.is_terminal_fn = is_terminal_fn
        self.use_response_repeat_rule = use_response_repeat_rule

    def signature(self, action: str) -> Dict:
        return {
            "action": str(action or "").strip(),
            "action_type": self.action_type_fn(action),
            "target": self.target_fn(action),
        }

    def _cyclic_token(self, signature: Dict) -> str:
        action_type = str(signature.get("action_type") or "").strip()
        target = signature.get("target")
        if not action_type:
            return ""
        if action_type in POINTER_TYPES and target is not None:
            bucket = max(1, self.target_tolerance)
            return f"{action_type}@{int(target[0] // bucket)},{int(target[1] // bucket)}"
        if action_type in {"type", "key"}:
            return f"{action_type}:{normalize_action(signature.get('action', ''))}"
        return action_type

    def _cyclic_pattern(self, signatures: List[Dict]) -> Dict:
        sequence = [self._cyclic_token(signature) for signature in signatures]
        sequence = [item for item in sequence if item]
        max_pattern_len = min(4, max(1, len(sequence) // 2))
        for pattern_len in range(2, max_pattern_len + 1):
            tail = sequence[-pattern_len:]
            previous = sequence[-(2 * pattern_len):-pattern_len]
            if tail and tail == previous:
                repeat_count = 2
                cursor = len(sequence) - (2 * pattern_len)
                while cursor - pattern_len >= 0 and sequence[cursor - pattern_len:cursor] == tail:
                    repeat_count += 1
                    cursor -= pattern_len
                return {
                    "loop_detected": True,
                    "reason": "repeated_cyclic_action_pattern",
                    "cyclic_pattern": tail,
                    "cyclic_pattern_length": pattern_len,
                    "cyclic_repeat_count": repeat_count,
                    "cyclic_sequence_tail": sequence[-min(len(sequence), pattern_len * repeat_count):],
                }
        return {
            "loop_detected": False,
            "reason": "no_cyclic_pattern",
            "cyclic_sequence_tail": sequence[-min(len(sequence), self.window + 1):],
        }

    def detect(
        self,
        proposed_action: str,
        proposed_code: Sequence[str],
        executed_codes: Sequence[str],
        responses: Sequence[str] = (),
    ) -> Dict:
        """Return a trigger record; ``loop_detected`` is True when the proposal continues a loop.

        ``executed_codes`` holds the first pyautogui line of each executed step, and
        ``responses`` the raw model responses of those steps (used by rule 4 only).
        """
        proposed_for_signature = str(proposed_code[0]).strip() if proposed_code else proposed_action
        proposed = self.signature(proposed_for_signature)
        recent = [str(a or "").strip() for a in executed_codes[-self.window:]]
        recent = [a for a in recent if a]
        cyclic_recent = [str(a or "").strip() for a in executed_codes[-max(self.window, 8):]]
        cyclic_recent = [a for a in cyclic_recent if a]
        signatures = [self.signature(a) for a in recent]
        cyclic_signatures = [self.signature(a) for a in cyclic_recent] + [proposed]

        proposed_type = proposed.get("action_type", "")
        proposed_target = proposed.get("target")
        same_type = [s for s in signatures if s.get("action_type") and s.get("action_type") == proposed_type]
        normalized_proposed = normalize_action(proposed_for_signature)
        exact_matches = [s for s in signatures if normalize_action(s.get("action", "")) == normalized_proposed]
        nearby = []
        if proposed_target is not None:
            for s in same_type:
                distance = target_distance(proposed_target, s.get("target"))
                if distance is not None and distance <= self.target_tolerance:
                    nearby.append({**s, "distance_to_proposed": distance})

        result = {
            "loop_detected": False,
            "reason": "no_loop_signal",
            "recent_actions": recent,
            "cyclic_recent_actions": cyclic_recent,
            "recent_action_types": [s.get("action_type") for s in signatures if s.get("action_type")],
            "proposed_action": proposed_action,
            "proposed_action_for_signature": proposed_for_signature,
            "proposed_pyautogui_code": list(proposed_code or []),
            "proposed_action_type": proposed_type,
            "proposed_target": list(proposed_target) if proposed_target is not None else None,
            "same_type_count": len(same_type),
            "exact_action_count": len(exact_matches),
            "nearby_target_count": len(nearby),
            "window": self.window,
            "min_repeats": self.min_repeats,
            "target_tolerance": self.target_tolerance,
            "blocked_action_type": proposed_type,
            "blocked_target": list(proposed_target) if proposed_target is not None else None,
        }

        if not proposed_type or self.is_terminal_fn(proposed_code):
            result["reason"] = "empty_or_done_proposed_action"
            return result
        if len(signatures) < self.min_repeats - 1:
            result["reason"] = "insufficient_action_history"
            return result

        cyclic = self._cyclic_pattern(cyclic_signatures)
        result.update({
            "cyclic_pattern_detected": cyclic.get("loop_detected", False),
            "cyclic_pattern": cyclic.get("cyclic_pattern"),
            "cyclic_pattern_length": cyclic.get("cyclic_pattern_length"),
            "cyclic_repeat_count": cyclic.get("cyclic_repeat_count"),
            "cyclic_sequence_tail": cyclic.get("cyclic_sequence_tail"),
        })

        needed = self.min_repeats - 1
        if proposed_target is not None and len(nearby) >= needed:
            return {**result, "loop_detected": True, "reason": "repeated_action_type_and_target",
                    "matching_recent_actions": nearby}
        if proposed_type in {"scroll", "wait"} and len(same_type) >= needed:
            return {**result, "loop_detected": True, "reason": "repeated_targetless_action_type",
                    "matching_recent_actions": same_type}
        if proposed_type in {"key", "type"} and len(exact_matches) >= needed:
            return {**result, "loop_detected": True, "reason": "repeated_exact_text_or_key_action",
                    "matching_recent_actions": exact_matches}
        if self.use_response_repeat_rule and len(responses) >= 2:
            last, prev = normalize_action(responses[-1]), normalize_action(responses[-2])
            if last and last == prev and len(same_type) >= 1:
                return {**result, "loop_detected": True, "reason": "repeated_response_and_action_type",
                        "matching_recent_actions": same_type}
        if cyclic.get("loop_detected"):
            return {**result, "loop_detected": True,
                    "reason": cyclic.get("reason", "repeated_cyclic_action_pattern")}
        return result


def is_candidate_blocked(candidate: Dict, trigger: Dict, block_recent_target: bool,
                         disallow_done: bool, target_tolerance: float) -> Tuple[bool, str]:
    """Loop Recovery filter: reject malformed, DONE, and loop-repeating candidates."""
    if candidate.get("is_parse_error"):
        return True, "parse_error"
    if disallow_done and candidate.get("is_done"):
        return True, "done_disallowed"
    action_type = candidate.get("action_type", "")
    blocked_type = trigger.get("blocked_action_type", "")
    if action_type and blocked_type and action_type != blocked_type:
        return False, ""
    if not block_recent_target:
        if action_type and blocked_type and action_type == blocked_type:
            return True, "blocked_repeated_action_type"
        return False, ""
    candidate_target = candidate.get("target")
    candidate_target = tuple(candidate_target) if candidate_target is not None else None
    blocked_target = trigger.get("blocked_target")
    blocked_target = tuple(blocked_target) if isinstance(blocked_target, list) and len(blocked_target) == 2 else None
    if action_type and blocked_type and action_type == blocked_type:
        if blocked_target is None or candidate_target is None:
            return True, "blocked_repeated_action_type_without_target"
        distance = target_distance(candidate_target, blocked_target)
        if distance is not None and distance <= target_tolerance:
            return True, "blocked_repeated_action_type_and_target"
    return False, ""
