"""Model-agnostic CANDID control logic.

An agent adapter mixes in :class:`CandidController` and implements the small set of
``_candid_*`` hooks that depend on the model's prompt and action grammar. The
controller then post-processes each proposed action:

1. Loop Recovery (if enabled) inspects the proposal with :class:`LoopDetector`. When the
   rule fires and the model confirms the loop, it samples k new candidates from a
   recovery prompt, filters malformed/DONE/loop-repeating ones, and picks one
   (directly if one survives, by an LLM selector if several survive). If none survive,
   the original action is kept.
2. Unanimous DONE gating (if enabled) runs when the (possibly recovered) action is DONE.
   It samples k new actions from the unchanged action prompt and accepts DONE only if
   all of them are DONE; otherwise DONE candidates are discarded and a non-DONE
   continuation is chosen.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from candid.config import DoneGatingConfig, LoopRecoveryConfig, to_dict
from candid.detector import LoopDetector, is_candidate_blocked

logger = logging.getLogger("desktopenv.candid")

TokenInfo = Dict[str, int]


def empty_tokens() -> TokenInfo:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def merge_tokens(*items: Optional[TokenInfo]) -> TokenInfo:
    merged = empty_tokens()
    for item in items:
        for key in merged:
            merged[key] += int((item or {}).get(key, 0) or 0)
    return merged


def extract_json_object(text: str) -> Optional[Dict]:
    """Parse a JSON object from a model response, tolerating code fences and extra text."""
    if not text:
        return None
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def is_done(codes: Sequence[str]) -> bool:
    return any(str(code).strip() == "DONE" for code in codes or [])


def dedupe_by_code(candidates: List[Dict]) -> List[Dict]:
    seen, unique = set(), []
    for candidate in candidates:
        key = tuple(str(code).strip() for code in candidate.get("pyautogui_code") or [])
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


class CandidController:
    """Mixin that adds Loop Recovery and unanimous DONE gating to an agent."""

    # Whether the selector's "selected_action" text may be matched when its id is invalid.
    candid_selector_matches_action_text = True

    # ----- hooks implemented by adapters -------------------------------------------------
    def _candid_generate(self, messages: List[Dict], n: int, temperature: float,
                         max_tokens: int) -> Tuple[List[str], TokenInfo]:
        raise NotImplementedError

    def _candid_parse(self, response: str, ctx: Dict) -> Dict:
        """Return {"parsed_action", "pyautogui_code", "is_parse_error"} plus optional extras."""
        raise NotImplementedError

    def _candid_confirmation_messages(self, ctx: Dict, response: str, action: str,
                                      codes: List[str]) -> List[Dict]:
        raise NotImplementedError

    def _candid_recovery_messages(self, ctx: Dict, loop_obj: Dict) -> List[Dict]:
        raise NotImplementedError

    def _candid_loop_selector_messages(self, ctx: Dict, trigger: Dict,
                                       candidates: List[Dict]) -> List[Dict]:
        raise NotImplementedError

    def _candid_done_selector_messages(self, ctx: Dict, candidates: List[Dict]) -> List[Dict]:
        raise NotImplementedError

    def _candid_action_type(self, code: str) -> str:
        raise NotImplementedError

    def _candid_target(self, code: str):
        raise NotImplementedError

    def _candid_is_terminal(self, codes: Sequence[str]) -> bool:
        return is_done(codes)

    # ----- state ------------------------------------------------------------------------
    def candid_init(self, loop_recovery: Optional[LoopRecoveryConfig] = None,
                    done_gating: Optional[DoneGatingConfig] = None,
                    use_response_repeat_rule: bool = True) -> None:
        self.loop_cfg = loop_recovery or LoopRecoveryConfig()
        self.done_cfg = done_gating or DoneGatingConfig()
        self.loop_detector = LoopDetector(
            window=self.loop_cfg.window,
            min_repeats=self.loop_cfg.min_repeats,
            target_tolerance=self.loop_cfg.target_tolerance,
            action_type_fn=self._candid_action_type,
            target_fn=self._candid_target,
            is_terminal_fn=self._candid_is_terminal,
            use_response_repeat_rule=use_response_repeat_rule,
        )
        self.candid_result_dir: Optional[str] = None
        self.candid_reset()

    def candid_reset(self) -> None:
        self.candid_executed_codes: List[str] = []
        self.candid_records: List[Dict] = []

    def set_result_dir(self, result_dir: Optional[str]) -> None:
        """Directory where per-step control records (candid.jsonl) are written."""
        self.candid_result_dir = result_dir

    def candid_config(self) -> Dict[str, Any]:
        return {"loop_recovery": to_dict(self.loop_cfg), "done_gating": to_dict(self.done_cfg)}

    # ----- helpers ----------------------------------------------------------------------
    def _candid_make_candidate(self, candidate_id: int, response: str, tokens: TokenInfo,
                               ctx: Dict) -> Dict:
        parsed = self._candid_parse(response, ctx)
        codes = list(parsed.get("pyautogui_code") or [])
        first = codes[0] if codes else parsed.get("parsed_action", "")
        target = self._candid_target(first)
        candidate = {
            "candidate_id": candidate_id,
            "response": response,
            "token_usage": tokens,
            **parsed,
            "pyautogui_code": codes,
            "is_done": is_done(codes),
            "action_type": self._candid_action_type(first),
            "action_for_signature": first,
            "target": list(target) if target is not None else None,
        }
        candidate["is_parse_error"] = bool(parsed.get("is_parse_error")) or not codes
        return candidate

    def _candid_sample(self, messages: List[Dict], n: int, temperature: float,
                       max_tokens: int) -> Tuple[List[str], TokenInfo]:
        """Draw n samples, retrying until n responses are collected."""
        responses: List[str] = []
        total = empty_tokens()
        while len(responses) < n:
            batch, tokens = self._candid_generate(messages, n - len(responses), temperature, max_tokens)
            total = merge_tokens(total, tokens)
            responses.extend((batch or [""])[: n - len(responses)])
        return responses, total

    def _candid_select(self, messages: List[Dict], candidates: List[Dict], temperature: float,
                       max_tokens: int, fallback_key: str) -> Tuple[Dict, Dict, TokenInfo]:
        """Ask the agent's own model to pick one candidate; fall back deterministically."""
        texts, tokens = self._candid_generate(messages, 1, temperature, max_tokens)
        text = (texts[0] if texts else "") or ""
        selector = extract_json_object(text.strip()) or {}
        selector["raw_response"] = text.strip()

        by_id = {int(c["candidate_id"]): c for c in candidates}
        selected = None
        try:
            selected = by_id.get(int(selector.get("selected_candidate_id")))
        except (TypeError, ValueError):
            selected = None
        if selected is None and self.candid_selector_matches_action_text:
            wanted = str(selector.get("selected_action", "")).strip()
            selected = next((c for c in candidates
                             if wanted and wanted == str(c.get("parsed_action", "")).strip()), None)
        if selected is None:
            selected = next((c for c in candidates
                             if not c.get(fallback_key) and not c.get("is_parse_error")), None)
        if selected is None:
            selected = candidates[0]
        selector["selected_candidate_id"] = selected["candidate_id"]
        selector["selected_action"] = selected.get("parsed_action", "")
        return selected, selector, tokens

    # ----- Loop Recovery ----------------------------------------------------------------
    def candid_loop_recovery(self, ctx: Dict, proposal: Dict, prev_responses: Sequence[str]
                             ) -> Tuple[Dict, Dict, TokenInfo]:
        """Return (final proposal, record, token usage). ``proposal`` holds response/parsed_action/pyautogui_code."""
        cfg = self.loop_cfg
        trigger = self.loop_detector.detect(
            proposal["parsed_action"], proposal["pyautogui_code"], self.candid_executed_codes, prev_responses
        )
        if not trigger.get("loop_detected"):
            return proposal, {"triggered": False, "rule_trigger": trigger}, empty_tokens()

        conf_messages = self._candid_confirmation_messages(
            ctx, proposal["response"], proposal["parsed_action"], proposal["pyautogui_code"]
        )
        conf_texts, conf_tokens = self._candid_generate(
            conf_messages, 1, cfg.confirmation_temperature, cfg.confirmation_max_tokens
        )
        conf_text = ((conf_texts[0] if conf_texts else "") or "").strip()
        confirmation = extract_json_object(conf_text) or {
            "progress_signal": "unknown",
            "loop_detected": False,
            "loop_evidence": "Loop confirmation response was not valid JSON.",
            "strategy_signal": "KEEP",
            "avoid_actions": [],
            "escape_direction": "",
        }
        confirmation["raw_response"] = conf_text
        confirmed = bool(confirmation.get("loop_detected")) or \
            str(confirmation.get("strategy_signal", "")).strip().upper() == "SWITCH"
        if not confirmed:
            return proposal, {
                "triggered": False,
                "skipped_reason": "model_rejected_loop",
                "rule_trigger": trigger,
                "model_confirmation": confirmation,
            }, conf_tokens

        recovery_messages = self._candid_recovery_messages(ctx, confirmation)
        responses, cand_tokens = self._candid_sample(
            recovery_messages, cfg.num_candidates, cfg.candidate_temperature,
            cfg.candidate_max_tokens or self.max_tokens,
        )
        candidates = []
        for idx, response in enumerate(responses, start=1):
            candidate = self._candid_make_candidate(idx, response, {}, ctx)
            blocked, reason = is_candidate_blocked(
                candidate, trigger, cfg.block_recent_target, cfg.disallow_done, cfg.target_tolerance
            )
            candidate["blocked"], candidate["blocked_reason"] = blocked, reason
            candidates.append(candidate)
        selectable = [c for c in dedupe_by_code(candidates)
                      if not c.get("blocked") and not c.get("is_parse_error")]

        selected, selector_tokens = None, empty_tokens()
        selector = {"reason": "No candidate survived the filter; kept the original action.", "skipped": True}
        if len(selectable) == 1:
            selected = selectable[0]
            selector = {"reason": "Only one candidate survived the filter.", "skipped": True}
        elif len(selectable) > 1:
            selected, selector, selector_tokens = self._candid_select(
                self._candid_loop_selector_messages(ctx, trigger, selectable), selectable,
                cfg.selector_temperature, cfg.selector_max_tokens, fallback_key="blocked",
            )

        record = {
            "triggered": True,
            "rule_trigger": trigger,
            "model_confirmation": confirmation,
            "candidates": [_strip_candidate(c) for c in candidates],
            "selectable_candidate_ids": [c["candidate_id"] for c in selectable],
            "selector": selector,
            "selected_candidate_id": selected["candidate_id"] if selected else None,
            "changed_from_original": selected is not None,
        }
        tokens = merge_tokens(conf_tokens, cand_tokens, selector_tokens)
        return (selected if selected else proposal), record, tokens

    # ----- Unanimous DONE gating --------------------------------------------------------
    def candid_done_gating(self, ctx: Dict, proposal: Dict, action_messages: List[Dict]
                           ) -> Tuple[Dict, Dict, TokenInfo]:
        cfg = self.done_cfg
        if not is_done(proposal["pyautogui_code"]):
            return proposal, {"triggered": False}, empty_tokens()

        original = {**proposal, "candidate_id": 0, "is_done": True, "is_parse_error": False}
        responses, cand_tokens = self._candid_sample(
            action_messages, cfg.num_candidates, cfg.candidate_temperature,
            cfg.candidate_max_tokens or self.max_tokens,
        )
        samples = [self._candid_make_candidate(i, r, {}, ctx) for i, r in enumerate(responses, start=1)]
        all_candidates = [original] + samples
        unanimous = all(c.get("is_done") for c in all_candidates)

        record = {
            "triggered": True,
            "unanimous": unanimous,
            "num_done": sum(1 for c in all_candidates if c.get("is_done")),
            "candidates": [_strip_candidate(c) for c in all_candidates],
            "probe_only": cfg.probe_only,
        }
        if cfg.probe_only:
            record.update({"selected_candidate_id": 0, "changed_from_done": False})
            return proposal, record, cand_tokens

        pool = dedupe_by_code(all_candidates)
        excluded = False
        if cfg.require_unanimous and not unanimous:
            non_done = [c for c in pool if not c.get("is_done") and not c.get("is_parse_error")]
            if non_done:
                pool, excluded = non_done, True

        selected, selector_tokens = original, empty_tokens()
        selector = {"reason": "All candidates agreed on DONE.", "skipped": True}
        if cfg.require_unanimous and excluded and len(pool) == 1:
            selected = pool[0]
            selector = {"reason": "DONE was not unanimous; one non-DONE candidate remained.", "skipped": True}
        elif len(pool) > 1:
            selected, selector, selector_tokens = self._candid_select(
                self._candid_done_selector_messages(ctx, pool), pool,
                cfg.selector_temperature, cfg.selector_max_tokens, fallback_key="is_done",
            )
        record.update({
            "done_candidates_excluded": excluded,
            "selector_candidate_ids": [c["candidate_id"] for c in pool],
            "selector": selector,
            "selected_candidate_id": selected["candidate_id"],
            "changed_from_done": not selected.get("is_done", False),
        })
        return selected, record, merge_tokens(cand_tokens, selector_tokens)

    # ----- step entry point -------------------------------------------------------------
    def candid_step(self, ctx: Dict, proposal: Dict, action_messages: List[Dict],
                    prev_responses: Sequence[str], step: int) -> Tuple[Dict, TokenInfo]:
        """Apply the enabled modules to one proposal and log the decision."""
        record: Dict[str, Any] = {"step": step, "original_code": proposal["pyautogui_code"]}
        tokens = empty_tokens()
        if self.loop_cfg.enabled:
            try:
                proposal, record["loop_recovery"], t = self.candid_loop_recovery(ctx, proposal, prev_responses)
                tokens = merge_tokens(tokens, t)
            except Exception as err:  # never let control logic crash an episode
                logger.warning("Loop Recovery failed, keeping the original action: %s", err)
                record["loop_recovery"] = {"error": str(err)}
        if self.done_cfg.enabled:
            try:
                proposal, record["done_gating"], t = self.candid_done_gating(ctx, proposal, action_messages)
                tokens = merge_tokens(tokens, t)
            except Exception as err:
                logger.warning("DONE gating failed, keeping the original action: %s", err)
                record["done_gating"] = {"error": str(err)}
        record["final_code"] = proposal["pyautogui_code"]
        record["control_token_usage"] = tokens
        self.candid_records.append(record)
        self._candid_write(record)
        codes = proposal["pyautogui_code"]
        self.candid_executed_codes.append(codes[0] if codes else "")
        return proposal, tokens

    def _candid_write(self, record: Dict) -> None:
        if not self.candid_result_dir:
            return
        try:
            with open(os.path.join(self.candid_result_dir, "candid.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as err:
            logger.warning("Could not write candid.jsonl: %s", err)


def _strip_candidate(candidate: Dict) -> Dict:
    """Drop bulky/non-serializable fields before logging."""
    return {k: v for k, v in candidate.items() if k not in {"cot", "token_usage"}}
