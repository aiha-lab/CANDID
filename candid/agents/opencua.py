"""CANDID on top of OSWorld's OpenCUA agent.

Uses OSWorld's OpenCUA prompts and templates (``mm_agents.opencua``) and serves the
model through a vLLM OpenAI-compatible server. The base action prompt keeps the
``max_image_history_length`` most recent screenshots and folds older steps into one
text block, as in the paper runs.
"""

import logging
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import openai

from mm_agents.opencua.opencua_agent import OpenCUAAgent
from mm_agents.opencua.prompts import INSTRUTION_TEMPLATE, STEP_TEMPLATE
from mm_agents.opencua.utils import encode_image

from candid.agents.opencua_parsing import parse_response_to_cot_and_action
from candid.config import DoneGatingConfig, LoopRecoveryConfig
from candid.controller import CandidController, empty_tokens, merge_tokens

logger = logging.getLogger("desktopenv.candid.opencua")

LOOP_CONFIRMATION_SYSTEM_PROMPT = (
    "You are a loop reflection module for a desktop automation agent. "
    "Decide whether the current proposed action would continue a repetitive no-progress loop. "
    "Focus only on loop recovery, not task completion. "
    "Return only a valid JSON object."
)

LOOP_SELECTOR_SYSTEM_PROMPT = (
    "You select the best loop-recovery action for a desktop automation agent. "
    "Choose exactly one provided candidate. Do not invent a new action. "
    "Prefer a candidate that changes target, action type, menu path, or modality while still making task progress. "
    "Return only a valid JSON object."
)

DONE_SELECTOR_SYSTEM_PROMPT = (
    "You select the best next action for a desktop automation agent. "
    "Choose exactly one provided candidate. Do not invent a new action. "
    "Choose the candidate that is most correct for the current task state and most likely to complete the task successfully. "
    "Return only a valid JSON object."
)

SELECTOR_OUTPUT_SPEC = "\n\nReturn JSON exactly with keys: {\"selected_candidate_id\": <integer>, \"reason\": \"short reason\"}"


def opencua_action_type(action: str) -> str:
    text = re.sub(r"\s+", " ", str(action or "").strip().lower())
    if not text:
        return ""
    if text in {"done", "fail"} or "computer.terminate" in text:
        return "terminate"
    if text == "wait" or "computer.wait" in text:
        return "wait"
    match = re.search(r"pyautogui\.([a-z_]+)\s*\(", text)
    if match:
        action_type = match.group(1)
        if action_type in ["click", "rightclick", "middleclick", "doubleclick", "tripleclick"]:
            return action_type
        if action_type in ["write", "typewrite"]:
            return "type"
        if action_type in ["hotkey", "press"]:
            return "key"
        if action_type in ["scroll", "hscroll"]:
            return "scroll"
        if action_type == "moveto":
            return "mouse_move"
        if action_type == "dragto":
            return "drag"
        return action_type
    for marker, action_type in [("click", "click"), ("write", "type"), ("type", "type"), ("hotkey", "key"),
                                ("press", "key"), ("scroll", "scroll"), ("move", "mouse_move"), ("drag", "drag")]:
        if marker in text:
            return action_type
    return re.split(r"[\s(:{,]+", text, maxsplit=1)[0]


def opencua_action_target(action: str) -> Optional[Tuple[int, int]]:
    match = re.search(r"\(([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)", str(action or ""))
    if not match:
        return None
    try:
        return int(float(match.group(1))), int(float(match.group(2)))
    except (TypeError, ValueError):
        return None


class OpenCUACandidAgent(CandidController, OpenCUAAgent):
    """OSWorld OpenCUA agent with CANDID execution control."""

    # The OpenCUA selector prompt asks only for an id.
    candid_selector_matches_action_text = False

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        history_type: str = "action_history",
        max_steps: int = 50,
        max_image_history_length: int = 4,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        temperature: float = 0.0,
        coordinate_type: str = "qwen25",
        use_old_sys_prompt: bool = True,
        loop_recovery: Optional[LoopRecoveryConfig] = None,
        done_gating: Optional[DoneGatingConfig] = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            history_type=history_type,
            max_steps=max_steps,
            max_image_history_length=max_image_history_length,
            max_tokens=max_tokens,
            top_p=top_p,
            temperature=temperature,
            coordinate_type=coordinate_type,
            use_old_sys_prompt=use_old_sys_prompt,
            **kwargs,
        )
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        # OpenCUA terminal actions (DONE/FAIL) never fire the loop detector; the
        # consecutive-response rule is not used for OpenCUA.
        self.candid_init(loop_recovery, done_gating, use_response_repeat_rule=False)

    # ----- model access -----------------------------------------------------------------
    def _chat(self, messages, n, temperature, top_p, max_tokens) -> Tuple[List[str], Dict[str, int]]:
        """Retry until every returned choice finished with ``stop``."""
        for attempt in range(20):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, n=n, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p,
                )
                reasons = [getattr(c, "finish_reason", None) for c in response.choices]
                if response.choices and all(r == "stop" for r in reasons):
                    usage = getattr(response, "usage", None)
                    tokens = {
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    } if usage is not None else empty_tokens()
                    return [c.message.content or "" for c in response.choices], tokens
                logger.warning("vLLM finish_reasons=%s, retrying...", reasons)
            except Exception as err:
                logger.error("vLLM call failed (attempt %d/20): %s", attempt + 1, err)
            time.sleep(5)
        raise RuntimeError("vLLM call failed after 20 attempts")

    def call_llm(self, payload, model):
        texts, tokens = self._chat(payload["messages"], 1, payload.get("temperature", self.temperature),
                                   payload.get("top_p", self.top_p), payload.get("max_tokens", self.max_tokens))
        return texts[0], tokens

    def _candid_generate(self, messages, n, temperature, max_tokens):
        return self._chat(messages, n, temperature, self.top_p, max_tokens)

    # ----- parsing ----------------------------------------------------------------------
    def _parse(self, response: str):
        action, codes, cot = parse_response_to_cot_and_action(response, self.screen_size, self.coordinate_type)
        codes = [self._scale_scroll_for_windows(code) for code in codes]
        return action, codes, cot

    def _candid_parse(self, response: str, ctx: Dict) -> Dict:
        action, codes, cot = self._parse(response)
        return {"parsed_action": action, "pyautogui_code": codes, "cot": cot,
                "is_parse_error": "<Error>" in action or not codes}

    def _candid_action_type(self, code: str) -> str:
        return opencua_action_type(code)

    def _candid_target(self, code: str):
        return opencua_action_target(code)

    def _candid_is_terminal(self, codes: Sequence[str]) -> bool:
        return any(str(c).strip().upper() in {"DONE", "FAIL"} for c in codes or [])

    # ----- prompts ----------------------------------------------------------------------
    def _history_step(self, i: int) -> str:
        return STEP_TEMPLATE.format(step_num=i + 1) + self.HISTORY_TEMPLATE.format(
            observation=self.cots[i].get("observation"),
            thought=self.cots[i].get("thought"),
            action=self.cots[i].get("action"),
        )

    def _action_messages(self, instruction: str, image_b64: str, history_image_n: int,
                         control: Optional[str] = None) -> List[Dict]:
        """OpenCUA action prompt: older steps as one text block, recent steps with screenshots."""
        messages = [{"role": "system", "content": self.system_prompt}]
        recent_start = max(0, len(self.actions) - max(0, int(history_image_n)))
        older = [self._history_step(i) for i in range(recent_start)]
        if older:
            messages.append({"role": "assistant", "content": "\n".join(older)})
        for i in range(recent_start, len(self.actions)):
            messages.append({"role": "user", "content": [{
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_image(self.observations[i]['screenshot'])}"},
            }]})
            messages.append({"role": "assistant", "content": self._history_step(i)})
        text = INSTRUTION_TEMPLATE.format(instruction=instruction)
        if control:
            text = f"{text}\n\n{control}"
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": text},
        ]})
        return messages

    def _trajectory_text(self, history_n, with_code: bool) -> str:
        if history_n == "full":
            start = 0
        else:
            try:
                n = int(history_n)
            except (TypeError, ValueError):
                n = 4
            start = max(0, len(self.actions) - max(0, n))
        lines = []
        for i in range(start, len(self.actions)):
            cot = self.cots[i] if i < len(self.cots) else {}
            line = (f"Step {i + 1}:\n"
                    f"Observation: {cot.get('observation', '')}\n"
                    f"Thought: {cot.get('thought', '')}\n"
                    f"Action: {cot.get('action', self.actions[i])}")
            if with_code:
                code = self.candid_executed_codes[i] if i < len(self.candid_executed_codes) else ""
                line += f"\nExecutable code: {code}"
            lines.append(line)
        return "\n\n".join(lines) if lines else "No previous steps."

    def _candid_confirmation_messages(self, ctx, response, action, codes):
        text = (
            f"Task instruction:\n{ctx['instruction']}\n\n"
            "Recent trajectory before the current proposed action:\n"
            f"{self._trajectory_text(self.loop_cfg.trajectory_history_n, with_code=True)}\n\n"
            "Current proposed action before execution:\n"
            f"Model response:\n{response}\n\n"
            f"Parsed action:\n{action}\n\n"
            f"Executable code:\n{codes}\n\n"
            "Assess whether executing the current proposed action would continue a repetitive no-progress loop. "
            "Do not judge whether the whole task is complete.\n\n"
            "Return JSON exactly with keys:\n"
            "{"
            "\"progress_signal\": \"what visibly changed, or no visible progress\", "
            "\"loop_detected\": true/false, "
            "\"loop_evidence\": \"short evidence\", "
            "\"strategy_signal\": \"KEEP or SWITCH\", "
            "\"avoid_actions\": [\"short action/target patterns to avoid\"], "
            "\"escape_direction\": \"short direction for changing approach\""
            "}"
        )
        content = [{"type": "text", "text": text}]
        if self.loop_cfg.confirmation_include_screenshot:
            content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ctx['image']}"}})
        return [
            {"role": "system", "content": LOOP_CONFIRMATION_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    def _candid_recovery_messages(self, ctx, loop_obj):
        avoid = loop_obj.get("avoid_actions") or []
        if not isinstance(avoid, list):
            avoid = [str(avoid)]
        avoid_text = "; ".join(str(a).strip() for a in avoid if str(a).strip()) or \
            "do not repeat the recent no-progress action pattern"
        progress = str(loop_obj.get("progress_signal", "")).strip() or \
            "The recent trajectory is not making visible progress."
        evidence = str(loop_obj.get("loop_evidence", "")).strip() or \
            "The recent actions appear to repeat a no-progress pattern."
        escape = str(loop_obj.get("escape_direction", "")).strip() or \
            "change target, menu path, modality, or navigation strategy"
        done_rule = (
            "Do not terminate during loop recovery."
            if self.loop_cfg.disallow_done
            else "Do not terminate unless there is clear visible evidence that the task is already complete."
        )
        note = (
            "Loop recovery note:\n"
            f"The recent trajectory status: {progress}\n\n"
            "Avoid:\n"
            f"- {avoid_text}\n\n"
            "Try instead:\n"
            "- choose a different target, menu path, keyboard shortcut, or navigation strategy\n"
            f"- {escape}\n\n"
            "Evidence:\n"
            f"{evidence}\n\n"
            "Generate the next response using the normal OpenCUA format with Observation, Thought, Action, "
            f"and one executable pyautogui code block. {done_rule}"
        )
        return self._action_messages(ctx["instruction"], ctx["image"], self.loop_cfg.candidate_history_n, note)

    def _candid_loop_selector_messages(self, ctx, trigger, candidates):
        blocks = [
            f"Candidate {c['candidate_id']}:\n"
            f"Parsed action: {c.get('parsed_action', '')}\n"
            f"Executable code: {c.get('pyautogui_code', [])}\n"
            f"Action type: {c.get('action_type')}\n"
            f"Target: {c.get('target')}\n"
            f"Model response:\n{c.get('response', '')}"
            for c in candidates
        ]
        user_text = (
            f"Task instruction:\n{ctx['instruction']}\n\n"
            f"Recent trajectory:\n{self._trajectory_text(self.loop_cfg.trajectory_history_n, with_code=True)}\n\n"
            "Loop evidence:\n"
            f"- reason: {trigger.get('reason')}\n"
            f"- proposed repeated action: {trigger.get('proposed_action')}\n"
            f"- blocked action type: {trigger.get('blocked_action_type')}\n"
            f"- blocked target: {trigger.get('blocked_target')}\n\n"
            "Candidate recovery actions:\n\n" + "\n\n".join(blocks) + SELECTOR_OUTPUT_SPEC
        )
        return [{"role": "system", "content": LOOP_SELECTOR_SYSTEM_PROMPT}, {"role": "user", "content": user_text}]

    def _candid_done_selector_messages(self, ctx, candidates):
        blocks = [
            f"Candidate {c['candidate_id']}:\n"
            f"Parsed action: {c.get('parsed_action', '')}\n"
            f"Executable code: {c.get('pyautogui_code', [])}\n"
            f"Is DONE: {c.get('is_done')}\n"
            f"Model response:\n{c.get('response', '')}"
            for c in candidates
        ]
        user_text = (
            f"Task instruction:\n{ctx['instruction']}\n\n"
            f"Recent trajectory:\n{self._trajectory_text(self.done_cfg.trajectory_history_n, with_code=False)}\n\n"
            "Candidate actions:\n\n" + "\n\n".join(blocks) + SELECTOR_OUTPUT_SPEC
        )
        return [{"role": "system", "content": DONE_SELECTOR_SYSTEM_PROMPT}, {"role": "user", "content": user_text}]

    # ----- OSWorld agent interface ------------------------------------------------------
    def predict(self, instruction: str, obs: Dict, **kwargs):
        image_b64 = encode_image(obs["screenshot"])
        messages = self._action_messages(instruction, image_b64, self.max_image_history_length)

        response, action, codes, cot = "", None, None, {}
        tokens = empty_tokens()
        for retry in range(5):
            try:
                texts, step_tokens = self._chat(
                    messages, 1, self.temperature if retry == 0 else max(0.2, self.temperature),
                    self.top_p, self.max_tokens,
                )
                tokens = merge_tokens(tokens, step_tokens)
                response = texts[0]
                if not response:
                    raise ValueError("Empty model response.")
                action, codes, cot = self._parse(response)
                if "<Error>" in action or not codes:
                    raise ValueError(f"Error parsing response: {action}")
                break
            except Exception as err:
                logger.error("Action generation failed: %s", err)
                if retry == 4:
                    cot["token_usage"] = tokens
                    return str(err), ["FAIL"], cot

        ctx = {"instruction": instruction, "image": image_b64}
        proposal = {"response": response, "parsed_action": action, "pyautogui_code": codes, "cot": cot}
        final, control_tokens = self.candid_step(
            ctx, proposal, messages, [], step=len(self.actions) + 1
        )
        response, action, codes = final["response"], final["parsed_action"], final["pyautogui_code"]
        cot = final.get("cot", cot)

        self.observations.append(obs)
        self.actions.append(action)
        self.cots.append(cot)
        if len(self.actions) >= self.max_steps and codes[0] not in ["DONE", "FAIL"]:
            logger.warning("Reached maximum steps %d. Forcing termination.", self.max_steps)
            codes = ["FAIL"]
            cot["code"] = "FAIL"
        cot["token_usage"] = merge_tokens(tokens, control_tokens)
        return response, codes, cot

    def reset(self, _logger=None, vm_ip=None, **kwargs):
        # Upstream ``OpenCUAAgent.reset`` fails without a logger (missing ``logging`` import),
        # so the episode state is cleared here directly.
        self.observations = []
        self.cots = []
        self.actions = []
        self.candid_reset()
