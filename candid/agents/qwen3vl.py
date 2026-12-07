"""CANDID on top of OSWorld's Qwen3-VL agent.

The base action prompt, history and response parser are OSWorld's own
``mm_agents.qwen3vl_agent.Qwen3VLAgent``. This adapter only

* routes every model call to a vLLM OpenAI-compatible server with explicit sampling
  parameters (the upstream OpenAI path ignores temperature/top_p), and
* post-processes each proposed action with Loop Recovery and unanimous DONE gating.
"""

import base64
import json
import logging
import re
import time
from io import BytesIO
from typing import Dict, List, Optional, Sequence, Tuple

import openai
from PIL import Image

import mm_agents.qwen3vl_agent as upstream_qwen3vl
from mm_agents.qwen3vl_agent import Qwen3VLAgent

from candid.config import DoneGatingConfig, LoopRecoveryConfig
from candid.controller import CandidController, empty_tokens

logger = logging.getLogger("desktopenv.candid.qwen3vl")

# Qwen3-VL Instruct recommended decoding (Qwen3-VL model card), used for every call.
QWEN3VL_EXTRA_BODY = {"top_k": 20, "repetition_penalty": 1.0, "presence_penalty": 1.5}

LOOP_CONFIRMATION_SYSTEM_PROMPT = (
    "You are a reflection agent for a desktop automation task. "
    "Analyze the recent trajectory and current screenshot for repetitive no-progress behavior. "
    "Focus only on loop recovery. Do not judge whether the whole task is complete. "
    "Return only a valid JSON object."
)

LOOP_SELECTOR_SYSTEM_PROMPT = (
    "You select the best loop-recovery action for a desktop automation agent. "
    "The normal action model appears stuck in a repeated local pattern. "
    "Choose exactly one provided candidate. Do not invent a new action. "
    "Prefer a candidate that changes target, action type, menu path, or modality while still making task progress. "
    "Do not choose an action just because it is different; it must be useful for the current screen. "
    "Return only a valid JSON object."
)

DONE_SELECTOR_SYSTEM_PROMPT = (
    "You select the best next action for a desktop automation agent. "
    "Compare the candidates against the task instruction, current screenshot, and recent trajectory. "
    "Choose exactly one provided candidate. Do not invent a new action. "
    "Choose the candidate that is most correct for the current state and most likely to complete the task successfully. "
    "If a candidate claims the task is complete, select it only when the visible state and trajectory clearly support that claim. "
    "Return only a valid JSON object."
)

SELECTOR_OUTPUT_SPEC = (
    "\n\nReturn JSON exactly with keys: "
    "{\"selected_candidate_id\": <integer>, "
    "\"selected_action\": \"candidate parsed action\", "
    "\"reason\": \"short reason\"}"
)

ACTION_DESCRIPTION = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action).
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
        """


def encode_screenshot_without_resize(image_bytes: bytes) -> str:
    """Paper setting: send the screenshot at its native resolution (upstream resizes to a multiple of 32)."""
    buffer = BytesIO()
    Image.open(BytesIO(image_bytes)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def qwen_action_type(action: str) -> str:
    """Coarse action type of a pyautogui line (coordinates and text payloads ignored)."""
    text = re.sub(r"\s+", " ", str(action or "").strip().lower())
    if not text:
        return ""
    if "done" in text or "terminate" in text or "finished" in text:
        return "terminate"
    if "wait" in text:
        return "wait"
    match = re.search(r"pyautogui\.([a-z_]+)\s*\(", text)
    if match:
        action_type = match.group(1)
        if action_type in ["click", "rightclick", "middleclick", "doubleclick"]:
            return action_type
        if action_type in ["typewrite", "write"]:
            return "type"
        if action_type in ["hotkey", "press"]:
            return "key"
        if action_type in ["scroll", "hscroll"]:
            return "scroll"
        if action_type in ["moveto"]:
            return "mouse_move"
        if action_type in ["dragto"]:
            return "drag"
        return action_type
    for marker, action_type in [
        ("left_click", "click"), ("right_click", "right_click"), ("middle_click", "middle_click"),
        ("double_click", "double_click"), ("click", "click"), ("type", "type"), ("hotkey", "key"),
        ("press", "key"), ("key", "key"), ("scroll", "scroll"), ("hscroll", "scroll"),
        ("mouse_move", "mouse_move"), ("move", "mouse_move"), ("drag", "drag"),
    ]:
        if marker in text:
            return action_type
    return re.split(r"[\s(:{,]+", text, maxsplit=1)[0]


def qwen_action_target(action: str) -> Optional[Tuple[int, int]]:
    match = re.search(r"\(([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\)", str(action or ""))
    if not match:
        return None
    try:
        return int(float(match.group(1))), int(float(match.group(2)))
    except (TypeError, ValueError):
        return None


class Qwen3VLCandidAgent(CandidController, Qwen3VLAgent):
    """OSWorld Qwen3-VL agent with CANDID execution control."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        max_tokens: int = 16384,
        top_p: float = 0.8,
        temperature: float = 0.7,
        history_n: int = 4,
        coordinate_type: str = "relative",
        resize_screenshot: bool = False,
        loop_recovery: Optional[LoopRecoveryConfig] = None,
        done_gating: Optional[DoneGatingConfig] = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            max_tokens=max_tokens,
            top_p=top_p,
            temperature=temperature,
            history_n=history_n,
            coordinate_type=coordinate_type,
            api_backend="openai",
            **kwargs,
        )
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.resize_screenshot = resize_screenshot
        self._last_action_messages: Optional[List[Dict]] = None
        self._last_action_tokens = empty_tokens()
        self.candid_init(loop_recovery, done_gating, use_response_repeat_rule=True)

    # ----- model access -----------------------------------------------------------------
    def _chat(self, messages, n, temperature, top_p, max_tokens):
        last_err = None
        for attempt in range(5):
            try:
                return self.client.chat.completions.create(
                    model=self.model, messages=messages, n=n, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, extra_body=QWEN3VL_EXTRA_BODY,
                )
            except Exception as err:
                last_err = err
                logger.warning("vLLM call failed (attempt %d/5): %s", attempt + 1, err)
                time.sleep(5)
        raise last_err

    @staticmethod
    def _usage(response) -> Dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return empty_tokens()
        return {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }

    def call_llm(self, payload, model):
        """Base action call made by the upstream ``predict``; also captures its prompt."""
        self._last_action_messages = payload["messages"]
        response = self._chat(payload["messages"], 1, payload.get("temperature", self.temperature),
                              payload.get("top_p", self.top_p), payload.get("max_tokens", self.max_tokens))
        self._last_action_tokens = self._usage(response)
        return response.choices[0].message.content if response.choices else ""

    def _candid_generate(self, messages, n, temperature, max_tokens):
        response = self._chat(messages, n, temperature, self.top_p, max_tokens)
        return [c.message.content or "" for c in response.choices], self._usage(response)

    # ----- parsing ----------------------------------------------------------------------
    def _candid_parse(self, response: str, ctx: Dict) -> Dict:
        action, codes = self.parse_response(
            response, ctx["width"], ctx["height"], ctx["processed_width"], ctx["processed_height"]
        )
        return {"parsed_action": action, "pyautogui_code": codes, "is_parse_error": not codes}

    def _candid_action_type(self, code: str) -> str:
        return qwen_action_type(code)

    def _candid_target(self, code: str):
        return qwen_action_target(code)

    # ----- prompts ----------------------------------------------------------------------
    def _trajectory_text(self, history_n) -> str:
        if isinstance(history_n, str) and history_n.lower() == "full":
            history_len = len(self.responses)
        else:
            history_len = min(max(0, int(history_n)), len(self.responses))
        if history_len <= 0:
            return "No previous trajectory."
        parts = []
        for idx in range(len(self.responses) - history_len, len(self.responses)):
            action = self.actions[idx] if idx < len(self.actions) else "N/A"
            parts.append(f"Step {idx + 1}\nAssistant response:\n{self.responses[idx]}\nParsed action:\n{action}")
        return "\n\n".join(parts)

    def _candid_confirmation_messages(self, ctx, response, action, codes):
        text = (
            f"Task description:\n{ctx['instruction']}\n\n"
            f"Recent trajectory before the current proposed action:\n"
            f"{self._trajectory_text(self.loop_cfg.trajectory_history_n)}\n\n"
            "Current proposed action before execution:\n"
            f"Assistant response:\n{response}\n\n"
            f"Parsed action:\n{action}\n\n"
            f"PyAutoGUI code:\n{codes}\n\n"
            "Assess whether executing the current proposed action would continue a repetitive no-progress loop. "
            "Focus only on loop recovery. Do not judge whether the whole task is complete. "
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
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ctx['image']}"}})
        return [
            {"role": "system", "content": [{"type": "text", "text": LOOP_CONFIRMATION_SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]

    def _recovery_note(self, loop_obj: Dict) -> str:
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
            "Do not terminate or answer DONE during loop recovery."
            if self.loop_cfg.disallow_done
            else "Do not terminate unless there is clear visible evidence that the task is already complete."
        )
        return (
            "Loop recovery note:\n"
            f"The recent trajectory status: {progress}\n\n"
            "Avoid:\n"
            f"- {avoid_text}\n\n"
            "Try instead:\n"
            "- choose a different target, menu path, keyboard shortcut, or navigation strategy\n"
            f"- {escape}\n\n"
            "Evidence:\n"
            f"{evidence}\n\n"
            "Generate the next action using the normal action format. "
            f"{done_rule}"
        )

    def _candid_recovery_messages(self, ctx, loop_obj):
        """The normal action prompt with ``candidate_history_n`` past screenshots plus a recovery note."""
        history_limit = max(0, int(self.loop_cfg.candidate_history_n))
        current_step = len(self.actions)
        previous_actions = [f"Step {i + 1}: {self.actions[i]}"
                            for i in range(max(0, current_step - history_limit)) if i < len(self.actions)]
        if self.coordinate_type == "absolute":
            resolution = f"* The screen's resolution is {ctx['processed_width']}x{ctx['processed_height']}."
        else:
            resolution = "* The screen's resolution is 1000x1000."
        description = "\n".join([
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.",
            resolution,
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        ])
        tools_def = {
            "type": "function",
            "function": {
                "name_for_human": "computer_use",
                "name": "computer_use",
                "description": description,
                "parameters": {
                    "properties": {
                        "action": {
                            "description": ACTION_DESCRIPTION,
                            "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag",
                                     "right_click", "middle_click", "double_click", "scroll", "wait", "terminate"],
                            "type": "string",
                        },
                        "keys": {"description": "Required only by `action=key`.", "type": "array"},
                        "text": {"description": "Required only by `action=type`.", "type": "string"},
                        "coordinate": {"description": "The x,y coordinates for mouse actions.", "type": "array"},
                        "pixels": {"description": "The amount of scrolling.", "type": "number"},
                        "time": {"description": "The seconds to wait.", "type": "number"},
                        "status": {"description": "The status of the task.", "type": "string",
                                   "enum": ["success", "failure"]},
                    },
                    "required": ["action"],
                    "type": "object",
                },
                "args_format": "Format the arguments as a JSON object.",
            },
        }
        system_prompt = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + json.dumps(tools_def) + """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""
        instruction_prompt = f"""
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {ctx['instruction']}

Previous actions:
{chr(10).join(previous_actions) if previous_actions else "None"}"""

        control = [{"type": "text", "text": self._recovery_note(loop_obj)}]
        messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
        history_len = min(history_limit, len(self.responses))
        if history_len > 0:
            history_responses = self.responses[-history_len:]
            history_screenshots = self.screenshots[-history_len - 1:-1]
            for idx in range(history_len):
                if idx < len(history_screenshots):
                    content = [{"type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{history_screenshots[idx]}"}}]
                    if idx == 0:
                        content.append({"type": "text", "text": instruction_prompt})
                    messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": [{"type": "text", "text": f"{history_responses[idx]}"}]})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ctx['image']}"}},
                {"type": "text", "text": instruction_prompt},
            ] + control,
        })
        return messages

    def _candid_loop_selector_messages(self, ctx, trigger, candidates):
        lines = [
            f"Candidate {c['candidate_id']}:\n"
            f"Parsed action: {c.get('parsed_action', '')}\n"
            f"PyAutoGUI code: {c.get('pyautogui_code', [])}\n"
            f"Action type: {c.get('action_type')}\n"
            f"Target: {c.get('target')}\n"
            f"Model response:\n{c.get('response', '')}"
            for c in candidates
        ]
        user_text = (
            f"Task instruction:\n{ctx['instruction']}\n\n"
            f"Recent trajectory:\n{self._trajectory_text(self.loop_cfg.trajectory_history_n)}\n\n"
            "Loop evidence:\n"
            f"- reason: {trigger.get('reason')}\n"
            f"- proposed repeated action: {trigger.get('proposed_action')}\n"
            f"- blocked action type: {trigger.get('blocked_action_type')}\n"
            f"- blocked target: {trigger.get('blocked_target')}\n\n"
            "Candidate recovery actions:\n\n" + "\n\n".join(lines) + SELECTOR_OUTPUT_SPEC
        )
        return self._image_text_messages(LOOP_SELECTOR_SYSTEM_PROMPT, ctx["image"], user_text)

    def _candid_done_selector_messages(self, ctx, candidates):
        lines = [
            f"Candidate {c['candidate_id']}:\n"
            f"Parsed action: {c.get('parsed_action', '')}\n"
            f"PyAutoGUI code: {c.get('pyautogui_code', [])}\n"
            f"Is DONE: {c.get('is_done')}\n"
            f"Model response:\n{c.get('response', '')}"
            for c in candidates
        ]
        user_text = (
            f"Task instruction:\n{ctx['instruction']}\n\n"
            f"Recent trajectory:\n{self._trajectory_text(self.done_cfg.trajectory_history_n)}\n\n"
            "Candidate actions:\n\n" + "\n\n".join(lines) + SELECTOR_OUTPUT_SPEC
        )
        return self._image_text_messages(DONE_SELECTOR_SYSTEM_PROMPT, ctx["image"], user_text)

    @staticmethod
    def _image_text_messages(system_prompt: str, image_b64: str, text: str) -> List[Dict]:
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                {"type": "text", "text": text},
            ]},
        ]

    # ----- OSWorld agent interface ------------------------------------------------------
    def predict(self, instruction: str, obs: Dict):
        if self.resize_screenshot:
            response, codes = super().predict(instruction, obs)
        else:
            resize = upstream_qwen3vl.process_image
            upstream_qwen3vl.process_image = encode_screenshot_without_resize
            try:
                response, codes = super().predict(instruction, obs)
            finally:
                upstream_qwen3vl.process_image = resize
        # Upstream ``predict`` already recorded this step; CANDID decides on the proposal
        # with the history of *previous* steps only, then records the final action.
        action = self.actions.pop()
        self.responses.pop()

        width, height = Image.open(BytesIO(obs["screenshot"])).size
        processed = self.screenshots[-1]
        processed_width, processed_height = Image.open(BytesIO(base64.b64decode(processed))).size
        ctx = {
            "instruction": instruction,
            "image": processed,
            "width": width,
            "height": height,
            "processed_width": processed_width,
            "processed_height": processed_height,
        }
        proposal = {"response": response, "parsed_action": action, "pyautogui_code": codes}
        final, control_tokens = self.candid_step(
            ctx, proposal, self._last_action_messages, list(self.responses), step=len(self.actions) + 1
        )
        self.responses.append(final["response"])
        self.actions.append(final["parsed_action"])
        logger.info("Token usage: %s", self._last_action_tokens)
        logger.info("CANDID control token usage: %s", control_tokens)
        return final["response"], final["pyautogui_code"]

    def reset(self, _logger=None, vm_ip=None, **kwargs):
        super().reset(_logger)
        self.candid_reset()
