"""Unit tests for the model-agnostic CANDID logic (no OSWorld or model server needed)."""
import json
import re

import pytest

from candid.config import DoneGatingConfig, LoopRecoveryConfig
from candid.controller import CandidController


def click(x, y):
    return f"pyautogui.click({x}, {y})"


class FakeAgent(CandidController):
    """Responses are pyautogui lines (or 'DONE'); scripted per stage."""

    def __init__(self, script, loop=True, done=True, probe=False):
        self.max_tokens = 100
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []
        self.candid_init(LoopRecoveryConfig(enabled=loop),
                         DoneGatingConfig(enabled=done, probe_only=probe))

    def _candid_generate(self, messages, n, temperature, max_tokens):
        stage = messages[0]["stage"]
        self.calls.append((stage, n, temperature))
        return [self.script[stage].pop(0) for _ in range(n)], {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    def _candid_parse(self, response, ctx):
        ok = response == "DONE" or response.startswith("pyautogui.")
        return {"parsed_action": response, "pyautogui_code": [response] if ok else [], "is_parse_error": not ok}

    def _candid_confirmation_messages(self, ctx, response, action, codes):
        return [{"stage": "confirm"}]

    def _candid_recovery_messages(self, ctx, loop_obj):
        return [{"stage": "recovery"}]

    def _candid_loop_selector_messages(self, ctx, trigger, candidates):
        return [{"stage": "loop_select"}]

    def _candid_done_selector_messages(self, ctx, candidates):
        return [{"stage": "done_select"}]

    def _candid_action_type(self, code):
        if code == "DONE":
            return "terminate"
        m = re.search(r"pyautogui\.([a-z]+)\(", str(code).lower())
        return {"hotkey": "key", "write": "type"}.get(m.group(1), m.group(1)) if m else ""

    def _candid_target(self, code):
        m = re.search(r"\((\d+), (\d+)\)", str(code))
        return (int(m.group(1)), int(m.group(2))) if m else None

    def step(self, code):
        proposal = {"response": code, "parsed_action": code, "pyautogui_code": [code]}
        final, _ = self.candid_step({}, proposal, [{"stage": "done_samples"}], [], step=len(self.candid_records) + 1)
        return final["pyautogui_code"][0]


CONFIRM_YES = json.dumps({"loop_detected": True, "strategy_signal": "SWITCH"})
CONFIRM_NO = json.dumps({"loop_detected": False, "strategy_signal": "KEEP"})


def test_rule_needs_r_repeats():
    agent = FakeAgent({"confirm": [CONFIRM_YES], "recovery": ["pyautogui.hotkey('ctrl', 's')"] * 4})
    assert agent.step(click(500, 500)) == click(500, 500)
    assert agent.step(click(530, 520)) == click(530, 520)  # within tau=80: still only 2 occurrences
    assert agent.step(click(510, 490)) == "pyautogui.hotkey('ctrl', 's')"  # 3rd occurrence fires
    assert [c[0] for c in agent.calls] == ["confirm", "recovery"]


def test_far_target_does_not_fire():
    agent = FakeAgent({})
    for x in (100, 300, 500):
        assert agent.step(click(x, 500)) == click(x, 500)
    assert agent.calls == []


def test_model_can_reject_rule_trigger():
    agent = FakeAgent({"confirm": [CONFIRM_NO]})
    for _ in range(3):
        last = agent.step(click(500, 500))
    assert last == click(500, 500)
    assert [c[0] for c in agent.calls] == ["confirm"]


def test_filter_blocks_repeat_done_and_malformed_then_keeps_original():
    agent = FakeAgent({"confirm": [CONFIRM_YES], "recovery": [click(505, 505), "DONE", "garbage", click(480, 520)]})
    for _ in range(3):
        last = agent.step(click(500, 500))
    assert last == click(500, 500)
    record = agent.candid_records[-1]["loop_recovery"]
    assert record["selectable_candidate_ids"] == []
    reasons = {c["candidate_id"]: c["blocked_reason"] for c in record["candidates"]}
    assert reasons == {1: "blocked_repeated_action_type_and_target", 2: "done_disallowed",
                       3: "parse_error", 4: "blocked_repeated_action_type_and_target"}


def test_selector_used_only_with_two_or_more_survivors():
    agent = FakeAgent({
        "confirm": [CONFIRM_YES],
        "recovery": [click(900, 100), "pyautogui.hotkey('ctrl', 's')", click(900, 100), "DONE"],
        "loop_select": [json.dumps({"selected_candidate_id": 2})],
    })
    for _ in range(3):
        last = agent.step(click(500, 500))
    assert last == "pyautogui.hotkey('ctrl', 's')"
    assert agent.calls[-1][0] == "loop_select"
    # duplicate candidate 3 is removed before selection
    assert agent.candid_records[-1]["loop_recovery"]["selectable_candidate_ids"] == [1, 2]


def test_done_accepted_only_when_unanimous():
    agent = FakeAgent({"done_samples": ["DONE"] * 4}, loop=False)
    assert agent.step("DONE") == "DONE"
    agent = FakeAgent({"done_samples": ["DONE", "DONE", click(10, 10), "DONE"]}, loop=False)
    assert agent.step("DONE") == click(10, 10)  # single non-DONE survivor, no selector call
    assert [c[0] for c in agent.calls] == ["done_samples"]


def test_done_selector_and_fallback():
    agent = FakeAgent({"done_samples": [click(10, 10), "DONE", "pyautogui.press('tab')", "DONE"],
                       "done_select": ["not json"]}, loop=False)
    assert agent.step("DONE") == click(10, 10)  # invalid selector output -> first non-DONE candidate
    gate = agent.candid_records[-1]["done_gating"]
    assert gate["unanimous"] is False and gate["num_done"] == 3


def test_probe_only_never_changes_action():
    agent = FakeAgent({"done_samples": [click(10, 10)] * 4}, loop=False, probe=True)
    assert agent.step("DONE") == "DONE"
    assert agent.candid_records[-1]["done_gating"]["unanimous"] is False


def test_k_counts_new_samples_only():
    agent = FakeAgent({"done_samples": ["DONE"] * 4}, loop=False)
    agent.step("DONE")
    assert agent.calls == [("done_samples", 4, 0.7)]
    assert len(agent.candid_records[-1]["done_gating"]["candidates"]) == 5  # original + 4


def test_records_written(tmp_path):
    agent = FakeAgent({}, loop=False, done=False)
    agent.set_result_dir(str(tmp_path))
    agent.step(click(1, 1))
    lines = (tmp_path / "candid.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["final_code"] == [click(1, 1)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
