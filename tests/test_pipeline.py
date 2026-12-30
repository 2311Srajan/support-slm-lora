import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate  # noqa: E402
from common import DATA, REPORTS, SETS, labels, parse, read_jsonl, score  # noqa: E402
from prepare_data import key  # noqa: E402


def test_no_ticket_wording_is_shared_between_train_and_tests():
    files = ("train", "dev", "train_casual", "train_regional")
    train = {key(r["text"]) for f in files for r in read_jsonl(DATA / f"{f}.jsonl")}
    for name in (*SETS, "regional_test"):
        assert not train & {key(r["text"]) for r in read_jsonl(DATA / f"{name}.jsonl")}


def test_every_intent_is_in_every_file():
    for name in ("train", "dev", "train_casual", "train_regional", *SETS, "regional_test"):
        assert {r["intent"] for r in read_jsonl(DATA / f"{name}.jsonl")} == set(labels())


@pytest.mark.parametrize("reply,want", [
    ("get_refund", "get_refund"), (" Get_Refund.\n", "get_refund"), ("get refund", "get_refund"),
    ("get_refund or track_refund", "invalid"), ("", "invalid"), ("refund", "invalid")])
def test_parse(reply, want):
    assert parse(reply, {"get_refund", "track_refund"}) == want


def test_score():
    rows = [{"intent": "a", "pred": "a", "ms": 1}, {"intent": "a", "pred": "b", "ms": 2},
            {"intent": "b", "pred": "b", "ms": 3}, {"intent": "b", "pred": "invalid", "ms": 100}]
    s = score(rows)
    assert (s["correct"], s["invalid"], s["p50_ms"], s["p95_ms"], s["macro_f1"]) == (2, 1, 2, 100, 0.5833)


def test_loss_covers_only_the_answer():
    from train_lora import collate, encode

    class Tok:
        eos_token_id = 0
        def apply_chat_template(self, m, **_): return "PROMPT"
        def __call__(self, text, **_): return {"input_ids": [ord(c) for c in text]}
    ids, lab = encode(Tok(), {"text": "x", "intent": "ab"})
    assert ids[-3:] == lab[-3:] == [97, 98, 0] and set(lab[:-3]) == {-100}
    batch = collate([(ids, lab), ([1], [1])], 9)
    assert batch["attention_mask"][1].tolist() == [1] + [0] * (len(ids) - 1)
    assert batch["labels"][1].tolist() == [1] + [-100] * (len(ids) - 1)


def test_gemini_reply_tokens_and_retry(monkeypatch):
    calls = []

    def fake(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {}, io.BytesIO(b"limit"))
        return io.BytesIO(json.dumps({
            "candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "track_order"}]}}],
            "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 3, "thoughtsTokenCount": 7}}).encode())
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(evaluate.urllib.request, "urlopen", fake)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    got = evaluate.with_retry(evaluate.gemini("m"), "where is it")
    assert (got["reply"], got["in_tokens"], got["out_tokens"], len(calls)) == ("track_order", 150, 10, 2)
    assert "test" not in calls[0].full_url      # the key stays out of the address


def test_saved_scores_match_the_saved_answers():
    for path in REPORTS.glob("score_*.json"):
        report = json.loads(path.read_text())
        for name, saved in report["sets"].items():
            assert score(read_jsonl(REPORTS / f"answers_{report['system']}_{name}.jsonl")) == saved
