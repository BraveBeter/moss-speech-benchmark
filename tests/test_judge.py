import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

import pytest

from moss_speech_bench import judge
from moss_speech_bench.judge import judge_answer, parse_batch_verdict, parse_verdict
from moss_speech_bench.quality import LocalScorers, evaluate
from moss_speech_bench.storage import write_json


def test_semantic_judge_cache_binding_and_no_credential_persistence(tmp_path, monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(
                dict(
                    model="pinned-judge",
                    choices=[
                        dict(message=dict(content='{"judgment":"correct"}'), finish_reason="stop")
                    ],
                )
            ).encode()

    def send(request, timeout):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", send)
    monkeypatch.setenv("TEST_JUDGE_KEY", "private-token")
    sample = dict(
        question="What is France's capital?", expected="Paris", source_dataset="trivia_qa"
    )
    config = dict(
        judge=dict(
            model="pinned-judge",
            revision="fixed",
            base_url="https://example.test/v1",
            api_key_env="TEST_JUDGE_KEY",
        )
    )
    answer = "The capital of France is Paris."
    result = judge_answer(sample, answer, config, tmp_path)
    assert result["correct"] and result["answer"] == answer
    assert judge_answer(sample, answer, config, tmp_path) == result and len(requests) == 1
    assert requests[0]["max_tokens"] == 1024
    assert "France" in requests[0]["messages"][0]["content"]
    judge_answer(dict(sample, question="Different question?"), answer, config, tmp_path)
    judge_answer(sample, answer, dict(judge=dict(config["judge"], max_tokens=16384)), tmp_path)
    assert len(requests) == 3 and requests[-1]["max_tokens"] == 16384
    assert all("private-token" not in f.read_text() for f in tmp_path.rglob("*.json"))


def test_batch_request_supports_provider_output_limit(tmp_path, monkeypatch):
    from moss_speech_bench.quality import configuration

    requests = []

    def request(binding, cache, deadline):
        requests.append(binding["request"])
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"1":"correct"}'}}]}

    monkeypatch.setattr(judge, "_request", request)
    config_path = tmp_path / "scoring.local.json"
    write_json(
        config_path,
        {
            "judge": {
                "base_url": "https://example.test/v1",
                "model": "custom-model",
                "revision": "fixed",
                "batch_size": 2,
                "batch_max_tokens": 2048,
            }
        },
    )
    config, _ = configuration(config_path)
    sample = dict(id="one", source_dataset="llama_questions", question="Question?", expected="Yes")
    results = judge.judge_batch([(sample, "Yes")], config, tmp_path)
    assert results[0]["correct"]
    assert requests[0]["model"] == "custom-model" and requests[0]["max_tokens"] == 2048


@pytest.mark.parametrize(
    "text", ["yes", '{"judgment":"maybe"}', "the score is [Correct] and the score is [Incorrect]"]
)
def test_malformed_judge_never_falls_back_to_matching(text):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_verdict(text, "llama_questions" if "score" in text else "trivia_qa")


def test_missing_judge_is_unavailable_even_for_identical_answer():
    sample = dict(task="s2t", language="en", expected="Paris", question="Capital?")
    result = evaluate(sample, dict(is_success=True, text="Paris"), None, LocalScorers({}), {})
    assert result["accuracy"]["status"] == "unavailable"


def test_batch_verdict_maps_out_of_order_ids():
    assert parse_batch_verdict('{"2":"incorrect","1":"correct"}', 2) == [True, False]


@pytest.mark.parametrize(
    "reply",
    [
        '{"1":"correct"}',
        '{"1":"correct","2":"incorrect","3":"correct"}',
        '{"1":"correct","1":"incorrect","2":"incorrect"}',
        '{"1":"correct","2":true}',
        '["correct","incorrect"]',
        '```json\n{"1":"correct","2":"incorrect"}\n```',
    ],
)
def test_batch_verdict_rejects_incomplete_or_ambiguous_replies(reply):
    with pytest.raises(ValueError):
        parse_batch_verdict(reply, 2)


def test_batch_gateway_429_retries_with_a_smaller_window(monkeypatch):
    calls = []

    def request(binding, cache, deadline):
        calls.append(binding)
        if len(calls) == 1:
            raise HTTPError("https://example.test", 429, "Throttled", {"Retry-After": "1"}, None)
        return {"response": "ok"}

    monkeypatch.setattr(judge, "_request", request)
    window = judge.BatchRequestWindow()
    assert window.request({"request": {}}, None, None) == {"response": "ok"}
    assert len(calls) == 2 and window.throttles == 1 and window.limit == 10


def test_batch_permits_follow_arrival_order_and_remove_expired_waiters():
    window = judge.BatchRequestWindow()
    window.limit = 1
    window._acquire(None)
    order = []

    def wait_for_permit(index):
        window._acquire(time.monotonic() + 5)
        order.append(index)
        window._release(None, False)

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = []
        for index in range(3):
            jobs.append(pool.submit(wait_for_permit, index))
            deadline = time.monotonic() + 1
            while len(window.pending) != index + 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert len(window.pending) == index + 1
        with pytest.raises(TimeoutError):
            window._acquire(time.monotonic() + 0.01)
        assert len(window.pending) == 3
        window._release(None, False)
        for job in jobs:
            job.result()
    assert order == [0, 1, 2]
