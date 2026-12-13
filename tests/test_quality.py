import io
import json
from threading import Barrier, Lock

import pytest
from helpers import args, workload

from moss_speech_bench import quality
from moss_speech_bench.cli import run
from moss_speech_bench.storage import read_json, write_json


async def test_four_modalities_first_round_quality_without_regeneration(
    server, tmp_path, monkeypatch
):
    path = workload(tmp_path, tasks=("t2t", "t2s", "s2t", "s2s"))
    output = tmp_path / "result"
    await run(
        args(
            path,
            server[0],
            output,
            "--samples",
            "llama_questions=2",
            "--repeats",
            "2",
            "--warmup",
            "0",
        )
    )
    before = (output / "performance.json").read_bytes()
    sent = len(server[1]["payloads"])
    calls = []

    class Scorers:
        def __init__(self, config):
            pass

        def transcribe(self, audio, language):
            assert audio.is_file() and language == "en"
            return "Paris"

        def judge(self, sample, answer):
            calls.append(sample["id"])
            return dict(correct=True, valid=True, answer=answer)

        def utmos(self, audio):
            return 4.0

    monkeypatch.setattr(quality, "LocalScorers", Scorers)
    scored = quality.score(output)
    assert scored["status"] == "complete" and len(calls) == 8
    assert len(scored["cells"]) == 4 and all(key.endswith("r1") for key in scored["cells"])
    for name, cell in scored["cells"].items():
        assert cell["metrics"]["accuracy"]["value"] == 1
        assert ("utmos" in cell["metrics"]) == ("t2s" in name or "s2s" in name)
    assert quality.score(output)["cells"] == scored["cells"] and len(calls) == 8
    assert quality.quality_report(output)["cells"] == scored["cells"]
    assert (output / "performance.json").read_bytes() == before and len(
        server[1]["payloads"]
    ) == sent
    frozen_quality = (output / "quality.json").read_bytes()
    changed = read_json(output / "quality.json")
    removed = changed["selection"].pop()
    changed["cells"].pop(removed)
    write_json(output / "quality.json", changed)
    with pytest.raises(ValueError, match="selection mismatch"):
        quality.read_quality(output)
    (output / "quality.json").write_bytes(frozen_quality)
    entry = next(iter(scored["cells"].values()))["records"][0]["path"]
    write_json(output / entry, {"changed": True})
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        quality.read_quality(output)


async def test_missing_and_failed_scores_preserve_denominator_and_retry(
    server, tmp_path, monkeypatch
):
    path = workload(tmp_path, tasks=("t2t",), questions=("Question?", "HTTP_FAIL"))
    output = tmp_path / "result"
    await run(
        args(
            path,
            server[0],
            output,
            "--samples",
            "llama_questions=2",
            "--repeats",
            "1",
            "--warmup",
            "0",
        )
    )
    partial = quality.score(output)
    cell = next(iter(partial["cells"].values()))
    assert partial["status"] == "partial"
    assert cell["metrics"]["accuracy"]["expected"] == 2
    assert cell["metrics"]["accuracy"]["statuses"]["unavailable"] == 1
    monkeypatch.setattr(quality.LocalScorers, "judge", lambda *a: dict(correct=True, valid=True))
    retried = quality.score(output)
    metric = next(iter(retried["cells"].values()))["metrics"]["accuracy"]
    assert retried["status"] == "partial" and metric["scored"] == 1
    assert metric["value"] == 0.5 and metric["evaluated_accuracy"] == 1
    assert list((output / "quality").glob("*/attempts/*/*.json"))


async def test_quality_budget_and_legacy_options_are_explicit(server, tmp_path):
    path = workload(tmp_path, tasks=("t2t",))
    output = tmp_path / "result"
    await run(
        args(
            path,
            server[0],
            output,
            "--samples",
            "llama_questions=1",
            "--repeats",
            "1",
            "--warmup",
            "0",
        )
    )
    with pytest.raises(ValueError, match="positive and finite"):
        quality.score(output, time_budget=float("nan"))
    score = tmp_path / "score.json"
    write_json(score, dict(qa_metric="legacy_em"))
    with pytest.raises(ValueError, match="Unsupported scoring"):
        quality.score(output, score)


async def test_llama_batch_length_is_retained_and_only_failed_group_is_retried(
    server, tmp_path, monkeypatch
):
    config_path = workload(tmp_path, tasks=("t2s",))
    output = tmp_path / "result"
    await run(
        args(
            config_path,
            server[0],
            output,
            "--samples",
            "llama_questions=51",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--concurrency",
            "16",
        )
    )
    wav_count = len(server[1]["payloads"])
    monkeypatch.setattr(quality.LocalScorers, "transcribe", lambda *args: "Paris")
    monkeypatch.setattr(quality.LocalScorers, "utmos", lambda *args: 4.0)
    attempts = []
    lock = Lock()

    def request_judge(request, timeout):
        payload = json.loads(request.data)
        assert "max_tokens" not in payload
        assert payload["thinking"] == {"type": "disabled"}
        prompt = payload["messages"][0]["content"]
        items = json.loads(prompt.split("Input items:\n", 1)[1])
        assert [item["id"] for item in items] == list(range(1, len(items) + 1))
        assert all(item["prediction"] == "Paris" for item in items)
        verdicts = {str(item["id"]): "correct" for item in reversed(items)}
        with lock:
            truncated = len(items) == 50 and items not in attempts
            attempts.append(items)
        return io.StringIO(
            json.dumps(
                dict(
                    choices=[
                        dict(
                            message=dict(content=json.dumps(verdicts)),
                            finish_reason="length" if truncated else "stop",
                        )
                    ]
                )
            )
        )

    monkeypatch.setattr("urllib.request.urlopen", request_judge)
    config = tmp_path / "score.json"
    write_json(
        config,
        dict(
            judge=dict(
                base_url="https://example.test/v1",
                model="pinned-judge",
                revision="fixed",
                thinking={"type": "disabled"},
                batch_size=50,
                max_tokens=16384,
            )
        ),
    )
    scored = quality.score(output, config)
    metrics = next(iter(scored["cells"].values()))["metrics"]
    assert scored["status"] == "partial" and metrics["accuracy"]["scored"] == 1
    assert metrics["accuracy"]["expected"] == metrics["utmos"]["scored"] == 51
    assert len(list((output / "quality/judge/batch/attempts").glob("*.json"))) == 2
    assert len(list((output / "quality/judge/batch").glob("*.json"))) == 1
    retried = quality.score(output, config)
    assert retried["status"] == "complete"
    assert sorted(map(len, attempts)) == [1, 50, 50]
    assert attempts[-1] == next(items for items in attempts[:-1] if len(items) == 50)
    assert quality.read_quality(output) == retried
    assert quality.score(output, config)["cells"] == retried["cells"]
    assert len(attempts) == 3 and len(server[1]["payloads"]) == wav_count


async def test_two_llama_cells_share_the_concurrent_judge_pool(server, tmp_path, monkeypatch):
    path = workload(tmp_path, tasks=("t2t", "s2t"))
    output = tmp_path / "result"
    await run(
        args(path, server[0], output, "--repeats", "1", "--warmup", "0", "--concurrency", "16")
    )
    ready = Barrier(12)
    calls = []
    lock = Lock()

    def request_group(self, items, window, cell):
        assert len(items) == 50
        assert window.limit == window.concurrency == 12
        with lock:
            calls.append((cell, window))
        ready.wait(timeout=10)
        return [dict(correct=True, valid=True) for _ in items]

    monkeypatch.setattr(quality.LocalScorers, "judge_batch", request_group)
    config = tmp_path / "score.json"
    write_json(
        config,
        dict(
            judge=dict(
                base_url="https://example.test/v1",
                model="pinned-judge",
                revision="fixed",
                batch_size=50,
                batch_concurrency=12,
            )
        ),
    )
    scored = quality.score(output, config)
    assert scored["status"] == "complete"
    assert scored["contract"]["judge_templates"]["llama_batch"]["concurrency"] == 12
    assert len(calls) == 12 and len({window for _, window in calls}) == 1
    assert all(cell["metrics"]["accuracy"]["scored"] == 300 for cell in scored["cells"].values())


def test_codec_error_rates_are_corpus_weighted_and_failures_are_counted():
    rows = [
        dict(
            metrics=dict(
                wer=dict(
                    status="scored",
                    value=dict(
                        substitutions=0, deletions=1, insertions=0, hits=hits, wer=1 / (hits + 1)
                    ),
                )
            )
        )
        for hits in (1, 9)
    ]
    rows.append(dict(metrics=dict(wer=dict(status="failed"))))
    metric = quality.aggregate(rows)["wer"]
    assert metric["expected"] == 3 and metric["scored"] == 2
    assert metric["value"] == 2 / 12 and metric["mean"] == 0.3
