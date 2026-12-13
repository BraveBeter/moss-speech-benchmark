"""Cached OpenAudioBench semantic judging through a configured third-party endpoint."""

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

from .judge_prompts import LLAMA_BATCH_PROMPT, PROMPTS, UPSTREAM_COMMIT
from .storage import digest, read_json, write_json

MAX_BATCH_SIZE = 50
BATCH_CONCURRENCY = 32
LLAMA_BATCH_PROTOCOL = "llama-questions-batch-v1"


def judge_max_tokens(spec):
    limit = spec.get("max_tokens", 1024)
    if type(limit) is not int or limit <= 0:
        raise ValueError("Judge max_tokens must be a positive integer")
    return limit


def judge_batch_options(spec):
    concurrency = spec.get("batch_concurrency", BATCH_CONCURRENCY)
    if type(concurrency) is not int or concurrency <= 0:
        raise ValueError("Judge batch_concurrency must be a positive integer")
    max_tokens = spec.get("batch_max_tokens")
    if "batch_max_tokens" in spec and (type(max_tokens) is not int or max_tokens <= 0):
        raise ValueError("Judge batch_max_tokens must be a positive integer")
    return concurrency, max_tokens


def judge_batch_size(spec):
    size = spec.get("batch_size", 1)
    if type(size) is not int or not 1 <= size <= MAX_BATCH_SIZE:
        raise ValueError(f"Judge batch_size must be an integer from 1 to {MAX_BATCH_SIZE}")
    return size


def parse_verdict(text, dataset):
    if dataset == "llama_questions":
        matches = re.findall(r"the score is \[(correct|incorrect)\]", text, re.I)
        if len(matches) != 1:
            raise ValueError("Judge must return one unambiguous verdict")
        return matches[0].lower() == "correct"
    start = text.find("{")
    raw = text[start:] if start >= 0 else text
    value, end = json.JSONDecoder().raw_decode(raw)
    if not isinstance(value, dict) or "{" in raw[end:] or "}" in raw[end:]:
        raise ValueError("Ambiguous Judge response")
    verdict = value.get("judgment", "").lower()
    if verdict not in ("correct", "incorrect"):
        raise ValueError("Invalid Judge judgment")
    return verdict == "correct"


def _judge_spec(config):
    spec = config.get("judge")
    if not spec:
        raise ValueError("Third-party judge configuration is required; no EM fallback")
    url = urlsplit(spec["base_url"])
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Invalid Judge base_url")
    if not spec.get("model") or not spec.get("revision"):
        raise ValueError("Judge model and revision must be explicit")
    return spec


def _read_cached(path, binding):
    saved = read_json(path)
    checksum = saved.pop("_hash", None)
    if checksum != digest(saved) or saved["binding"] != binding:
        raise ValueError("Judge cache binding or hash mismatch")
    return saved


def _request(binding, cache, deadline):
    spec, payload = binding["judge"], binding["request"]
    timeout = float(spec.get("timeout", 120))
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("Judge scoring budget exhausted")
    headers = {"Content-Type": "application/json"}
    key_name = spec.get("api_key_env", "OPENAI_API_KEY")
    if os.environ.get(key_name):
        headers["Authorization"] = "Bearer " + os.environ[key_name]
    request = urllib.request.Request(
        spec["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    attempt = Path(cache) / "attempts" / (digest(binding) + "-" + uuid.uuid4().hex + ".json")
    evidence = dict(binding=binding, response=body)
    write_json(attempt, dict(evidence, _hash=digest(evidence)))
    return body


def _retry_after(value):
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return 4.0
    return max(delay, 1.0) if math.isfinite(delay) else 4.0


class BatchRequestWindow:
    """Share the judge gateway's rate window across all batch scoring cells."""

    def __init__(self, concurrency=BATCH_CONCURRENCY):
        self.concurrency = concurrency
        self.limit = min(16, concurrency)
        self.active = self.successes = self.throttles = 0
        self.paused_until = 0.0
        self.condition = threading.Condition()
        self.pending = deque()

    def _acquire(self, deadline):
        ticket = object()
        with self.condition:
            self.pending.append(ticket)
            try:
                while True:
                    now = time.monotonic()
                    remaining = None if deadline is None else deadline - now
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError("Judge scoring budget exhausted")
                    pause = self.paused_until - now
                    if pause <= 0 and self.active < self.limit and self.pending[0] is ticket:
                        self.pending.popleft()
                        self.active += 1
                        self.condition.notify_all()
                        return
                    timeout = (
                        min(pause, remaining)
                        if pause > 0 and remaining is not None
                        else (pause if pause > 0 else remaining)
                    )
                    self.condition.wait(timeout=timeout)
            finally:
                if ticket in self.pending:
                    self.pending.remove(ticket)
                    self.condition.notify_all()

    def _release(self, retry_after, success):
        with self.condition:
            now = time.monotonic()
            if retry_after is not None:
                self.throttles += 1
                if now >= self.paused_until:
                    self.limit = max(1, self.limit * 2 // 3)
                    self.successes = 0
                self.paused_until = max(self.paused_until, now + retry_after)
            elif success and now >= self.paused_until and self.limit < self.concurrency:
                self.successes += 1
                if self.successes >= 6 * self.limit:
                    self.limit += 1
                    self.successes = 0
            self.active -= 1
            self.condition.notify_all()

    def request(self, binding, cache, deadline):
        for attempt in range(20):
            self._acquire(deadline)
            delay, success = None, False
            try:
                response = _request(binding, cache, deadline)
                success = True
                return response
            except urllib.error.HTTPError as exc:
                if exc.code != 429:
                    raise
                delay = _retry_after(exc.headers.get("Retry-After"))
                exc.close()
                if attempt == 19:
                    raise
            finally:
                self._release(delay, success)


def judge_answer(sample, answer, config, cache, deadline=None):
    spec = _judge_spec(config)
    dataset = sample.get("source_dataset")
    if dataset not in PROMPTS or not sample.get("question"):
        raise ValueError("Judge requires frozen question and source_dataset metadata")
    prompt = PROMPTS[dataset].format(
        question=sample["question"], answer=sample["expected"], prediction=answer
    )
    payload = dict(
        model=spec["model"],
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=judge_max_tokens(spec),
    )
    if "thinking" in spec:
        payload["thinking"] = spec["thinking"]
    binding = dict(request=payload, judge=spec, template_commit=UPSTREAM_COMMIT)
    path = Path(cache) / (digest(binding) + ".json")
    if path.exists():
        return _read_cached(path, binding)
    body = _request(binding, cache, deadline)
    choice = body["choices"][0]
    if choice.get("finish_reason") not in ("stop", None):
        raise ValueError("Judge response was truncated or rejected")
    text = choice["message"]["content"]
    correct = parse_verdict(text, dataset)
    result = dict(
        correct=correct,
        valid=True,
        answer=answer,
        judge_response=text,
        response_id=body.get("id"),
        resolved_model=body.get("model"),
        binding=binding,
    )
    write_json(path, dict(result, _hash=digest(result)))
    return result


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate verdict IDs in Judge batch response")
    return result


def parse_batch_verdict(text, count):
    result = json.loads(text, object_pairs_hook=_unique_keys)
    ids = [str(index) for index in range(1, count + 1)]
    if not isinstance(result, dict) or result.keys() != set(ids):
        raise ValueError("Judge batch response must cover exactly the requested IDs")
    if any(value not in ("correct", "incorrect") for value in result.values()):
        raise ValueError("Judge batch verdicts must be correct or incorrect")
    return [result[item_id] == "correct" for item_id in ids]


def judge_batch(items, config, cache, deadline=None, *, window=None, scope=None):
    """Score ordered, independent LLaMA.QA items in one request and retain the raw reply."""
    spec = _judge_spec(config)
    if not 1 <= len(items) <= judge_batch_size(spec):
        raise ValueError("Judge batch size does not match the configured limit")
    rows = []
    for index, (sample, answer) in enumerate(items, start=1):
        if sample.get("source_dataset") != "llama_questions" or not sample.get("question"):
            raise ValueError("Judge batching requires frozen LLaMA.QA questions")
        rows.append(
            dict(
                id=index,
                question=sample["question"],
                reference=sample["expected"],
                prediction=answer,
            )
        )
    payload = dict(
        model=spec["model"],
        temperature=0,
        messages=[
            dict(role="user", content=LLAMA_BATCH_PROMPT + json.dumps(rows, ensure_ascii=False)),
        ],
    )
    _, max_tokens = judge_batch_options(spec)
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if "thinking" in spec:
        payload["thinking"] = spec["thinking"]
    binding = dict(
        request=payload,
        judge=spec,
        protocol=LLAMA_BATCH_PROTOCOL,
        template_hash=digest(LLAMA_BATCH_PROMPT),
        sample_ids=[s["id"] for s, _ in items],
    )
    if scope is not None:
        binding["cell"] = scope
    key = digest(binding)
    folder = Path(cache) / "batch"
    path = folder / (key + ".json")
    if path.exists():
        group = _read_cached(path, binding)
    else:
        request = window.request if window else _request
        body = request(binding, folder, deadline)
        choices = body["choices"]
        if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError("Judge batch response was truncated or rejected")
        text = choices[0]["message"]["content"]
        verdicts = parse_batch_verdict(text, len(items))
        group = dict(
            binding=binding,
            verdicts=verdicts,
            judge_response=text,
            response_id=body.get("id"),
            resolved_model=body.get("model"),
        )
        write_json(path, dict(group, _hash=digest(group)))
    return [
        dict(
            correct=correct,
            valid=True,
            answer=answer,
            batch_hash=key,
            batch_position=index,
            response_id=group["response_id"],
            resolved_model=group["resolved_model"],
        )
        for index, ((_, answer), correct) in enumerate(zip(items, group["verdicts"]), start=1)
    ]
