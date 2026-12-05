"""Step 7: retries, timeouts and rate limits.

Run:  python -m uv run python steps/07_retries.py
      python -m uv run python steps/07_retries.py --fake-only   (no real API call)

Real failures (429 rate limit, 529 overloaded, timeouts) are rare and random, so
most of this step points the SDK at a FAKE API server on localhost that fails on
purpose. That's free and repeatable. The fake server counts how many requests
actually arrive, which shows the SDK's hidden retries.

What the docs say the Python SDK does (checked 2026-11-28):
  - Retries up to 2 times (3 attempts) by default: connection errors, timeouts,
    408, 409, 429 and 5xx (incl. 529 overloaded).
  - A response header `x-should-retry: true/false` overrides that decision.
  - Waits as long as `retry-after` says; otherwise exponential backoff 0.5-8s.
  - Default timeout is 10 MINUTES. Errors inside a stream are NOT retried.

The last experiment makes one real call to read the rate-limit headers.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"

OK_BODY = {
    "id": "msg_fake", "type": "message", "role": "assistant", "model": "fake-model",
    "content": [{"type": "text", "text": "OK"}],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 1},
}


def error_body(error_type: str) -> dict:
    # The real API's error shape: type, error.type, error.message, request_id.
    return {"type": "error", "error": {"type": error_type, "message": f"fake {error_type}"},
            "request_id": "req_fake"}


class FakeAPI(BaseHTTPRequestHandler):
    """Serves the responses in `script` in order; the last one repeats."""
    script: list[dict] = []
    hits: list[float] = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        FakeAPI.hits.append(time.perf_counter())
        step = FakeAPI.script[min(len(FakeAPI.hits), len(FakeAPI.script)) - 1]
        time.sleep(step.get("delay", 0))  # simulate a slow server
        try:
            if step.get("sse_error"):
                # A 200 stream that starts fine and then fails mid-way.
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                start = {"type": "message_start", "message": {**OK_BODY, "content": [],
                                                               "stop_reason": None}}
                self.wfile.write(f"event: message_start\ndata: {json.dumps(start)}\n\n".encode())
                err = {"type": "error", "error": {"type": "overloaded_error", "message": "fake"}}
                self.wfile.write(f"event: error\ndata: {json.dumps(err)}\n\n".encode())
                return
            status = step["status"]
            body = OK_BODY if status == 200 else error_body(step["error"])
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("request-id", "req_fake")
            for k, v in step.get("headers", {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the client gave up (timeout) before we answered

    def log_message(self, *args):
        pass  # keep the console quiet


server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
threading.Thread(target=server.serve_forever, daemon=True).start()
FAKE_URL = f"http://127.0.0.1:{server.server_address[1]}"

results = []


def run(name: str, script: list[dict], max_retries: int = 2, timeout: float = 30.0,
        stream: bool = False) -> None:
    FakeAPI.script, FakeAPI.hits = script, []
    client = Anthropic(base_url=FAKE_URL, api_key="fake-key",
                       max_retries=max_retries, timeout=timeout)
    request = dict(model="fake-model", max_tokens=10,
                   messages=[{"role": "user", "content": "hi"}])
    start = time.perf_counter()
    try:
        if stream:
            with client.messages.stream(**request) as s:
                for _ in s:
                    pass
        else:
            client.messages.create(**request)
        outcome = "success"
    except anthropic.APIError as e:
        status = getattr(e, "status_code", None)
        outcome = f"{type(e).__name__}" + (f" ({status})" if status else "")
    elapsed = time.perf_counter() - start
    gaps = [f"{b - a:.2f}s" for a, b in zip(FakeAPI.hits, FakeAPI.hits[1:])]
    results.append((name, len(FakeAPI.hits), ", ".join(gaps) or "-", f"{elapsed:.2f}s", outcome))
    print(f"  {name}: {len(FakeAPI.hits)} request(s), {outcome}")


print("=== Fake server experiments ===")
run("1) 529, 529, then 200", [
    {"status": 529, "error": "overloaded_error"},
    {"status": 529, "error": "overloaded_error"},
    {"status": 200}])
run("2) 529 every time", [{"status": 529, "error": "overloaded_error"}])
run("3) 429 with retry-after: 3, then 200", [
    {"status": 429, "error": "rate_limit_error", "headers": {"retry-after": "3"}},
    {"status": 200}])
run("4) 400 bad request", [{"status": 400, "error": "invalid_request_error"}])
run("5) 500 with x-should-retry: false", [
    {"status": 500, "error": "api_error", "headers": {"x-should-retry": "false"}}])
run("6) server takes 3s, timeout 1s, max_retries=1",
    [{"status": 200, "delay": 3}], max_retries=1, timeout=1.0)
run("7) stream: 200, then an error event", [{"sse_error": True}], stream=True)
run("8) 529 every time, max_retries=0", [{"status": 529, "error": "overloaded_error"}],
    max_retries=0)

print("\n| experiment | requests that arrived | gaps between them | total time | outcome |")
print("|---|---|---|---|---|")
for r in results:
    print("| " + " | ".join(str(x) for x in r) + " |")

if "--fake-only" in sys.argv:
    sys.exit()

# 9) One real call: read the request id and the rate-limit headers.
print("\n=== 9) Real call: request id and rate-limit headers ===")
real = Anthropic()
raw = real.messages.with_raw_response.create(
    model=MODEL, max_tokens=200,
    messages=[{"role": "user", "content": "Reply with exactly the word OK."}])
msg = raw.parse()
print(f"request-id : {raw.headers.get('request-id')}  (also msg._request_id: {msg._request_id})")
for k, v in sorted(raw.headers.items()):
    if k.startswith("anthropic-ratelimit") or k == "retry-after":
        print(f"{k:55} {v}")
print(f"answer     : {next(b.text for b in msg.content if b.type == 'text')!r}")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-03, anthropic SDK 2.14.0, defaults unless stated
#
# | experiment                          | requests | gaps         | total | outcome                 |
# |-------------------------------------|----------|--------------|-------|-------------------------|
# | 1) 529, 529, then 200               | 3        | 0.50s, 0.81s | 1.34s | success                 |
# | 2) 529 every time                   | 3        | 0.40s, 0.95s | 1.38s | OverloadedError (529)   |
# | 3) 429 + retry-after: 3, then 200   | 2        | 3.00s        | 3.01s | success                 |
# | 4) 400 bad request                  | 1        | -            | 0.00s | BadRequestError (400)   |
# | 5) 500 + x-should-retry: false      | 1        | -            | 0.00s | InternalServerError     |
# | 6) server 3s, timeout 1s, retries=1 | 2        | 1.47s        | 2.48s | APITimeoutError         |
# | 7) stream 200, then error event     | 1        | -            | 0.08s | APIStatusError (200)    |
# | 8) 529 every time, max_retries=0    | 1        | -            | 0.03s | OverloadedError (529)   |
# Real call: limits 1,000 requests, 500k input tokens, 80k output tokens per minute.
#
# Observations:
# - Retries are invisible. In 1) the server saw 3 requests, the code saw one
#   success. Only server-side counts (or logging) reveal them, so "requests sent"
#   and "calls my code made" are different metrics.
# - Backoff is short: ~0.5s then ~1s (exponential with jitter, cap 8s). With the
#   default 2 retries, the SDK gives up on a sustained overload in ~1.5s (2).
#   A longer outage needs your own policy: a fallback model/provider, a queue, or
#   a clear error to the user.
# - retry-after is obeyed exactly (3.00s in 3).
# - Only transient errors are retried: 400 is not (4), and the server can veto a
#   retry with x-should-retry: false even on a 500 (5).
# - The timeout is PER ATTEMPT, not per call (6): 1s attempt + 0.47s backoff +
#   1s attempt = 2.48s. Worst-case wall time ~ (max_retries + 1) x timeout + backoffs.
#   With defaults (10 min timeout, 2 retries) that is over 30 minutes, so set
#   your own timeout for interactive use.
# - A stream that fails after it starts is NOT retried (7), and the error carries
#   status 200 because the HTTP response had already succeeded. The app must decide:
#   retry from scratch (user may already have seen partial text) or show an error.
# - max_retries=0 surfaces the first failure immediately (8): right when an outer
#   layer (queue, gateway, agent loop) already retries, to avoid retries x retries.
# - Rate limits: 1,000 RPM / 500k ITPM / 80k OTPM. Output is the tightest: at
#   ~300 output tokens per call (thinking included), 80k OTPM is ~266 calls/min,
#   well under 1,000 RPM. Token counts stayed at the full limit after this tiny
#   call while requests dropped to 999: buckets refill continuously.
# - Log the request id (req_...) with every call; it is what support asks for.
#
# Raw output:
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/07_retries.py
# === Fake server experiments ===
#   1) 529, 529, then 200: 3 request(s), success
#   2) 529 every time: 3 request(s), OverloadedError (529)
#   3) 429 with retry-after: 3, then 200: 2 request(s), success
#   4) 400 bad request: 1 request(s), BadRequestError (400)
#   5) 500 with x-should-retry: false: 1 request(s), InternalServerError (500)
#   6) server takes 3s, timeout 1s, max_retries=1: 2 request(s), APITimeoutError
#   7) stream: 200, then an error event: 1 request(s), APIStatusError (200)
#   8) 529 every time, max_retries=0: 1 request(s), OverloadedError (529)
#
# | experiment | requests that arrived | gaps between them | total time | outcome |
# |---|---|---|---|---|
# | 1) 529, 529, then 200 | 3 | 0.50s, 0.81s | 1.34s | success |
# | 2) 529 every time | 3 | 0.40s, 0.95s | 1.38s | OverloadedError (529) |
# | 3) 429 with retry-after: 3, then 200 | 2 | 3.00s | 3.01s | success |
# | 4) 400 bad request | 1 | - | 0.00s | BadRequestError (400) |
# | 5) 500 with x-should-retry: false | 1 | - | 0.00s | InternalServerError (500) |
# | 6) server takes 3s, timeout 1s, max_retries=1 | 2 | 1.47s | 2.48s | APITimeoutError |
# | 7) stream: 200, then an error event | 1 | - | 0.08s | APIStatusError (200) |
# | 8) 529 every time, max_retries=0 | 1 | - | 0.03s | OverloadedError (529) |
#
# === 9) Real call: request id and rate-limit headers ===
# request-id : req_011ChgGNLJQLPyYkbFv9tjqW  (also msg._request_id: req_011ChgGNLJQLPyYkbFv9tjqW)
# anthropic-ratelimit-input-tokens-limit                  500000
# anthropic-ratelimit-input-tokens-remaining              500000
# anthropic-ratelimit-input-tokens-reset                  2026-12-04T07:09:03Z
# anthropic-ratelimit-output-tokens-limit                 80000
# anthropic-ratelimit-output-tokens-remaining             80000
# anthropic-ratelimit-output-tokens-reset                 2026-12-04T07:09:03Z
# anthropic-ratelimit-requests-limit                      1000
# anthropic-ratelimit-requests-remaining                  999
# anthropic-ratelimit-requests-reset                      2026-12-04T07:09:02Z
# anthropic-ratelimit-tokens-limit                        580000
# anthropic-ratelimit-tokens-remaining                    580000
# anthropic-ratelimit-tokens-reset                        2026-12-04T07:09:03Z
# answer     : 'OK'
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli>
