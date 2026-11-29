"""Step 1: one raw call to Claude, printing everything that comes back.

Run:  python -m uv run python steps/01_first_call.py
"""

import os
import time

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# The client reads ANTHROPIC_API_KEY from the environment by itself.
client = Anthropic()
# `or` (not a .get default) so an empty `ANTHROPIC_MODEL=` line in .env also falls back.
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"

# A question that needs a little reasoning, so the model is likely to think first.
SYSTEM = "You are a concise assistant for on-call engineers."
messages = [
    {
        "role": "user",
        "content": (
            "An alert fires every day at 02:00 UTC for about 3 minutes, then clears "
            "on its own. Give the three most likely causes, ranked, one line each."
        ),
    }
]


def call(max_tokens: int, display: str | None = None) -> None:
    extra = {}
    if display:
        # Claude 5 models think by default with display="omitted" (empty thinking
        # text). "summarized" asks for a readable summary of the reasoning.
        extra["thinking"] = {"type": "adaptive", "display": display}

    start = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,  # counts thinking AND answer tokens together
        system=SYSTEM,  # Anthropic: system prompt is a top-level field
        messages=messages,
        **extra,
    )
    elapsed = time.perf_counter() - start

    print(f"\n===== max_tokens={max_tokens} display={display or 'default'} =====")
    # The full raw response: read every field once.
    print(response.model_dump_json(indent=2, exclude_none=True))

    usage = response.usage
    details = usage.output_tokens_details
    print("\n--- what to look at ---")
    print(f"content blocks: {[block.type for block in response.content]}")
    for block in response.content:
        if block.type == "text":
            print(f"answer        : {block.text!r}")
        elif block.type == "thinking":
            print(f"thinking text : {block.thinking!r}  (signature: {len(block.signature)} chars)")
    print(f"stop_reason   : {response.stop_reason}  ('end_turn' = done, 'max_tokens' = cut off)")
    print(f"input tokens  : {usage.input_tokens}")
    print(f"output tokens : {usage.output_tokens}"
          f"  (of which thinking: {getattr(details, 'thinking_tokens', 'n/a') if details else 'n/a'})")
    print(f"latency       : {elapsed:.2f}s")


# 1) Plenty of room. Thinking text is hidden by default: look for an empty
#    thinking block, and compare thinking tokens with the visible answer.
call(max_tokens=2000)

# 2) A tiny budget. Predict first: short answer, cut-off answer, or no answer?
call(max_tokens=50)

# 3) The same question with a readable summary of the thinking.
call(max_tokens=2000, display="summarized")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-28, claude-haiku-5-5
#
# | Call                 | Blocks          | Stop       | In | Out | Thinking | Latency |
# |----------------------|-----------------|------------|----|-----|----------|---------|
# | max 2000, default    | thinking, text  | end_turn   | 75 | 286 | 122      | 2.31s   |
# | max 50, default      | thinking ONLY   | max_tokens | 75 |  50 |  50      | 0.76s   |
# | max 2000, summarized | thinking, text  | end_turn   | 75 | 464 | 243      | 3.59s   |
#
# Call 1 answer (abridged): 1) a scheduled 02:00 job (backup, log rotation,
#   ETL, cron) saturating CPU/I/O; 2) a timed cache/token/certificate refresh;
#   3) an upstream or dependency maintenance window.
# Call 3 thinking summary (abridged): "I'm weighing a daily 02:00 UTC alert...
#   The likeliest culprit looks like a scheduled job... Cache expiry, certificate
#   or token rotation, and DNS or time sync are the other candidates..."
#
# Observations:
# - Thinking is hidden by default: empty `thinking` text plus an encrypted
#   `signature` (1,232 / 972 / 1,580 chars; it grows with the amount of thinking).
# - Call 1: 43% of output tokens (122/286) were thinking. I paid for 286 tokens
#   but saw about 164 tokens of text.
# - Call 2: SILENT FAILURE. All 50 tokens went to thinking, so there is no text
#   block at all, and the call still "succeeded". `content[0].text` would crash
#   (block 0 is thinking). Rules: check stop_reason, find text by block type,
#   leave max_tokens headroom for thinking.
# - Call 3: the summary is readable but written by a separate model; 243 thinking
#   tokens were billed, more than the summary shows. The answer differed from
#   call 1 (non-determinism) and was more actionable ("check crontabs...").
# - Speed: about 125 output tokens/s (286/2.31s, 464/3.59s). Latency is driven
#   by output length.
# - Cost at $0.10 in / $0.50 out per MTok: about $0.00015 + $0.00003 + $0.00024,
#   so about $0.0004 for the whole run. Output dominates even with 75 input tokens.
# - Cache fields all 0: no cache_control sent. Baseline for step 8.
# - Bug found first: an empty `ANTHROPIC_MODEL=` in .env sent model "" (400
#   invalid_request_error). Fixed with `os.environ.get(...) or default`.

#
# Raw output (verbatim, Run 1):
# Note: calls 1-2 use the default display ("omitted"), so the thinking block has
# "thinking": "" plus a signature. Only call 3 (display="summarized") has text.
# ----------------------------------------
# ===== max_tokens=2000 display=default =====
# {
#   "id": "msg_011ChVU4xTd6yPTfh517zYdV",
#   "content": [
#     {
#       "signature": "CAQSkwcKEAgUGAI4AUIIdGhpbmtpbmcSDO8DVkrpn8HEOrmMYRoMi268r7VVmNqSV6h3IjA6GO4zgkqZo2T/jkjx2tvpXCDUY6hgDG7rHA29m4PYAPFhJxebS4E8xzFu7PTa+vQqsAY8Z7PBxi2ffJBCHo8yXG072M1knGuD3sNs39M2GylrRCncfcFXUGvGqvRDl5sL4p9q9C8yHVc24fjtj36Vhi0dw9SLEm9tD1WpZcHqfEgDdF4X2+ZlSKBhWFMzmJNrMBzdx3HTDd9bm1fJODJRHoPjYhGO2bnRtH/3RhTWf3ByUd0+XUx81AajKJhFT26AGFsRIPXL62R8GYXJS6RBvpi7aZUjG2LvIp9P5AlbrbvOPH0C51qdd54i4gGegWyPR6YT5Hmd1qH/IWxMv5YNPBJzbSesYuuayzReJUtJXin18zU3l9MxxqG4cZdH9xyjpndplVraYocCTiZBH6bwobzClwJAwKgbgtTvjJz+oihol0286c1J77H1cKLRrpQUrfBnGVSIrlq+zENC4y/vWOFkKqUQ3Lf7x15lo6qRMaCUhU2Hx9aFerkuMksrUFgRRw6uiGKcfXzHqwS8zco6lry/BtnEBQM8qgxI6lR4KMOpEv3UDa/HL5Diszs7fJuX7CB73YrH7DRXkHtWoMj8OB3i1ReS0dh2VzOKoZkbCSHKPGcvhH9oRSSkziWgYLTZg7BFtXOt+/UZRe38eWQ+LvFXuzCM7MPqSSUF8p8O0yQ3bvu52virzw4yqjTJ+lz3rvCZKreMniYwEzygIEnlDJzyaPkgSCuZYhoxtr8x2wwnEc2QIMQgHaFZkjPx2GC3HO+IryWhqy9wuAQp+wikJOyWGMZivmLadDxMv71ItKzdKaIfXUdwPB9HNBtpU1u5U4KB78pWhH3XLdA7zIeyC5LuHj1+ceFkctjzpWA7W8Obtb5oXZbnmBpATqzE/SUcAB2YgKdSvnpcbUszlqGCyPHShZi+S4mc4d652PyQlKQTDMu7lAu0x5BPEYMsfvAJmxiu1uVycbnw92cTr9zztAzUfEMiSUUD+eUXc5cFgmODs9esGQ1/ExWtm6nSOuGtEmA1D4evdaz6YdpTS0vKebFaRmMJeKP8LtwYCXKjTmt0hacvFp0dGGvk1B2JC1nHzVW97FVqM/Zq8kKvDun5vtACZ/3A3eSCLgu1qVuEHm9E0Vv1xl5BFkuClkzvUXTnW34YAQ==",
#       "thinking": "",
#       "type": "thinking"
#     },
#     {
#       "text": "1. **A scheduled job at 02:00 UTC** (backup, log rotation, batch ETL, or cron task) is saturating CPU, I/O, or connections for about 3 minutes.\n2. **A timed cache, token, or certificate refresh** (or a nightly cache flush) causes a brief spike in latency or errors while it repopulates.\n3. **An upstream or dependency maintenance window** (vendor, DB replica, or cloud provider job) is briefly degrading a service you call.",
#       "type": "text"
#     }
#   ],
#   "model": "claude-haiku-5-5",
#   "role": "assistant",
#   "stop_reason": "end_turn",
#   "type": "message",
#   "usage": {
#     "cache_creation": {
#       "ephemeral_1h_input_tokens": 0,
#       "ephemeral_5m_input_tokens": 0
#     },
#     "cache_creation_input_tokens": 0,
#     "cache_read_input_tokens": 0,
#     "inference_geo": "global",
#     "input_tokens": 75,
#     "output_tokens": 286,
#     "output_tokens_details": {
#       "thinking_tokens": 122
#     },
#     "service_tier": "standard",
#     "speed": "standard"
#   }
# }
#
# --- what to look at ---
# content blocks: ['thinking', 'text']
# thinking text : ''  (signature: 1232 chars)
# answer        : '1. **A scheduled job at 02:00 UTC** (backup, log rotation, batch ETL, or cron task) is saturating CPU, I/O, or connections for about 3 minutes.\n2. **A timed cache, token, or certificate refresh** (or a nightly cache flush) causes a brief spike in latency or errors while it repopulates.\n3. **An upstream or dependency maintenance window** (vendor, DB replica, or cloud provider job) is briefly degrading a service you call.'
# stop_reason   : end_turn  ('end_turn' = done, 'max_tokens' = cut off)
# input tokens  : 75
# output tokens : 286  (of which thinking: 122)
# latency       : 2.31s
#
# ===== max_tokens=50 display=default =====
# {
#   "id": "msg_011ChVU57SdJe9b4LoUkQaBg",
#   "content": [
#     {
#       "signature": "CAQS0gUKEAgUGAI4AUIIdGhpbmtpbmcSDOLIWsIE7gVKXZ65sxoMtD3O1ruZqSfNNCFgIjDykleUwbJ2XnWPY8+GCIiJct46apUp23tAZIefuugN5Wr6z9vmy7rreOQfeH0i/MUq7wQuDyGd4+wDU3vEIUPvGFIcWb7C4YBsY12eD4/zfQ74zhcgOblyw59XzJREhPisFYuLHwN2x50JPBV+e7Kmgd3xAy9HKfEsUyLVSMzND3bvMx30vzLMOwePeWvxTeP+Z6X6G4SMCukuFKitKZfovJPzOqz3rX/OIF4ZZgbmKpohmEogkZugS0Glq6vQ0sIEeB4nENjhdZbBqxEtuB2KQTePm7H5SEpqS8WTtiFhe+AQBPualBMyExzNdVdRypbELk42KkXfRjM1rcgDUmiZ/pr/UT8xkkRSBHGeCmP+PZJkhXR72K1uhmMeme2Pp7ckIrTr/qRs2l+1dDsod+ofJWXDpkowqVWtquUojhynEsLqYPhU1mSybyoawKO5HChm81MiC/j/FSfv80X49exOX91LyeLOU6+o94Oq0hN2Je+EQaPOwH2v71lrP9xGtAU6NdHFRGEBJqtehQV6ys38+91GGw2HhG4GUqpWqSP7hYHBapXGrxqMW7rZoYITVhKA409ZC/Bk4cxYYLxlaVlEzQPNFIA3k95nSh4KCz35x1R1AfjuTxln5f17zQelbajMJ4+X4aUrLK4NJSn0xUDsropterogXP1m8IshxM5zSUNY4c/a/WacnjEU+w8MDpb3ANWTeVuVZals2Zavi4XZXUTVrAJhlV9ocDfjvc8tvORrENwivboFDbBYgtyv1l5wwZsr6GsLS2I5HW33ofR8nXn8KNO8hq9vdFhzDvH+eBJl+cJl6I1qNJPGp5XdsJZ6vMOBWRmGUeM8dL6Ix7BHSGi+a0IdiUAOkDvv+rPpgLVv0TTyaUp6EhFVSgW+z5/lUBgB",
#       "thinking": "",
#       "type": "thinking"
#     }
#   ],
#   "model": "claude-haiku-5-5",
#   "role": "assistant",
#   "stop_reason": "max_tokens",
#   "type": "message",
#   "usage": {
#     "cache_creation": {
#       "ephemeral_1h_input_tokens": 0,
#       "ephemeral_5m_input_tokens": 0
#     },
#     "cache_creation_input_tokens": 0,
#     "cache_read_input_tokens": 0,
#     "inference_geo": "global",
#     "input_tokens": 75,
#     "output_tokens": 50,
#     "output_tokens_details": {
#       "thinking_tokens": 50
#     },
#     "service_tier": "standard",
#     "speed": "standard"
#   }
# }
#
# --- what to look at ---
# content blocks: ['thinking']
# thinking text : ''  (signature: 972 chars)
# stop_reason   : max_tokens  ('end_turn' = done, 'max_tokens' = cut off)
# input tokens  : 75
# output tokens : 50  (of which thinking: 50)
# latency       : 0.76s
#
# ===== max_tokens=2000 display=summarized =====
# {
#   "id": "msg_011ChVU5Ag6FQmiAVvtQRGS7",
#   "content": [
#     {
#       "signature": "CAQSmQkKEAgUGAI4AUIIdGhpbmtpbmcSDOz8+EioRF9dQT8PcBoMjtKn3NfDJCNnl2G3IjDVQzZFa+vugTjJMXF4NmZcfcZe4AkUBaWmgWArolK4cxr+ssBzXQqffctxUsF1+hYqtghNJ5eQve0bcMPEVSCKGwpB2hVVrBTYO+7VQ+7WzQxAeepRI3S6aW+nY5ydXeb+XJT/ZjWWPfLjvnhLD06D7Of6UJESyVE1v96jvLT1NRJ/q2MxGOaMvm9GZQRwdEUSjUtRKn1rdYpW+Lv3Y2lLwOZVqOFtKZtvuRFuYv72wRFbo1LmL/NLBofGfkhhn+II8hj2wzmv2Op+aY9/f/A5ZfM7qz4H+Tfj9ZN/beQEkhcd+qImBK82wXolfRrkaSp5x2S3IUn4NSFoKPczAtPevciHSfWGo9WN+6d+r97Ryi+z3ZesKScJCDvJACvGE+cLUoFFcjFSvdZ+fM31Nl/VOL5AhnS0RCtiR5wH9BIKM43mr0l0KFieKKCtvdI2ZXS0fChZbevfNb8oQR7r5TquqBx7HL+LFJZjPRGCnAkpZK4ldQzUKTgj2DrDQ5NBQhE+IKzvpQXu08StGkIDBbwY/pL+KIODfgWiaZ4xg1sqwAQyXyuXZxLlB9iY0EcrYN0T3N89eKTBj8P41SjIkwSlXu8HJDM3kdsk5kDrPvnYsWfd0QzWpOo67FbpLV7FzbfEqpA5YscLunE+sXlTjmmveDhWUBkmelqfdb3CNicqVT3/JR07GHo9dtmMBtpxAlVcHUVb+Y2oBrL2uGx+Y26m5LoIRmSRNPPwe9UgUjkNErVCa+uetV/l+PdsRLiZgKzDVN9EcAiaP4znLuTnStlIxsAZgqsD84XOmCRq9JL1pgZ42G2kdHQ30l5ZdeH8P3G6hu0nDqbwsNiRFx0AkToHKx0OJogxeb/3ycXh0ih/OhCuE5+rFPxp4ab0uAC4bagNmrYVD2RSvy3F4OUoXNp2b+IEfX5Lp/H7By4poyX0vu1IJa4EjukuLgwFeRirtW1MRVw+GyugCFaQE1x5XWJvh4Qb5VrgGlQKWySy3uMX3KG3P/EjqubxxUYIQvIOz+tRAcUVtfdKYW1tGEXhr0mJ7shE20jLf1Ez2BsJ3FRY6T7arI8vDGMxHQqJIzLYZMt4fxwHqrSn1q9HUopq3r20w23hxGVqAGie/Co0sYUy+WGmgJj/jb3X2ClpEhjhNyQcWRPUEriPmUrz/vWu/ULg3vTxduKkouGquiTqc508DtM9YZ5457illxe2nBT/mRNWNnkFdVK8WeryKmLbIKzRVbjybdy9zZbzMf1iJdhb15ISDGo6EVbRU/kmLN5FXxfs+7qoD30yqNRbUNlC71/XxsRGnvylaHQb9ybqkxSPLHVkoulY2ngKp3+09aBp3BuUMtxNGHF3az9Hl6dkPAYPi6aumEUltHySNthGe/c7Uv4rvZUqC3Yt33Y3QaKnJCqOBmN81HouGCkUlcjPWfsmRnpczEUegCZ49IQzs+8SmiI8/XtmqdzQN8DtoCt6+ouGp/xAcLDr3FjGP70RS8oScwKYTQMiWw/uGAE=",
#       "thinking": "I'm weighing a daily 02:00 UTC alert that lasts about 3 minutes and clears on its own. The likeliest culprit looks like a scheduled job, such as a backup, log rotation, or batch process, that overlaps with that time and eats resources. Cache expiry, certificate or token rotation, and DNS or time sync are the other candidates I'm considering, with scheduled maintenance ranked second.\n\nI'm also considering whether a database or dependency maintenance task like vacuum, analyze, or a snapshot, or a mass cache expiry, could be causing it. A third possibility is an upstream provider or a scheduled task on another system, such as a nightly partner sync, a CDN purge, or a cloud maintenance window.\n\n",
#       "type": "thinking"
#     },
#     {
#       "text": "1. **A scheduled job at 02:00 is saturating a resource** (cron, backup, log rotation, or batch ETL). Check crontabs, systemd timers, and the job scheduler for 02:00 entries on the affected host or its dependencies.\n2. **Database or cache maintenance is causing a stall** (vacuum/analyze, snapshot, or a mass key expiry or cache rebuild). Check DB and cache logs for activity at that time.\n3. **An external or upstream process is hitting you** (a partner's nightly sync, a CDN purge, or a cloud provider maintenance window). Check the upstream's schedule and your provider's maintenance notices.",
#       "type": "text"
#     }
#   ],
#   "model": "claude-haiku-5-5",
#   "role": "assistant",
#   "stop_reason": "end_turn",
#   "type": "message",
#   "usage": {
#     "cache_creation": {
#       "ephemeral_1h_input_tokens": 0,
#       "ephemeral_5m_input_tokens": 0
#     },
#     "cache_creation_input_tokens": 0,
#     "cache_read_input_tokens": 0,
#     "inference_geo": "global",
#     "input_tokens": 75,
#     "output_tokens": 464,
#     "output_tokens_details": {
#       "thinking_tokens": 243
#     },
#     "service_tier": "standard",
#     "speed": "standard"
#   }
# }
#
# --- what to look at ---
# content blocks: ['thinking', 'text']
# thinking text : "I'm weighing a daily 02:00 UTC alert that lasts about 3 minutes and clears on its own. The likeliest culprit looks like a scheduled job, such as a backup, log rotation, or batch process, that overlaps with that time and eats resources. Cache expiry, certificate or token rotation, and DNS or time sync are the other candidates I'm considering, with scheduled maintenance ranked second.\n\nI'm also considering whether a database or dependency maintenance task like vacuum, analyze, or a snapshot, or a mass cache expiry, could be causing it. A third possibility is an upstream provider or a scheduled task on another system, such as a nightly partner sync, a CDN purge, or a cloud maintenance window.\n\n"  (signature: 1580 chars)
# answer        : "1. **A scheduled job at 02:00 is saturating a resource** (cron, backup, log rotation, or batch ETL). Check crontabs, systemd timers, and the job scheduler for 02:00 entries on the affected host or its dependencies.\n2. **Database or cache maintenance is causing a stall** (vacuum/analyze, snapshot, or a mass key expiry or cache rebuild). Check DB and cache logs for activity at that time.\n3. **An external or upstream process is hitting you** (a partner's nightly sync, a CDN purge, or a cloud provider maintenance window). Check the upstream's schedule and your provider's maintenance notices."
# stop_reason   : end_turn  ('end_turn' = done, 'max_tokens' = cut off)
# input tokens  : 75
# output tokens : 464  (of which thinking: 243)
# latency       : 3.59s
# ----------------------------------------
