"""Step 4: multi-turn chat. The model remembers nothing, so we resend the history.

Run:  python -m uv run python steps/04_multi_turn.py
Type a message and press Enter. Type /quit to stop.
"""

import os
import time

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"

# Haiku 5.5 base prices in USD per million tokens (prompts under 100k tokens).
# Hard-coded for now; step 6 turns this into a proper price table.
INPUT_PRICE = 0.10
OUTPUT_PRICE = 0.50

SYSTEM = "You are a concise assistant for on-call engineers."

# The whole conversation lives here, on OUR side. Every call sends all of it.
history: list[dict] = []
total_cost = 0.0


def answer_text(content) -> str:
    """Find the answer by block type, never by position (block 0 may be thinking)."""
    return "".join(block.text for block in content if block.type == "text")


print(f"Chatting with {MODEL}. Type /quit to stop.\n")
turn = 0
while True:
    user_input = input("you> ").strip()
    if user_input in ("/quit", "/exit"):
        break
    if not user_input:
        continue

    turn += 1
    history.append({"role": "user", "content": user_input})

    start = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM,
        messages=history,  # the FULL history, every time
    )
    elapsed = time.perf_counter() - start

    # Append the assistant's reply exactly as received, thinking blocks included.
    # Editing or dropping them breaks the signature check and the prompt cache.
    history.append({"role": "assistant", "content": response.content})

    text = answer_text(response.content)
    print(f"\nclaude> {text or '[no answer text]'}\n")

    usage = response.usage
    thinking = getattr(usage.output_tokens_details, "thinking_tokens", 0) or 0
    cost = (usage.input_tokens * INPUT_PRICE + usage.output_tokens * OUTPUT_PRICE) / 1_000_000
    total_cost += cost
    print(
        f"  [turn {turn}] messages sent: {len(history) - 1} | "
        f"input: {usage.input_tokens} | output: {usage.output_tokens} (thinking {thinking}) | "
        f"stop: {response.stop_reason} | {elapsed:.2f}s | "
        f"${cost:.6f} (session ${total_cost:.6f})\n"
    )

print(f"\n{turn} turns, total ${total_cost:.6f}")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-28, claude-haiku-5-5
#
# | Turn | User message (abridged)             | Msgs sent | In    | Out   | Thinking | Latency | Cost      |
# |------|-------------------------------------|-----------|-------|-------|----------|---------|-----------|
# | 1    | 02:00 UTC alert, likely causes?     | 1         |    55 | 1,301 | 561      | 8.16s   | $0.000656 |
# | 2    | Which would you check first, how?   | 3         | 1,372 |   580 |  58      | 4.09s   | $0.000427 |
# | 3    | What did I say the alert time was?  | 5         | 1,984 |   102 |  69      | 1.15s   | $0.000249 |
# | 4    | Summarise as a handoff note         | 7         | 2,105 |   544 |   0      | 2.62s   | $0.000483 |
# Session total: 4 turns, $0.001815
#
# Answers (abridged): T1 listed 8 scheduled-work causes plus triage tips;
#   T2 said check cron/systemd timers first, with commands; T3 "02:00 UTC,
#   lasts 3 minutes"; T4 a structured handoff note (problem, causes, agreed
#   first step, next step, open items).
#
# Observations:
# - Input grows by exactly the previous turn's FULL output, thinking included:
#     T2 1,372 ≈ 55 + 1,301 + new msg
#     T3 1,984 ≈ 1,372 + 580 + new msg
#     T4 2,105 ≈ 1,984 + 102 + new msg
#   Haiku 5.5 keeps earlier thinking blocks in context, so thinking is paid
#   for twice: once as output, then as input on every later turn.
# - "Memory" (T3) is just the resent history: the model read it again.
# - Adaptive thinking: 561 tokens on the open-ended T1, 0 on the summary in T4.
#   The model decides per request.
# - The long T1 answer (1,301 tokens, despite "concise") inflates every later
#   turn's input. In multi-turn chats, answer length is a cost lever.
# - Cumulative input (5,516) already exceeds cumulative output (2,527) after 4
#   turns. In long chats input dominates, which is why prompt caching matters
#   (step 8).
# - Speed: about 160-210 tokens/s on long outputs. Short outputs (T3, 1.15s for
#   102 tokens) are dominated by fixed overhead / time to first token (step 5).
# - Cache fields not shown here; no cache_control sent, so all input was full
#   price.

#
# Raw output (verbatim, Run 1):
# Note: no thinking TEXT appears below because display defaults to "omitted":
# the model did think (see the thinking token counts), but the API returned an
# empty thinking string plus an encrypted signature, and this script only prints
# thinking text when it is non-empty. Only display="summarized" returns readable text.
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python .\steps\04_multi_turn.py
# Chatting with claude-haiku-5-5. Type /quit to stop.
#
# you>  An alert fires daily at 02:00 UTC for 3 minutes. Likely causes?
#
# claude> A daily alert at 02:00 UTC lasting 3 minutes almost always points to something scheduled. The most likely causes:
#
# 1. **Cron jobs or systemd timers** on the affected host(s), such as batch jobs, report generation, or cleanup scripts. Check `crontab -l`, `/etc/cron.d/`, and `systemctl list-timers`.
# 2. **Database maintenance**: backups, `VACUUM`/`ANALYZE`, index rebuilds, or stats jobs. Check DB scheduled jobs and slow-query logs for 02:00.
# 3. **Backups or snapshots**: volume snapshots, file-level backups, or replication checkpoints that add I/O load.
# 4. **Log rotation or compaction**: logrotate with compression, or compaction/merge in stores like Cassandra, Elasticsearch, Kafka, or RocksDB-based systems.
# 5. **Upstream or downstream batch traffic**: partner data syncs, ETL pipelines, or client applications that run on a schedule and spike load.
# 6. **Cloud provider or platform events**: maintenance windows, autoscaling scheduled actions, managed DB maintenance, or certificate/key rotation.
# 7. **Monitoring artifacts**: synthetic checks, metric rollups, or report jobs in your observability stack that run on a schedule.
# 8. **Cache or TTL expiry**: a large cache flush or DNS/token expiry that causes a thundering herd at a fixed time.
#
# **Quick triage:**
# - Compare what the alert measures (latency, error rate, CPU, queue depth) against other metrics at 02:00. The shape often identifies the culprit (I/O spikes suggest backups or DB jobs; traffic spikes suggest client batches).
# - Check whether it fires on one host or all of them. One host suggests a local cron job; all hosts suggests a shared service or external trigger.
# - Verify the scheduler's timezone. Some systems run jobs in local time, so "02:00 UTC" might actually be a local-time job on a host set to a different zone.
# - Check change logs and deploy history for anything scheduled to run at that time.
#
# If you share the alert's metric and which services it covers, I can narrow this down further.
#
#   [turn 1] messages sent: 1 | input: 55 | output: 1301 (thinking 561) | stop: end_turn | 8.16s | $0.000656 (session $0.000656)
#
# you> Which of those would you check first, and how?
#
# claude> Start with **scheduled jobs on the affected host**. It's the most common cause, it takes about a minute to check, and it's read-only.
#
# **1. Confirm the alert's scope:** Check whether it fires on one host or many. One host points to a local cron or timer. Many hosts point to a shared service or external trigger.
#
# **2. List what runs at 02:00 on that host:**
# ```bash
# # User crontabs and system cron
# crontab -l
# sudo grep -rE '^[^#].*(2\s+\*|\*\s+2)' /etc/crontab /etc/cron.d/ /var/spool/cron/ 2>/dev/null
#
# # systemd timers, with next/last run times
# systemctl list-timers --all
#
# # Check the timezone cron uses. Local time can differ from UTC.
# timedatectl
# ```
#
# **3. Check the logs for that window:**
# ```bash
# # Cron execution log (path varies by distro)
# sudo grep -i "02:0" /var/log/syslog /var/log/cron 2>/dev/null | tail -50
#
# # Or via journald for the last few days
# journalctl --since "yesterday 01:55" --until "yesterday 02:15"
# ```
#
# **4. Match timing against the alert:** If a job starts at 02:00 and the alert lasts 3 minutes, check that job's runtime and resource use during that window (`sar`, node exporter, or your metrics dashboard). A matching start time and duration is strong evidence.
#
# If nothing is scheduled locally, move to the second check: the database and backup schedules, since they're the next most likely cause and are also quick to inspect.
#
#   [turn 2] messages sent: 3 | input: 1372 | output: 580 (thinking 58) | stop: end_turn | 4.09s | $0.000427 (session $0.001083)
#
# you> What did I say the alert time was?. This tests the "memory" that's really just the resent history.
#
# claude> You said the alert fires daily at **02:00 UTC** and lasts **3 minutes**.
#
#   [turn 3] messages sent: 5 | input: 1984 | output: 102 (thinking 69) | stop: end_turn | 1.15s | $0.000249 (session $0.001333)
#
# you>  Summarise this conversation as a handoff note.
#
# claude> **Handoff note: daily 02:00 UTC alert (3 min duration)**
#
# **Problem:** An alert fires daily at 02:00 UTC and lasts about 3 minutes. Cause not yet identified.
#
# **Likely causes considered:**
# - Cron jobs or systemd timers on the affected host(s)
# - Database maintenance (VACUUM, ANALYZE, index rebuilds) or backup jobs
# - Backups or snapshots adding I/O load
# - Log rotation or storage compaction (Cassandra, Elasticsearch, Kafka, etc.)
# - Upstream or downstream batch traffic (partner syncs, ETL, client jobs)
# - Cloud provider maintenance, autoscaling actions, or cert/key rotation
# - Monitoring artifacts (synthetic checks, rollups, report jobs)
# - Cache flushes or TTL/token expiry causing a thundering herd
#
# **Agreed first step:** Check scheduled jobs on the affected host:
# 1. Confirm whether the alert fires on one host or many.
# 2. List cron and systemd timers (`crontab -l`, `/etc/cron.d/`, `systemctl list-timers --all`) and verify the scheduler's timezone (`timedatectl`).
# 3. Check logs for the 01:55–02:15 window (cron logs, `journalctl`).
# 4. Compare job start time and resource use against the alert window.
#
# **Next if nothing found:** Database and backup schedules, then the other causes above.
#
# **Open items:**
# - Which metric or service the alert covers
# - Whether it affects one host or all of them
# - Results of the scheduled-job check
#
#   [turn 4] messages sent: 7 | input: 2105 | output: 544 (thinking 0) | stop: end_turn | 2.62s | $0.000483 (session $0.001815)
#
# you> /quit
#
# 4 turns, total $0.001815
# ----------------------------------------
