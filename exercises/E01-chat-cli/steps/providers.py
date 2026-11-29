"""Step 2: one interface over two providers (Claude API and Foundry/OpenAI-style).

Not run directly; step 3 uses it. Read it top to bottom: it is mostly a list of
the differences you have to paper over.

    Claude API                          Foundry (OpenAI-compatible)
    system: top-level field             system: first item in messages
    answer: content[] blocks by type    answer: choices[0].message.content
    stop_reason: end_turn/max_tokens    finish_reason: stop/length/content_filter
    input_tokens EXCLUDES cached        prompt_tokens INCLUDES cached
    thinking blocks + signature         reasoning_tokens count only
    API key                             Entra ID token (az login)
    model name                          deployment name

The trade-off of any neutral interface: it keeps only what both sides share.
Here the history is plain text, so Claude's thinking blocks (and signatures)
are NOT sent back on later turns. That changes input token counts and can
change quality. Frameworks make the same trade-off; now you know where it is.
"""

import os
import time
from dataclasses import dataclass
from typing import Protocol

# Normalised stop reasons: one vocabulary for logs and alerts.
STOP_MAP = {
    "end_turn": "end_turn", "stop_sequence": "end_turn", "stop": "end_turn",
    "max_tokens": "max_tokens", "length": "max_tokens",
    "refusal": "refusal", "content_filter": "content_filter",
    "tool_use": "tool_use", "tool_calls": "tool_use",
}


@dataclass
class Reply:
    provider: str
    model: str                # the model that actually answered
    text: str
    stop: str                 # normalised (STOP_MAP)
    raw_stop: str | None      # what the provider actually said
    prompt_tokens: int        # ALL input tokens, cached included (normalised)
    cached_tokens: int        # cache reads
    output_tokens: int        # includes reasoning/thinking
    reasoning_tokens: int
    ttft_s: float | None
    latency_s: float
    response_id: str


class Provider(Protocol):
    name: str

    def chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        """messages: [{"role": "user" | "assistant", "content": str}, ...]"""
        ...


class ClaudeProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"

    def chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        start, ttft = time.perf_counter(), None
        with self.client.messages.stream(model=self.model, max_tokens=max_tokens,
                                         system=system, messages=messages) as stream:
            for event in stream:
                if (ttft is None and event.type == "content_block_delta"
                        and event.delta.type == "text_delta"):
                    ttft = time.perf_counter() - start
            final = stream.get_final_message()
        u = final.usage
        cache_read = u.cache_read_input_tokens or 0
        cache_write = u.cache_creation_input_tokens or 0
        return Reply(
            provider=self.name, model=final.model,
            text="".join(b.text for b in final.content if b.type == "text"),
            stop=STOP_MAP.get(final.stop_reason, final.stop_reason or "unknown"),
            raw_stop=final.stop_reason,
            prompt_tokens=u.input_tokens + cache_read + cache_write,  # normalise UP
            cached_tokens=cache_read,
            output_tokens=u.output_tokens,
            reasoning_tokens=getattr(u.output_tokens_details, "thinking_tokens", 0) or 0,
            ttft_s=ttft, latency_s=time.perf_counter() - start, response_id=final.id,
        )


class FoundryProvider:
    """Foundry's OpenAI-compatible endpoint with Entra ID auth (needs `az login`)."""
    name = "foundry"

    def __init__(self):
        from azure.identity import AzureCliCredential, get_bearer_token_provider
        from openai import OpenAI
        token_provider = get_bearer_token_provider(
            AzureCliCredential(), "https://cognitiveservices.azure.com/.default")
        self.client = OpenAI(base_url=os.environ["FOUNDRY_OPENAI_ENDPOINT"],
                             api_key=token_provider)
        self.model = os.environ["FOUNDRY_DEPLOYMENT"]  # a deployment name, not a model name

    def chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        start, ttft = time.perf_counter(), None
        text, finish, model, rid, usage = [], None, self.model, "", None
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            max_completion_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},  # usage arrives in a final chunk
        )
        for chunk in stream:
            rid, model = chunk.id or rid, chunk.model or model
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:  # the usage chunk has no choices
                if choice.delta and choice.delta.content:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    text.append(choice.delta.content)
                if choice.finish_reason:
                    finish = choice.finish_reason
        pd = getattr(usage, "prompt_tokens_details", None)
        cd = getattr(usage, "completion_tokens_details", None)
        return Reply(
            provider=self.name, model=model, text="".join(text),
            stop=STOP_MAP.get(finish, finish or "unknown"), raw_stop=finish,
            prompt_tokens=usage.prompt_tokens if usage else 0,       # already includes cached
            cached_tokens=(getattr(pd, "cached_tokens", 0) or 0) if pd else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=(getattr(cd, "reasoning_tokens", 0) or 0) if cd else 0,
            ttft_s=ttft, latency_s=time.perf_counter() - start, response_id=rid,
        )


def available_providers() -> list[Provider]:
    """Claude always; Foundry only when its settings are present (after Dec 6)."""
    providers: list[Provider] = [ClaudeProvider()]
    if os.environ.get("FOUNDRY_OPENAI_ENDPOINT") and os.environ.get("FOUNDRY_DEPLOYMENT"):
        providers.append(FoundryProvider())
    else:
        print("(Foundry skipped: FOUNDRY_OPENAI_ENDPOINT / FOUNDRY_DEPLOYMENT not set)")
    return providers
