"""Step 1b (after Azure resets on Dec 6): the same first call against a Foundry model, printing everything that comes back.

Run:  python -m uv run python steps/01b_first_call_foundry.py
"""

import os
import time

from azure.identity import AzureCliCredential, get_bearer_token_provider
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Foundry exposes an OpenAI-compatible endpoint, so the plain OpenAI SDK works.
# Instead of an API key we pass a function that returns a fresh Entra ID token
# for whoever is signed in to `az login`. The SDK calls it before each request.
token_provider = get_bearer_token_provider(
    AzureCliCredential(), "https://cognitiveservices.azure.com/.default"
)
client = OpenAI(
    base_url=os.environ["FOUNDRY_OPENAI_ENDPOINT"],
    api_key=token_provider,
)
DEPLOYMENT = os.environ["FOUNDRY_DEPLOYMENT"]

# A conversation is just a list of messages. The API keeps no state between
# calls: this list is the model's entire world for this request.
messages = [
    {"role": "system", "content": "You are a concise assistant for on-call engineers."},
    {"role": "user", "content": "In two sentences, what is a good incident handoff?"},
]


def call(max_completion_tokens: int) -> None:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=DEPLOYMENT,  # on Foundry this is the deployment name
        messages=messages,
        max_completion_tokens=max_completion_tokens,
    )
    elapsed = time.perf_counter() - start

    print(f"\n===== max_completion_tokens={max_completion_tokens} =====")
    # The full raw response: read every field once.
    print(response.model_dump_json(indent=2, exclude_none=True))

    choice = response.choices[0]
    usage = response.usage
    details = usage.completion_tokens_details
    print("\n--- what to look at ---")
    print(f"answer        : {choice.message.content!r}")
    print(f"finish_reason : {choice.finish_reason}  ('stop' = done, 'length' = cut off)")
    print(f"input tokens  : {usage.prompt_tokens}")
    print(f"output tokens : {usage.completion_tokens}"
          f"  (of which reasoning: {details.reasoning_tokens if details else 'n/a'})")
    print(f"latency       : {elapsed:.2f}s")


# 1) A normal call with plenty of room to answer.
call(max_completion_tokens=2000)

# 2) The same call with a tiny budget, to see truncation happen.
call(max_completion_tokens=50)
