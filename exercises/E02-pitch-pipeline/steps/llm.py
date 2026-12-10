"""One structured call: grammar on the server, validation in our code, and one
retry with the validation error fed back.

This is what `client.messages.parse()` does, written out so each part is visible
(step 0b showed the pieces), plus the retry, which parse() does not do.
"""

import os

from anthropic import Anthropic, transform_schema
from pydantic import BaseModel, ValidationError

from call_log import streamed_call
from data_io import load_dotenv  # noqa: F401  (data_io already loaded .env)

client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
CACHE = {"type": "ephemeral"}


class StructuredError(RuntimeError):
    """The model gave no usable output: cut off, refused, or invalid after retries."""


def structured(label: str, model_cls: type[BaseModel], *, system, user: str,
               model: str = MODEL, max_tokens: int = 8000, retries: int = 1):
    """Return (parsed object, list of call records). Raises StructuredError."""
    fmt = {"format": {"type": "json_schema", "schema": transform_schema(model_cls)}}
    messages = [{"role": "user", "content": user}]
    records = []
    for attempt in range(retries + 1):
        final, rec = streamed_call(client, f"{label}#{attempt}", model=model,
                                   max_tokens=max_tokens, system=system,
                                   messages=messages, output_config=fmt)
        records.append(rec)
        # The grammar's guarantee does not hold for these two (step 0b docs).
        if final.stop_reason in ("max_tokens", "refusal"):
            raise StructuredError(f"{label}: stop_reason={final.stop_reason}")
        raw = next((b.text for b in final.content if b.type == "text"), "")
        try:
            return model_cls.model_validate_json(raw), records
        except ValidationError as e:  # schema-valid, but breaks a hinted constraint
            rec["validation_error"] = e.errors()[0]["msg"]
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That JSON failed validation:\n{e}\n"
                                            "Return the corrected JSON."},
            ]
    raise StructuredError(f"{label}: still invalid after {retries} retries")
