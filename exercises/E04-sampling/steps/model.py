"""Shared: load the small local model once, and get next-token scores (logits)."""

import sys
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
warnings.filterwarnings("ignore")           # symlink warning on Windows: harmless
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()


def logits_for(text: str) -> tuple[list[int], torch.Tensor]:
    """Raw text in (no chat template), all positions' logits out: shape (n_tokens, vocab)."""
    ids = tok(text).input_ids
    with torch.no_grad():
        out = model(torch.tensor([ids]))
    return ids, out.logits[0]


def show(token_id: int) -> str:
    return repr(tok.decode([token_id]))
