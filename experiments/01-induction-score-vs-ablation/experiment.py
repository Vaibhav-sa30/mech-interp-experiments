"""Helpers for the GPT-2 Small induction-score / head-ablation experiment.

The notebook is the primary entry point; this module holds reusable functions.
"""
from __future__ import annotations

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_repeated_token_batch(
    vocab_size: int,
    n_sequences: int = 32,
    block_length: int = 8,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Create [A...][A...] sequences from ordinary token IDs.

    GPT-2's end-of-text token (the final vocabulary ID) is excluded by sampling from [100, vocab_size - 1). This is
    synthetic diagnostic data, not natural-language evaluation data.
    """
    if block_length < 2:
        raise ValueError("block_length must be at least 2")
    if vocab_size <= 101:
        raise ValueError("vocab_size must exceed 100")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    first = torch.randint(
        low=100,
        high=vocab_size - 1,
        size=(n_sequences, block_length),
        generator=generator,
    )
    repeated = torch.cat([first, first], dim=1)
    return repeated.to(device)
