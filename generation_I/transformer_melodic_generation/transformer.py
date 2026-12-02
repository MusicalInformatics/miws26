"""
A small Transformer that predicts the next token of a melody, with helpers to
train it and to get its probabilities. It uses the trainer and the device
selection of the notebook on RNNs (`rnn.py`).
"""

import os
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rnn_melodic_generation")
)
from rnn import SupervisedTrainer, default_device  # noqa: E402,F401

from tokenizer import StructuredTokenizer, TOKEN_TYPES  # noqa: E402


class MelodyTransformer(nn.Module):
    """
    A Transformer language model: each token can only attend to itself and to
    the tokens before it (causal self-attention).

    Parameters
    ----------
    vocab_size : int
        Number of tokens.
    d_model : int
        Size of the vector of each token.
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of Transformer blocks.
    d_ff : int
        Size of the hidden layer of the feed forward part of each block.
    context_length : int
        Largest number of tokens that the model can see at once.
    dropout : float
    """

    def __init__(
        self,
        vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=512,
        context_length=384,
        dropout=0.1,
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            context_length=context_length,
            dropout=dropout,
        )
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # the position of each token in the window
        self.position_embedding = nn.Embedding(context_length, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, tokens):
        """
        tokens : (batch, length) token ids. Returns the logits of the next
        token at each position, (batch, length, vocabulary size).
        """
        length = tokens.shape[1]
        if length > self.context_length:
            raise ValueError(
                f"{length} tokens do not fit in a context of {self.context_length}"
            )
        positions = torch.arange(length, device=tokens.device)
        x = self.dropout(
            self.token_embedding(tokens) + self.position_embedding(positions)
        )
        # True: this position must not be seen (all the future ones)
        mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device), 1
        )
        for block in self.blocks:
            x = block(x, src_mask=mask)
        return self.output(self.norm(x))


class TokenDataset(Dataset):
    """
    Windows of tokens for training: the input is x[s : s + L] and the target is
    x[s + 1 : s + L + 1] (the next tokens). Shorter windows are padded.

    Each melody is cut into windows of about `context_length` tokens. With
    `random_offset`, each window is moved by a random number of notes every time,
    but it always starts at the first token of a note (or at BOS).
    """

    def __init__(self, melodies, context_length, pad_id=0, random_offset=True, seed=0):
        self.melodies = melodies
        self.context_length = context_length
        self.pad_id = pad_id
        self.random_offset = random_offset
        self.rng = np.random.RandomState(seed)
        self.windows = [
            (i, start)
            for i, tokens in enumerate(melodies)
            for start in range(0, len(tokens) - 1, context_length)
        ]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        i, start = self.windows[index]
        tokens = self.melodies[i]
        if self.random_offset:
            half = self.context_length // 2
            start += self.rng.randint(-half, half + 1)
        # a window should not be mostly empty if the melody is long enough
        start = int(np.clip(start, 0, max(0, len(tokens) - 1 - self.context_length)))
        # note n has the tokens 1 + 3n, 2 + 3n and 3 + 3n
        if start > 0:
            start = 1 + 3 * ((start - 1) // 3)
        window = tokens[start : start + self.context_length + 1]
        padded = np.full(self.context_length + 1, self.pad_id, dtype=np.int64)
        padded[: len(window)] = window
        return padded[:-1], padded[1:]


class TokenCrossEntropyLoss(nn.Module):
    """Cross entropy of the next token (ignoring the padding)"""

    def __init__(self, pad_id=0, name="CrossEntropy"):
        super().__init__()
        self.name = name
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, logits, targets):
        return self.ce(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


class TokenTrainer(SupervisedTrainer):
    """The trainer of the RNN notebook, for integer inputs (token ids)"""

    def prepare_device(self):
        # CUDA, then MPS, then CPU
        device, _ = super().prepare_device()
        return device, torch.long


def window_start(length, context_length):
    """
    The first token of the window for a sequence of `length` tokens: the first
    note boundary such that the window reaches the end of the sequence.
    """
    if length <= context_length:
        return 0
    # note boundaries are at the tokens 1, 4, 7, ...
    return 1 + 3 * int(np.ceil((length - context_length - 1) / 3))


def predict_logits(model, tokens) -> np.ndarray:
    """
    The logits of the model for a whole sequence of token ids, however long:
    row t is the prediction for token t + 1. Sequences that are longer than the
    context of the model are read in overlapping windows, so that each token is
    predicted with at least half a context of previous tokens (if there are).
    """
    model.eval()
    tokens = torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=model.device)
    length, context = len(tokens), model.context_length
    logits = np.zeros((length, model.config["vocab_size"]), dtype=np.float32)
    done, start = 0, 0
    with torch.no_grad():
        while done < length:
            end = min(start + context, length)
            output = model(tokens[None, start:end])[0].cpu().numpy()
            logits[done:end] = output[done - start :]
            done = end
            # move on by about half a window, to a note boundary
            start = 1 + 3 * ((start + context // 2 - 1) // 3)
    return logits


def load_model(filename, device=None):
    """Load a model that was saved with `save_model` (or by the trainer)"""
    device = default_device() if device is None else device
    checkpoint = torch.load(filename, map_location=device, weights_only=False)
    model = MelodyTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def save_model(model, filename, **information):
    """Save the weights and the configuration of a model"""
    state_dict = {name: value.cpu() for name, value in model.state_dict().items()}
    torch.save(dict(config=model.config, state_dict=state_dict, **information), filename)
