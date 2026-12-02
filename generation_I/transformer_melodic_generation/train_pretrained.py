"""
Train the Transformer that the notebook loads (`pretrained_model_transformer.pth`).

    python train_pretrained.py

It uses the same split of the folk songs as the notebook (and as the notebook on
RNNs), without data augmentation. The model is chosen on the validation melodies;
the test melodies are never used.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from transformer import (
    MelodyTransformer,
    TokenDataset,
    TokenCrossEntropyLoss,
    TokenTrainer,
    default_device,
    save_model,
)
from tokenizer import StructuredTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from melody_data import load_melodies, FOLKSONGS_DIR  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "checkpoints"))
    parser.add_argument(
        "--output", default=os.path.join(HERE, "pretrained_model_transformer.pth")
    )
    args = parser.parse_args()

    # the same split as in the notebooks
    rng = np.random.RandomState(42)
    sequences = load_melodies(FOLKSONGS_DIR, 50)
    indices = np.arange(len(sequences))
    trainvalid_idx, test_idx = train_test_split(indices, test_size=0.33, random_state=rng)
    train_idx, valid_idx = train_test_split(
        trainvalid_idx, test_size=int(np.round(len(indices) * 0.2)), random_state=rng
    )

    torch.manual_seed(args.seed)
    tokenizer = StructuredTokenizer()
    tokens = [tokenizer.encode(seq) for seq in sequences]
    model = MelodyTransformer(len(tokenizer))
    device = default_device()
    print(f"Using device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    train_loader = DataLoader(
        TokenDataset([tokens[i] for i in train_idx], model.context_length, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
    )
    valid_loader = DataLoader(
        TokenDataset(
            [tokens[i] for i in valid_idx], model.context_length, random_offset=False
        ),
        batch_size=args.batch_size,
    )
    print(f"Batches per epoch: {len(train_loader)}")

    trainer = TokenTrainer(
        model=model,
        train_loss=TokenCrossEntropyLoss(name="Train"),
        valid_loss=TokenCrossEntropyLoss(name="Validation"),
        optimizer=torch.optim.AdamW(model.parameters(), lr=args.learning_rate),
        train_dataloader=train_loader,
        valid_dataloader=valid_loader,
        epochs=args.epochs,
        save_freq=1,
        early_stopping=10,
        out_dir=args.out_dir,
        device=device,
    )
    start = time.time()
    trainer.train()
    # the trainer has loaded the best model (on the validation set)
    best = torch.load(
        os.path.join(args.out_dir, "best_model.pth"), map_location="cpu", weights_only=False
    )
    save_model(
        trainer.model,
        args.output,
        epoch=best["epoch"] + 1,
        valid_loss=float(best["best_loss"]),
        epochs_run=args.epochs,
        seed=args.seed,
        train_idx=train_idx,
        valid_idx=valid_idx,
    )
    print(
        f"Best epoch {best['epoch'] + 1}, validation loss {best['best_loss']:.4f}, "
        f"{(time.time() - start) / 60:.1f} minutes. Saved {args.output}"
    )
