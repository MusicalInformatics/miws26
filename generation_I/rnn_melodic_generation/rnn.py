"""
Helpers for the notebook on melodic expectation and generation with RNNs:
training a model and sampling from its output.
"""

from abc import ABC, abstractmethod
import logging
import os

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

LOGGER = logging.getLogger(__name__)


def default_device() -> torch.device:
    """CUDA if available, then MPS (Apple silicon), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NNTrainer(ABC):
    """
    Class for training neural networks
    """

    def __init__(
        self,
        model: nn.Module,
        train_loss: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        valid_loss: Optional[nn.Module] = None,
        valid_dataloader: Optional[DataLoader] = None,
        best_comparison: str = "smaller",
        n_gpu: int = 1,
        epochs: int = 100,
        save_freq: int = 10,
        early_stopping: int = 100,
        out_dir: str = ".",
        resume_from_saved_model: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> None:

        self.n_gpu = n_gpu
        self.device, self.dtype = self.prepare_device()
        if device is not None:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        self.out_dir = out_dir

        self.train_loss = train_loss
        self.valid_loss = valid_loss
        self.optimizer = optimizer

        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader

        self.start_epoch = 0
        self.epochs = epochs
        self.save_freq = save_freq
        self.early_stopping = early_stopping
        self.best_loss = np.inf
        self.best_comparison = best_comparison

        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)

        self.loss_progress = {"train_loss": [], "val_loss": []}

        if resume_from_saved_model is not None:
            self.resume_checkpoint(resume_from_saved_model)

        self.batch_first = True

        if hasattr(self.model, "batch_first"):
            self.batch_first = self.model.batch_first

    @abstractmethod
    def train_step(self, *args, **kwargs) -> float:
        pass

    @abstractmethod
    def valid_step(self, *args, **kwargs) -> float:
        pass

    def train(self) -> None:
        """Main method to train the network"""
        train_loss_name = getattr(self.train_loss, "name", "Train Loss")
        train_fn = os.path.join(self.out_dir, "train_loss.txt")
        # Initialize TrainProgressMonitors
        train_losses = TrainProgressMonitor(train_loss_name, fn=train_fn)
        valid_loss_name = None
        valid_losses = None
        if self.valid_dataloader is not None:
            valid_fn = os.path.join(self.out_dir, "valid_loss.txt")
            if isinstance(self.valid_loss, (list, tuple)):
                valid_loss_name = [
                    getattr(crit, "name", "Valid Loss {0}".format(i))
                    for i, crit in enumerate(self.valid_loss)
                ]
            else:
                valid_loss_name = [
                    getattr(
                        self.valid_loss,
                        "name",
                        "Valid Loss",
                    )
                ]
            valid_losses = TrainProgressMonitor(
                valid_loss_name,
                fn=valid_fn,
                show_epoch=False,
            )

        validations_wo_improvement = 0

        # save before training
        self.save_checkpoint(-1, False, True)
        try:
            for epoch in range(self.start_epoch, self.epochs):
                tl = self.train_step(epoch)

                train_losses.update(epoch, tl)

                do_checkpoint = np.mod(epoch + 1, self.save_freq) == 0

                if do_checkpoint:
                    if self.valid_dataloader is not None:
                        vl = self.valid_step(epoch)
                        valid_losses.update(epoch, vl)
                        LOGGER.info(
                            train_losses.last_loss + "\t" + valid_losses.last_loss
                        )
                    else:
                        vl = [tl]
                        LOGGER.info(train_losses.last_loss)
                    if self.best_comparison == "smaller":
                        is_best = vl[0] < self.best_loss
                        self.best_loss = min(vl[0], self.best_loss)
                    elif self.best_comparison == "larger":
                        is_best = vl[0] > self.best_loss
                        self.best_loss = max(vl[0], self.best_loss)

                    self.save_checkpoint(
                        epoch,
                        validate=do_checkpoint,
                        is_best=is_best,
                    )

                    if is_best:
                        validations_wo_improvement = 0
                    else:
                        validations_wo_improvement += self.save_freq

                    if validations_wo_improvement > self.early_stopping:
                        break
        except KeyboardInterrupt:
            LOGGER.info("Training interrupted")
            pass

        # Load best model
        best_backup = torch.load(
            os.path.join(self.out_dir, "best_model.pth"),
            map_location=self.device,
            weights_only=False,
        )
        LOGGER.info(
            "Loading best model (epoch {0}: {1:.4f})".format(
                best_backup["epoch"], best_backup["best_loss"]
            )
        )
        self.model.load_state_dict(best_backup["state_dict"])

    def save_checkpoint(
        self,
        epoch: int,
        validate: bool,
        is_best: bool,
    ) -> None:
        arch = type(self.model).__name__
        state = {
            "arch": arch,
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_loss": self.best_loss,
        }
        if validate:
            filename = os.path.join(
                self.out_dir, "checkpoint-epoch-{}.pth".format(epoch)
            )
            torch.save(state, filename)
            LOGGER.info("Saving checkpoint: {0} ...".format(filename))
        if is_best:
            filename = os.path.join(self.out_dir, "best_model.pth")
            torch.save(state, filename)
            LOGGER.info("Saving current best: {0} ...".format(filename))

    def prepare_device(self) -> Tuple[torch.device, torch.dtype]:
        """
        Choose the device (CUDA, then MPS, then CPU) and the float dtype.
        """
        device = default_device()
        self.n_gpu = 1 if device.type == "cuda" else 0
        return device, torch.float32

    def resume_checkpoint(self, checkpoint_fn: str) -> None:
        LOGGER.info("Loading checkpoint: {0} ...".format(checkpoint_fn))
        checkpoint = torch.load(
            checkpoint_fn, map_location=self.device, weights_only=False
        )
        self.start_epoch = checkpoint["epoch"]
        self.best_loss = checkpoint["best_loss"]
        self.model.load_state_dict(checkpoint["state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

        LOGGER.info(
            "Checkpoint loaded. "
            "Resume training from epoch {0}".format(self.start_epoch)
        )


class TrainProgressMonitor(object):
    """
    Monitor the progress of training a model.
    """

    def __init__(
        self,
        name: str = "",
        fn: str = "train_progres.txt",
        show_fmt: str = "{0} {1:.3f}",
        write_fmt: str = "{0:.8f}",
        show_epoch: bool = True,
    ):
        self.name = name
        self.losses = []
        self.epochs = []
        self.fn = fn
        self.show_fmt = show_fmt
        self.write_fmt = write_fmt
        self.show_epoch = show_epoch

        try:
            os.unlink(self.fn)
        except OSError:
            pass

        with open(self.fn, "w") as f:
            if isinstance(self.name, (list, tuple)):
                header = "# Epoch" + "\t" + "\t".join(self.name) + "\n"
            else:
                header = "# Epoch" + "\t" + self.name + "\n"

            f.write(header)

    def update(self, epoch: int, loss: float) -> None:
        """
        Append new loss(es) and update the log file
        """
        self.losses.append(loss)

        self.epochs.append(epoch)

        self.update_log()

    @property
    def last_loss(self) -> str:

        fmt = self.show_fmt

        if isinstance(self.losses[-1], (list, tuple, np.ndarray)):
            out_str = [fmt.format(n, l) for n, l in zip(self.name, self.losses[-1])]
        else:
            out_str = [fmt.format(self.name, self.losses[-1])]

        if self.show_epoch:
            return "Epoch:{0}\t{1}".format(self.epochs[-1], "\t".join(out_str))
        else:
            return "\t".join(out_str)

    def update_log(self) -> None:

        if isinstance(self.losses[-1], (list, tuple, np.ndarray)):
            out_str = "\t".join([self.write_fmt.format(l) for l in self.losses[-1]])
        else:
            out_str = self.write_fmt.format(float(self.losses[-1]))

        with open(self.fn, "a") as f:
            f.write("{0}\t{1}\n".format(self.epochs[-1], out_str))


class SupervisedTrainer(NNTrainer):
    def __init__(
        self,
        model: nn.Module,
        train_loss: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        valid_loss: Optional[nn.Module] = None,
        valid_dataloader: Optional[DataLoader] = None,
        best_comparison: str = "smaller",
        lr_scheduler: Optional[torch.optim.lr_scheduler.ExponentialLR] = None,
        n_gpu: int = 1,
        epochs: int = 10,
        save_freq: int = 10,
        early_stopping: int = 100,
        out_dir: str = ".",
        resume_from_saved_model: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(
            model=model,
            train_loss=train_loss,
            optimizer=optimizer,
            train_dataloader=train_dataloader,
            valid_loss=valid_loss,
            valid_dataloader=valid_dataloader,
            best_comparison=best_comparison,
            n_gpu=n_gpu,
            epochs=epochs,
            save_freq=save_freq,
            early_stopping=early_stopping,
            out_dir=out_dir,
            resume_from_saved_model=resume_from_saved_model,
            device=device,
        )
        self.lr_scheduler = lr_scheduler

    def train_step(self, epoch: int, *args, **kwargs) -> float:

        self.model.train()
        losses = []
        bar = tqdm(
            enumerate(self.train_dataloader),
            total=len(self.train_dataloader),
        )
        for b_idx, (input, target) in bar:

            if self.device is not None:
                input = input.to(self.device, dtype=self.dtype)
                target = target.to(self.device, dtype=self.dtype)

            if not self.batch_first:
                input = input.transpose(0, 1)
                target = target.transpose(0, 1)

            output = self.model(input)
            loss = self.train_loss(output, target)
            losses.append(loss.item())
            bar.set_description(
                "epoch: {}/{} loss: {:.2f}".format(
                    epoch + 1,
                    self.epochs,
                    losses[-1],
                )
            )

            if np.isnan(losses[-1]):
                raise RuntimeError("The training loss is NaN")

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return np.mean(losses)

    def valid_step(self, *args, **kwargs) -> Union[float, np.ndarray]:

        self.model.eval()
        losses = []
        with torch.no_grad():
            for input, target in self.valid_dataloader:

                if self.device is not None:
                    target = target.to(self.device, dtype=self.dtype)
                    input = input.to(self.device, dtype=self.dtype)

                if not self.batch_first:
                    input = input.transpose(0, 1)
                    target = target.transpose(0, 1)

                output = self.model(input)

                if isinstance(self.valid_loss, (list, tuple)):
                    loss = [c(output, target) for c in self.valid_loss]
                else:
                    loss = [self.valid_loss(output, target)]
                losses.append([l.item() for l in loss])

            if self.lr_scheduler is not None:
                self.lr_scheduler.step(np.mean(losses))

        return np.mean(losses, axis=0)


def softmax_with_temperature(
    logits: Union[np.ndarray, list],
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Softmax (along the last axis) of the logits divided by a temperature.

    A temperature larger than 1 makes the distribution more uniform, a
    temperature smaller than 1 makes it sharper.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0.")
    scaled = np.asarray(logits, dtype=float) / temperature
    # subtracting the maximum does not change the result, but avoids overflows
    exp = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def sample_from_logits(
    logits: Union[np.ndarray, list],
    temperature: float = 1.0,
    rng: Optional[np.random.RandomState] = None,
) -> int:
    """
    Sample an index from the distribution given by the softmax of the logits.
    """
    probabilities = softmax_with_temperature(logits, temperature)
    choice = np.random.choice if rng is None else rng.choice
    return int(choice(len(probabilities), p=probabilities))
