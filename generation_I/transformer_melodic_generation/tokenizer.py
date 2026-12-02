"""
A tokenizer for melodies, based on the Structured MIDI encoding of Hadjeres and
Crestel, without MIDI velocity.

Each note is written as three tokens, always in the same order:

    TimeShift  ->  Pitch  ->  Duration

where the time shift is the time since the onset of the previous note (zero for
simultaneous notes). In the paper, the time shift is the last token of each note
(the time until the next onset), so apart from velocity both sequences only
differ at the two ends of a melody.

Reference
---------
G. Hadjeres and L. Crestel, "The Piano Inpainting Application",
arXiv:2107.05944, 2021 (Section 2.2).
"""

from typing import Dict, Sequence, Tuple

import numpy as np

# the three token types, in the order in which they describe a note
TOKEN_TYPES = ("TimeShift", "Pitch", "Duration")


def make_time_values(beat_res: Dict[Tuple[int, int], int]) -> np.ndarray:
    """
    The time values (in quarter notes) of a grid. In `beat_res`,
    {(0, 1): 24, (1, 4): 4} means 24 steps per quarter note up to 1 quarter
    note, and then 4 steps per quarter note up to 4 quarter notes.
    """
    values = []
    for (start, end), resolution in sorted(beat_res.items()):
        steps = np.arange(1, (end - start) * resolution + 1)
        values.append(start + steps / resolution)
    return np.concatenate(values)


class StructuredTokenizer(object):
    """
    Structured tokenization of melodies (without velocity).

    Besides tokens, a melody can be written as an array of *classes* of shape
    (notes, 3): the index of the pitch, of the duration and of the time shift of
    each note (the same format as in the notebook on RNNs).

    Parameters
    ----------
    pitch_range : tuple
        Lowest and highest MIDI pitch (included). The default is the range of
        the piano.
    beat_res : dict
        The grid of the time values, see `make_time_values`. The default has 24
        steps per quarter note for short values (which can represent both
        straight notes and triplets), and fewer steps for longer ones. Longer
        values than the largest one are shortened to it.
    seconds_per_quarter : float
        Duration of a quarter note. The folk songs have no tempo in their MIDI
        files, so they are played with the default of MIDI (120 bpm).
    """

    def __init__(
        self,
        pitch_range=(21, 108),
        beat_res={(0, 1): 24, (1, 4): 4, (4, 8): 2},
        seconds_per_quarter=0.5,
    ):
        self.pitch_range = tuple(pitch_range)
        self.beat_res = dict(beat_res)
        self.seconds_per_quarter = seconds_per_quarter

        # the values of each type (times in quarter notes)
        self.pitches = np.arange(pitch_range[0], pitch_range[1] + 1)
        self.durations = make_time_values(beat_res)
        self.time_shifts = np.r_[0.0, self.durations]

        # special tokens: padding, and the beginning of a melody
        self.vocabulary = ["PAD", "BOS"]
        self.pad_id, self.bos_id = 0, 1

        # the ids of the tokens of each type are consecutive
        self.ids = {}
        for token_type, values in zip(
            TOKEN_TYPES, (self.time_shifts, self.pitches, self.durations)
        ):
            first = len(self.vocabulary)
            self.vocabulary += [f"{token_type}_{round(float(v), 4):g}" for v in values]
            self.ids[token_type] = np.arange(first, len(self.vocabulary))
        self.token_to_id = {token: i for i, token in enumerate(self.vocabulary)}
        assert len(self.token_to_id) == len(self.vocabulary)

    def __len__(self):
        return len(self.vocabulary)

    @property
    def classes(self):
        """
        The pitches, durations and time shifts (in quarter notes), in the order
        of the columns of an array of classes.
        """
        return self.pitches, self.durations, self.time_shifts

    # ---------------------------------------------------------- notes -> tokens
    def notes_to_classes(self, note_array: np.ndarray) -> np.ndarray:
        """
        Quantize a note array (with the fields pitch, onset_sec and
        duration_sec) to the grid. Returns an array of shape (notes, 3).
        """
        notes = note_array[note_array["onset_sec"].argsort(kind="stable")]
        pitches = notes["pitch"].astype(int)
        low, high = self.pitch_range
        if np.any((pitches < low) | (pitches > high)):
            raise ValueError(f"Pitches have to be between {low} and {high}")

        onsets = notes["onset_sec"].astype(float) / self.seconds_per_quarter
        durations = notes["duration_sec"].astype(float) / self.seconds_per_quarter
        # we remove the silence before the first note: its time shift is zero
        time_shifts = np.diff(onsets, prepend=onsets[:1])

        def nearest(values, grid):
            return np.abs(values[:, None] - grid[None]).argmin(1)

        return np.column_stack(
            [
                pitches - low,
                nearest(durations, self.durations),
                nearest(time_shifts, self.time_shifts),
            ]
        )

    def classes_to_tokens(self, melody: np.ndarray, bos: bool = True) -> np.ndarray:
        """
        The token ids of a melody: (BOS,) TimeShift, Pitch, Duration,
        TimeShift, Pitch, Duration, ...
        """
        melody = np.asarray(melody, dtype=int).reshape(-1, 3)
        tokens = np.column_stack(
            [
                self.ids["TimeShift"][melody[:, 2]],
                self.ids["Pitch"][melody[:, 0]],
                self.ids["Duration"][melody[:, 1]],
            ]
        ).ravel()
        if bos:
            tokens = np.r_[self.bos_id, tokens]
        return tokens.astype(np.int64)

    def encode(self, note_array: np.ndarray, bos: bool = True) -> np.ndarray:
        """From a note array to token ids"""
        return self.classes_to_tokens(self.notes_to_classes(note_array), bos=bos)

    # ---------------------------------------------------------- tokens -> notes
    def tokens_to_classes(self, tokens: Sequence[int]) -> np.ndarray:
        """From token ids to classes. The tokens have to follow the structure."""
        tokens = np.asarray(tokens, dtype=int)
        tokens = tokens[(tokens != self.pad_id) & (tokens != self.bos_id)]
        if len(tokens) % 3 != 0:
            raise ValueError("Each note has to have exactly three tokens")
        columns = []
        # the order of the columns is pitch, duration, time shift
        for position, token_type in ((1, "Pitch"), (2, "Duration"), (0, "TimeShift")):
            indices = tokens[position::3] - self.ids[token_type][0]
            if np.any((indices < 0) | (indices >= len(self.ids[token_type]))):
                raise ValueError(f"A token is not a {token_type} where it has to be")
            columns.append(indices)
        return np.column_stack(columns)

    def classes_to_notes(self, melody: np.ndarray) -> np.ndarray:
        """From classes to a note array (with a constant velocity of 64)"""
        melody = np.asarray(melody, dtype=int).reshape(-1, 3)
        note_array = np.zeros(
            len(melody),
            dtype=[
                ("pitch", int),
                ("onset_sec", float),
                ("duration_sec", float),
                ("velocity", int),
            ],
        )
        note_array["pitch"] = self.pitches[melody[:, 0]]
        note_array["duration_sec"] = (
            self.durations[melody[:, 1]] * self.seconds_per_quarter
        )
        onsets = np.cumsum(self.time_shifts[melody[:, 2]]) * self.seconds_per_quarter
        # the first note starts at time zero
        note_array["onset_sec"] = onsets - onsets[:1]
        note_array["velocity"] = 64
        return note_array

    def decode(self, tokens: Sequence[int]) -> np.ndarray:
        """From token ids to a note array"""
        return self.classes_to_notes(self.tokens_to_classes(tokens))

    def to_strings(self, tokens: Sequence[int]) -> list:
        """The names of the tokens"""
        return [self.vocabulary[int(t)] for t in tokens]
