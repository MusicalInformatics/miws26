"""
Loading and augmenting the melody datasets, shared by the notebooks on Markov
models and on recurrent neural networks.
"""

import glob
import os
from typing import Iterable, List

import numpy as np
from numpy.lib.recfunctions import repack_fields
import partitura as pt

# all datasets are in the folder `data`, next to this file
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FOLKSONGS_DIR = os.path.join(DATA_DIR, "folksongs")
# the voices of the fugues of Bach's Well-Tempered Clavier
EXPECTATION_MELODIES_DIR = os.path.join(DATA_DIR, "expectation_melodies")

# the fields of the note arrays that we keep. (The text field "id" of a partitura
# note array takes about 1 kB per note, much more than all other fields.)
NOTE_FIELDS = ["onset_sec", "duration_sec", "pitch", "velocity"]


def load_melodies(directory: str, min_seq_length: int = 10, return_names: bool = False):
    """
    Load the melodies in a directory of MIDI files.

    Parameters
    ----------
    directory : str
        Directory with the MIDI files.
    min_seq_length : int
        Melodies with this number of notes or fewer are ignored.
    return_names : bool
        Also return the name of the file (without extension) of each melody.

    Returns
    -------
    sequences : List[np.ndarray]
        A note array for each melody, with the fields in `NOTE_FIELDS`.
    names : List[str]
        The name of each melody (only if `return_names` is True).
    """
    files = sorted(glob.glob(os.path.join(directory, "*.mid")))
    if not files:
        raise FileNotFoundError(f"No MIDI files in {os.path.abspath(directory)}")

    sequences, names = [], []
    for fn in files:
        performed_part = pt.load_performance_midi(fn)[0]
        if len(performed_part.notes) > min_seq_length:
            note_array = performed_part.note_array()
            # repack_fields frees the memory of the fields that we drop
            sequences.append(repack_fields(note_array[NOTE_FIELDS]))
            names.append(os.path.splitext(os.path.basename(fn))[0])
    if return_names:
        return sequences, names
    return sequences


def transpose_sequences(
    sequences: List[np.ndarray],
    transpositions: Iterable[int] = range(-6, 7),
) -> List[np.ndarray]:
    """
    Data augmentation: transpose every melody by each of the given intervals.

    Split your data into training and test sets *before* using this function.
    Otherwise, transposed copies of the test melodies end up in the training set.

    Parameters
    ----------
    sequences : List[np.ndarray]
        A note array for each melody. They are not modified.
    transpositions : Iterable[int]
        Intervals in semitones. Include 0 to keep the original melody. The
        default is every interval from -6 to +6.

    Returns
    -------
    transposed : List[np.ndarray]
        len(sequences) * len(transpositions) note arrays: all transpositions of
        the first melody (in the given order), then all of the second one, etc.
    """
    shifts = np.asarray(list(transpositions), dtype=int)

    transposed = []
    for note_array in sequences:
        # one array of shape (transpositions, notes) for each melody, so that
        # all copies are made and transposed in a single operation
        copies = np.tile(note_array, (len(shifts), 1))
        copies["pitch"] += shifts[:, np.newaxis]

        pitches = copies["pitch"]
        if pitches.size and (pitches.min() < 0 or pitches.max() > 127):
            raise ValueError("A transposed pitch is outside of the MIDI range")

        transposed.extend(copies)
    return transposed
