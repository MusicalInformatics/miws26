"""
Joint probabilities of melodies, and the results that the notebooks save so that
we can compare the Markov models, the RNN and the Transformer.
"""

import json
import os

import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# written by the notebook on Markov models
MARKOV_RESULTS = os.path.join(RESULTS_DIR, "markov_expectation.json")
# written by the notebook on RNNs
RNN_RESULTS = os.path.join(RESULTS_DIR, "rnn_expectation.json")


def format_probability(log2_probability: float) -> str:
    """
    A probability given by its base 2 logarithm, in scientific notation. This
    also works for probabilities that are too small to be a float (for which
    2 ** log2_probability would be 0).
    """
    log10 = float(log2_probability) * np.log10(2)
    exponent = int(np.floor(log10))
    mantissa = 10 ** (log10 - exponent)
    if round(mantissa, 2) >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"{mantissa:.2f}e{exponent:+03d}"


def save_results(results: dict, filename: str = MARKOV_RESULTS) -> str:
    """Save a dictionary (which may contain numpy arrays and numbers) as JSON"""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=lambda x: x.tolist())
        f.write("\n")
    return filename


def load_results(filename: str = MARKOV_RESULTS) -> dict:
    """Load the results that were saved with `save_results`"""
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"{os.path.abspath(filename)} does not exist. Run the notebook that "
            "writes it first (the one on Markov models or on RNNs)."
        )
    with open(filename, encoding="utf-8") as f:
        return json.load(f)
