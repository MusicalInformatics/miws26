"""
A drum machine view of generated beats, and an interactive widget to watch and
compare the decoding strategies.

A beat is an array of tokens of shape (notes, 11): seven fields for the time in
the bar, then the instrument, velocity, tempo and beat type. The last note may be
the END token (instrument 7).
"""

import io

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, Rectangle

from generation_helpers import time_DEcoder, tempo_of_tokens

# the rows of the drum machine from top to bottom: (instrument class, name, color)
TRACKS = [
    (4, "Crash", "#d55181"),
    (5, "Ride", "#9085e9"),
    (3, "Hi-hat", "#c98500"),
    (2, "Tom", "#199e70"),
    (1, "Snare", "#d95926"),
    (0, "Kick", "#3987e5"),
]
ROW_OF = {cls: len(TRACKS) - 1 - i for i, (cls, _, _) in enumerate(TRACKS)}
NAME_OF = {cls: name for cls, name, _ in TRACKS}
COLOR_OF = {cls: color for cls, _, color in TRACKS}
END = 7  # the instrument class of the END token

# the colors of the (dark) window
BACKGROUND, TRACK_BACKGROUND = "#1a1a19", "#242422"
TEXT, MUTED, GRID = "#f0efec", "#c3c2b7", "#45443f"
SEED_COLOR, HIGHLIGHT = "#8a897f", "#ffffff"

# the names that `decode` knows, and how they are shown
STRATEGY_LABELS = {
    "sampling": "Sampling",
    "greedy": "Greedy search",
    "beam search": "Beam search",
}


# ------------------------------------------------- images and audio for widgets
def _png(figure, dpi=80) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def _image(data: bytes) -> widgets.Image:
    return widgets.Image(value=data, format="png", layout={"max_width": "100%"})


def _wav(signal, sample_rate: int) -> bytes:
    """The signal as a 16 bit WAV file, normalized"""
    import wave

    signal = np.asarray(signal, dtype=float)
    peak = np.abs(signal).max()
    if peak > 0:
        signal = 0.9 * signal / peak
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(int(sample_rate))
        fh.writeframes((signal * 32767).astype(np.int16).tobytes())
    return buffer.getvalue()


# ------------------------------------------------------------------ the icons
def _polygon(points, hole=False):
    """A closed polygon; holes go the other way round"""
    points = np.asarray(points, dtype=float)
    x, y = points[:, 0], points[:, 1]
    counterclockwise = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    if counterclockwise == hole:
        points = points[::-1]
    vertices = np.vstack([points, points[:1]])
    codes = [Path.MOVETO] + [Path.LINETO] * (len(points) - 1) + [Path.CLOSEPOLY]
    return Path(vertices, codes)


def _ellipse(cx, cy, rx, ry, angle=0, hole=False, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = np.deg2rad(angle)
    x, y = rx * np.cos(t), ry * np.sin(t)
    points = np.column_stack(
        [cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a)]
    )
    return _polygon(points, hole)


def _line(x0, y0, x1, y1, width=0.13):
    """A thick line"""
    direction = np.array([x1 - x0, y1 - y0], dtype=float)
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    offset = normal * width / 2
    start, end = np.array([x0, y0]), np.array([x1, y1])
    return _polygon([start + offset, end + offset, end - offset, start - offset])


def _shell(cx, top, half_width, depth, rim=0.2):
    """A drum seen from the side: its skin (an ellipse) above its body"""
    t = np.linspace(np.pi, 2 * np.pi, 24)
    bottom = np.column_stack(
        [cx + half_width * np.cos(t), top - depth + rim * np.sin(t)]
    )
    body = [(cx - half_width, top - rim - 0.1)] + list(bottom)
    body += [(cx + half_width, top - rim - 0.1)]
    return [_ellipse(cx, top, half_width, rim), _polygon(body)]


def _icons():
    """One icon for each instrument class, in the square from -1 to 1"""
    stand = [_line(0, 0, 0, -0.9), _line(0, -0.6, -0.5, -1.0), _line(0, -0.6, 0.5, -1.0)]
    icons = {
        # bass drum, seen from the front, with its two legs
        0: [
            _ellipse(0, 0.1, 0.86, 0.86),
            _ellipse(0, 0.1, 0.62, 0.62, hole=True),
            _ellipse(0, 0.1, 0.26, 0.26),
            _line(-0.55, -0.55, -0.95, -1.0, 0.18),
            _line(0.55, -0.55, 0.95, -1.0, 0.18),
        ],
        # snare: a flat drum with two crossed sticks
        1: _shell(0, -0.15, 0.9, 0.5)
        + [
            _line(-0.95, 0.95, 0.3, 0.12, 0.15),
            _line(0.95, 0.95, -0.3, 0.12, 0.15),
        ],
        # tom: a deep drum
        2: _shell(0, 0.62, 0.72, 1.35, rim=0.27),
        # hi-hat: two cymbals on top of each other
        3: stand
        + [
            _ellipse(0, 0.55, 1.0, 0.17),
            _ellipse(0, 0.12, 1.0, 0.17),
            _line(0, 0.55, 0, 1.0),
        ],
        # crash: a tilted cymbal that rings
        4: stand
        + [
            _ellipse(0, 0.12, 1.0, 0.19, angle=18),
            _line(-0.62, 0.45, -0.85, 0.9, 0.14),
            _line(-0.12, 0.62, -0.12, 1.0, 0.14),
            _line(0.4, 0.74, 0.62, 1.0, 0.14),
        ],
        # ride: a large flat cymbal with its bell
        5: stand + [_ellipse(0, 0.15, 1.0, 0.22), _ellipse(0, 0.38, 0.34, 0.27)],
    }
    return {cls: Path.make_compound_path(*parts) for cls, parts in icons.items()}


ICONS = _icons()


def draw_icon(ax, instrument, x, y, size, color):
    """Draw the icon of an instrument at (x, y); `size` is in points"""
    ax.scatter(
        [x], [y], s=size**2, marker=ICONS[instrument], c=color, linewidths=0, zorder=5
    )


# ------------------------------------------------------------------ the grid
def onset_of(note):
    """The time of a note in the bar, in quarter notes"""
    return time_DEcoder(note[:7], ppq=1)


def real_notes(beat):
    """The notes of a beat that are drum hits (not the END token)"""
    return [note for note in beat if note[7] in ROW_OF]


def draw_tracks(ax, title="", title_color=TEXT, probabilities=None):
    """
    An empty drum machine: one track for each instrument, with its icon, and one
    bar of four quarter notes. `probabilities` (one value for each instrument
    class) highlights the track names.
    """
    ax.set_facecolor(BACKGROUND)
    # a hit on the last 32nd note of the bar reaches a bit over its end
    ax.set_xlim(-1.0, 4.12)
    ax.set_ylim(-0.55, len(TRACKS) - 0.45)
    for cls, name, color in TRACKS:
        row = ROW_OF[cls]
        ax.add_patch(
            Rectangle((0, row - 0.46), 4.12, 0.92, color=TRACK_BACKGROUND, zorder=0)
        )
        ax.add_patch(Rectangle((-1.0, row - 0.46), 0.06, 0.92, color=color))
        if probabilities is not None:
            ax.add_patch(
                Rectangle(
                    (-0.93, row - 0.46),
                    0.9,
                    0.92,
                    color=color,
                    alpha=0.7 * float(probabilities[cls]),
                    linewidth=0,
                )
            )
        draw_icon(ax, cls, -0.72, row, 21, color)
        ax.text(-0.52, row, name, color=TEXT, va="center", fontsize=9)
    # lines for the sixteenth notes and (stronger) for the quarter notes
    for step in range(17):
        quarter = step % 4 == 0
        ax.axvline(
            step / 4,
            color=MUTED if quarter else GRID,
            linewidth=1.0 if quarter else 0.6,
            alpha=0.6 if quarter else 0.8,
            zorder=1,
        )
    ax.set_xticks(np.arange(4) + 0.5, ["beat 1", "beat 2", "beat 3", "beat 4"])
    ax.tick_params(length=0, colors=MUTED, labelsize=8)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, color=title_color, fontsize=10, loc="left")


def draw_hit(ax, note, color=None, outline=None, icon_size=19):
    """
    A drum hit: a pad that starts at the time of the note, with the icon of the
    instrument. The louder the hit, the stronger the color of the pad.
    """
    instrument = int(note[7])
    onset, row = onset_of(note), ROW_OF[instrument]
    velocity = min(int(note[8]), 7)
    ax.add_patch(
        FancyBboxPatch(
            (onset + 0.015, row - 0.37),
            0.2,
            0.74,
            boxstyle="round,pad=0,rounding_size=0.05",
            facecolor=color or COLOR_OF[instrument],
            edgecolor=outline or "none",
            linewidth=2 if outline else 0,
            alpha=0.45 + 0.55 * velocity / 7,
            mutation_aspect=4,
            zorder=3,
        )
    )
    draw_icon(ax, instrument, onset + 0.115, row, icon_size, BACKGROUND)


def _new_figure(height, rows=1, **kwargs):
    fig, axes = plt.subplots(rows, 1, figsize=(12, height), dpi=80, **kwargs)
    fig.patch.set_facecolor(BACKGROUND)
    plt.close(fig)
    return fig, axes


def plot_beat(beat, title="", ax=None, n_seed=0):
    """Show a beat as in a drum machine; the first `n_seed` notes are gray"""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(12, 3.6), dpi=80)
        fig.patch.set_facecolor(BACKGROUND)
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.09, top=0.9)
    draw_tracks(ax, title)
    for i, note in enumerate(beat):
        if note[7] in ROW_OF:
            draw_hit(ax, note, color=SEED_COLOR if i < n_seed else None)
    if show:
        plt.show()


# ------------------------------------------------- frames: one note at a time
def onset_probabilities(time_distributions):
    """
    The probability of each of the 32 positions (32nd notes) of the bar, from
    the distributions of the first five time fields (which are independent given
    the past). Each of these fields says whether to add a half note, a quarter,
    an eighth, a sixteenth and a 32nd.
    """
    p = np.ones(1)
    for distribution in time_distributions[:5]:
        p = np.outer(p, distribution[:2]).ravel()
    return p


def _bar_panel(ax, values, colors, labels, title):
    ax.set_facecolor(BACKGROUND)
    ax.bar(np.arange(len(values)), values, color=colors, width=0.75)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(np.arange(len(values)), labels, fontsize=8)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=9, loc="left")


def sequential_frames(beat, distributions, n_seed, verb="sampled"):
    """
    Frames of a model that chooses one note after the other.

    Parameters
    ----------
    beat : np.ndarray
        The generated beat, (notes, 11).
    distributions : list of np.ndarray
        For each of the 11 fields, an array of shape (notes, classes). Row i has
        the probabilities from which note i was chosen.
    n_seed : int
        Number of notes at the start that were given.
    verb : str
        How the title says that a note was chosen.

    Returns
    -------
    The figure, a function that draws a frame in it, and the number of frames
    (two for each new note).
    """
    fig = plt.figure(figsize=(12, 6.4), dpi=80)
    fig.patch.set_facecolor(BACKGROUND)
    grid = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], width_ratios=[1, 1.15])
    tracks = fig.add_subplot(grid[0, :])
    instrument_ax = fig.add_subplot(grid[1, 0])
    velocity_ax = fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(
        left=0.03, right=0.98, bottom=0.08, top=0.94, hspace=0.38, wspace=0.12
    )
    plt.close(fig)

    def draw(frame):
        # two frames for each new note: the probabilities, then the choice
        step, chosen_now = n_seed + frame // 2, frame % 2 == 1
        note = beat[step]
        is_end = note[7] == END
        p_instrument = distributions[7][step]

        for ax in (tracks, instrument_ax, velocity_ax):
            ax.clear()
        if not chosen_now:
            title = f"Note {step + 1}: which hit comes next, and when? (white)"
        elif is_end:
            title = f"Note {step + 1}: {verb} END, the beat is finished"
        else:
            title = (
                f"Note {step + 1}: {verb} {NAME_OF[note[7]]} at quarter note "
                f"{onset_of(note) + 1:.3g}, velocity {min(int(note[8]), 7) * 16}"
            )
        draw_tracks(tracks, title, probabilities=None if chosen_now else p_instrument)

        for i in range(step + int(chosen_now)):
            if beat[i][7] in ROW_OF:
                new = chosen_now and i == step
                draw_hit(
                    tracks,
                    beat[i],
                    color=SEED_COLOR if i < n_seed else None,
                    outline=HIGHLIGHT if new else None,
                )
        if not chosen_now:
            # p(next hit is this instrument at this time) = the product of both
            p_time = onset_probabilities([d[step] for d in distributions[:7]])
            joint = np.array([p_instrument[cls] * p_time for cls, _, _ in TRACKS])
            strongest = max(joint.max(), 1e-12)
            for (cls, _, _), row_p in zip(TRACKS, joint):
                for position in np.flatnonzero(row_p > 0.03 * strongest):
                    tracks.add_patch(
                        Rectangle(
                            (position / 8, ROW_OF[cls] - 0.37),
                            0.12,
                            0.74,
                            color=HIGHLIGHT,
                            alpha=0.1 + 0.75 * row_p[position] / strongest,
                            linewidth=0,
                            # below the pads of the hits
                            zorder=2,
                        )
                    )

        classes = [cls for cls, _, _ in TRACKS][::-1]
        colors = [COLOR_OF[c] for c in classes] + [MUTED]
        labels = [NAME_OF[c] for c in classes] + ["END"]
        values = p_instrument[classes + [END]]
        if chosen_now:
            index = (classes + [END]).index(int(note[7]))
            labels[index] = f"▶ {labels[index]}"
        _bar_panel(instrument_ax, values, colors, labels, "p(next instrument)")

        colors = ["#6da7ec"] * 8
        if chosen_now and not is_end:
            colors[int(note[8])] = HIGHLIGHT
        _bar_panel(
            velocity_ax,
            distributions[8][step][:8],
            colors,
            [str(v * 16) for v in range(8)],
            "p(velocity of the next hit, if it is not the end)",
        )

    return fig, draw, 2 * (len(beat) - n_seed)


# ------------------------------------------------------------- frames: search
def search_frames(history, result, n_seed):
    """
    Frames that show how beam search builds a beat.

    `history` has, for each new note, a tuple (candidates, number of kept
    partial beats). The candidates are tuples (log2 probability, beat), best
    first. `result` is the beat that the search returns.
    """
    fig = plt.figure(figsize=(12, 4.4), dpi=80)
    fig.patch.set_facecolor(BACKGROUND)
    grid = fig.add_gridspec(1, 2, width_ratios=[4.2, 1])
    tracks = fig.add_subplot(grid[0, 0])
    ranks = fig.add_subplot(grid[0, 1])
    fig.subplots_adjust(left=0.01, right=0.98, bottom=0.12, top=0.86, wspace=0.12)
    plt.close(fig)

    def draw(frame):
        final = frame >= len(history)
        candidates, n_kept = history[min(frame, len(history) - 1)]
        best = result if final else candidates[0][1]

        title, color = "Beam search: the result", TEXT
        if not final:
            title = (
                f"Step {frame + 1}: the most probable partial beat "
                "(white dots: hits of the other ones)"
            )
            if frame > 0:
                previous = history[frame - 1][0][0][1]
                # the best one now is not a continuation of the best one before
                if not np.array_equal(best[: len(previous)], previous):
                    title += "\nIt is NOT a continuation of the best one before!"
                    color = "#e66767"
        tracks.clear()
        draw_tracks(tracks, title, color)
        for i, note in enumerate(best):
            if note[7] in ROW_OF:
                draw_hit(tracks, note, color=SEED_COLOR if i < n_seed else None)

        if not final and len(candidates) > 1:
            in_best = {(onset_of(n), n[7]) for n in real_notes(best)}
            counts = {}
            for _, other in candidates[1:]:
                for key in {(onset_of(n), n[7]) for n in real_notes(other)}:
                    if key not in in_best:
                        counts[key] = counts.get(key, 0) + 1
            for (onset, instrument), count in counts.items():
                tracks.plot(
                    onset + 0.115,
                    ROW_OF[instrument],
                    "o",
                    color=HIGHLIGHT,
                    alpha=0.25 + 0.75 * count / (len(candidates) - 1),
                    markersize=6,
                    zorder=6,
                )

        ranks.clear()
        ranks.set_facecolor(BACKGROUND)
        log_p = np.array([score for score, _ in candidates])
        relative = 2.0 ** (log_p - log_p[0])
        ended = [beat[-1][7] == END for _, beat in candidates]
        colors = ["#3987e5" if i == 0 else "#d95926" for i in range(len(relative))]
        ranks.barh(np.arange(len(relative)), relative, color=colors, height=0.75)
        for i, finished in enumerate(ended):
            if finished:
                ranks.text(
                    min(relative[i], 0.75) + 0.02, i, "ended", color=TEXT,
                    va="center", fontsize=7,
                )
        ranks.set_ylim(max(len(c) for c, _ in history) - 0.4, -0.6)
        ranks.set_xlim(0, 1.05)
        step = max(1, len(relative) // 10)
        positions = np.arange(0, len(relative), step)
        ranks.set_yticks(positions, positions + 1)
        ranks.tick_params(colors=MUTED, labelsize=8, length=0)
        for spine in ranks.spines.values():
            spine.set_visible(False)
        ranks.set_xlabel("Probability relative to the best", color=MUTED, fontsize=8)
        ranks.set_title(f"{n_kept} partial beats kept", color=TEXT, fontsize=9)

    return fig, draw, len(history) + 1


# ----------------------------------------------------------------- the widget
def decoding_explorer(
    models: dict,
    decode,
    seeds: dict,
    distributions_of,
    bits_of,
    play=None,
    default_seed: str = None,
    default_strategy: str = "sampling",
    max_notes: int = 24,
):
    """
    Interactive comparison of decoding strategies and of drum Transformers.

    Parameters
    ----------
    models : dict
        Name of each model and the model itself. The first one is selected at the
        start.
    decode : callable
        decode(strategy, seed, max_notes, temperature, beam_width, rng, history,
        model) returns a beat (see the notebook).
    seeds : dict
        Name of each beginning of a beat and its notes, shape (notes, 11). It may
        have no notes.
    distributions_of : callable
        distributions_of(beat, temperature, model) returns, for each of the 11
        fields, the probabilities of each note given the notes before it.
    bits_of : callable
        bits_of(beat, n_seed, model) returns the bits per new note.
    play : callable, optional
        play(beat) returns the audio signal and its sample rate.
    default_seed : str, optional
        The beginning that is selected at the start.
    default_strategy : str
        The strategy that is selected at the start.
    max_notes : int
        Largest number of new notes at the start.

    Returns
    -------
    ipywidgets.VBox
    """
    style = {"description_width": "initial"}
    controls = {
        "model": widgets.Dropdown(options=list(models), description="Model"),
        "compare": widgets.Dropdown(
            options=[
                ("the strategies (with the selected model)", "strategies"),
                ("the models (with the selected strategy)", "models"),
            ],
            value="strategies",
            description="Compare below",
            style=style,
        ),
        "strategy": widgets.Dropdown(
            options=[(label, name) for name, label in STRATEGY_LABELS.items()],
            value=default_strategy,
            description="Strategy",
        ),
        "seed_beat": widgets.Dropdown(
            options=list(seeds),
            value=default_seed or list(seeds)[0],
            description="Beginning",
            style=style,
        ),
        "max_notes": widgets.IntSlider(
            value=max_notes, min=4, max=32, description="Max. new notes",
            style=style, continuous_update=False,
        ),
        "temperature": widgets.FloatSlider(
            value=1.0, min=0.1, max=3.0, step=0.1,
            description="Temperature (sampling)", style=style,
            continuous_update=False,
        ),
        "beam_width": widgets.IntSlider(
            value=5, min=1, max=30, description="Beam width (beam search)",
            style=style, continuous_update=False,
        ),
        "random_seed": widgets.BoundedIntText(
            value=0, min=0, max=100000, description="Random seed (sampling)",
            style=style,
        ),
    }

    player = widgets.Play(value=0, min=0, max=1, interval=800, description="Play")
    slider = widgets.IntSlider(value=0, min=0, max=1, description="Frame")
    # the play button moves the slider (in the browser)
    widgets.jslink((player, "value"), (slider, "value"))
    animation_box = widgets.VBox()
    comparison_box = widgets.VBox()
    state = {"draw": None, "figure": None, "frames": {}}

    def run(strategy, history=None, model_name=None):
        return decode(
            strategy,
            seed=seeds[controls["seed_beat"].value],
            max_notes=controls["max_notes"].value,
            temperature=controls["temperature"].value,
            beam_width=controls["beam_width"].value,
            # the same random numbers each time
            rng=np.random.RandomState(controls["random_seed"].value),
            history=history,
            model=models[model_name or controls["model"].value],
        )

    def show_frame(*_):
        if state["draw"] is None:
            return
        frame = slider.value
        if frame not in state["frames"]:
            state["draw"](frame)
            state["frames"][frame] = _png(state["figure"])
        animation_box.children = [_image(state["frames"][frame])]

    def build_animation(strategy, beats):
        n_seed = len(seeds[controls["seed_beat"].value])
        model_name = controls["model"].value
        if strategy == "beam search":
            history = []
            beat = run(strategy, history=history)
            return search_frames(history, beat, n_seed)
        temperature = controls["temperature"].value if strategy == "sampling" else 1.0
        return sequential_frames(
            beats[strategy],
            distributions_of(beats[strategy], temperature, model=models[model_name]),
            n_seed,
            verb="sampled" if strategy == "sampling" else "most probable:",
        )

    def strategy_label(name):
        if name == "beam search":
            return f"{STRATEGY_LABELS[name]} (width {controls['beam_width'].value})"
        return STRATEGY_LABELS[name]

    def comparison_rows(beats):
        """
        The beats that are compared below: for each one its label, the model that
        generated it, the beat and whether it is the selected one.
        """
        model_name, strategy = controls["model"].value, controls["strategy"].value
        if controls["compare"].value == "strategies":
            return [
                (strategy_label(name), model_name, beat, name == strategy)
                for name, beat in beats.items()
            ]
        return [
            (
                name,
                name,
                beats[strategy] if name == model_name else run(strategy, model_name=name),
                name == model_name,
            )
            for name in models
        ]

    def build_comparison(beats):
        n_seed = len(seeds[controls["seed_beat"].value])
        compared = comparison_rows(beats)
        fig, axes = _new_figure(3.0 * len(compared), rows=len(compared))
        axes = np.atleast_1d(axes)
        fig.subplots_adjust(
            left=0.01, right=0.99, bottom=0.12 / len(compared),
            top=1 - 0.12 / len(compared), hspace=0.3,
        )
        rows = []
        for ax, (label, generator, beat, selected) in zip(axes, compared):
            # how probable each model finds this beat
            scores = {name: bits_of(beat, n_seed, model=m) for name, m in models.items()}
            hits = real_notes(beat)
            ended = "yes" if beat[-1][7] == END else "no (maximum reached)"
            plot_beat(
                beat,
                f"{label}: {scores[generator]:.2f} bits per new note "
                f"(model: {generator})",
                ax,
                n_seed,
            )
            if selected:
                ax.title.set_fontweight("bold")
            per_instrument = ", ".join(
                f"{NAME_OF[cls]} {sum(n[7] == cls for n in hits)}"
                for cls, _, _ in TRACKS
                if any(n[7] == cls for n in hits)
            )
            cells = "".join(
                f"<td>{'<u>' if name == generator else ''}{value:.3f}"
                f"{'</u>' if name == generator else ''}</td>"
                for name, value in scores.items()
            )
            rows.append(
                f"<tr><td><b>{label}</b></td>{cells}<td>{len(hits)}</td>"
                f"<td>{ended}</td><td>{tempo_of_tokens(beat)}</td>"
                f"<td style='text-align:left'>{per_instrument}</td></tr>"
            )
        image = _image(_png(fig))
        score_headers = "".join(f"<th>bits per new note<br>{name}</th>" for name in models)
        table = widgets.HTML(
            "<table style='border-spacing:8px 2px;border-collapse:separate'>"
            f"<tr><th></th>{score_headers}<th>hits</th><th>ended?</th>"
            "<th>tempo (bpm)</th><th>hits per instrument</th></tr>"
            + "".join(rows)
            + "</table><i>Lower: more probable for that model. Underlined: the "
            "model that generated the beat.</i>"
        )
        what = (
            f"the strategies, with the model: {controls['model'].value}"
            if controls["compare"].value == "strategies"
            else f"the models, with: {strategy_label(controls['strategy'].value)}"
        )
        children = [
            widgets.HTML(
                f"<h4>Comparing {what} (same beginning; its notes are gray)</h4>"
            ),
            image,
            table,
        ]
        if play is not None:
            for label, _, beat, _ in compared:
                signal, sample_rate = play(beat)
                audio = widgets.Audio(
                    value=_wav(signal, sample_rate), format="wav", autoplay=False,
                    loop=False,
                )
                name_label = widgets.Label(label, layout={"width": "190px"})
                children.append(widgets.HBox([name_label, audio]))
        comparison_box.children = children

    def update(*_):
        strategy = controls["strategy"].value
        # only the settings that the strategy uses are active
        controls["temperature"].disabled = strategy != "sampling"
        controls["beam_width"].disabled = strategy != "beam search"
        state["draw"] = None
        player.playing = False
        try:
            beats = {name: run(name) for name in STRATEGY_LABELS}
            figure, draw, n_frames = build_animation(strategy, beats)
            state.update(figure=figure, draw=None, frames={})
            slider.value = 0
            player.max = slider.max = n_frames - 1
            state["draw"] = draw
            show_frame()
            build_comparison(beats)
        except Exception as error:  # show the error in the widget
            animation_box.children = [
                widgets.HTML(f"<pre>{type(error).__name__}: {error}</pre>")
            ]
            comparison_box.children = []
            raise

    for control in controls.values():
        control.observe(update, names="value")
    slider.observe(show_frame, names="value")

    rows = [
        ("model", "compare"),
        ("strategy", "seed_beat", "max_notes"),
        ("temperature", "beam_width", "random_seed"),
    ]
    box = widgets.VBox(
        [
            widgets.HBox([controls[k] for k in row], layout={"flex_flow": "row wrap"})
            for row in rows
        ]
        + [widgets.HBox([player, slider]), animation_box, comparison_box]
    )
    update()
    # for tests and for changing the settings from code
    box.controls, box.frame_slider = controls, slider
    return box
