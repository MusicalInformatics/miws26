"""
Interactive widget of the notebook on recurrent neural networks: choose a
decoding strategy, watch how the melody is built, and compare the strategies.

It reuses parts of the widget of the notebook on Markov models, so the folder
`markov_models` has to be in the path.
"""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from matplotlib.patches import Rectangle

from markov_plots import search_frames, note_name
from markov_explorer import _png, _image, _wav

# titles of the panels with the probabilities of pitch, duration and IOI
RNN_TITLES = (
    "p(next pitch | all notes so far)",
    "p(next duration in s)",
    "p(next inter-onset interval (IOI) in s)",
)

# the names that `decode` knows, and how they are shown
STRATEGY_LABELS = {
    "sampling": "Sampling",
    "greedy": "Greedy search",
    "beam search": "Beam search",
}


def sequential_frames(
    pitches,
    durations,
    iois,
    distributions,
    n_seed,
    verb="sampled",
    titles=RNN_TITLES,
    unit="s",
    compact=False,
):
    """
    Frames of a network that chooses one note after the other.

    Parameters
    ----------
    pitches, durations, iois : array
        The classes of each feature (the values of the one-hot positions).
    distributions : list of three arrays
        For pitch, duration and IOI, an array of shape (notes, classes). Row t
        has the probabilities from which note t was chosen.
    n_seed : int
        Number of notes at the start that were given.
    verb : str
        How the title says that a note was chosen.
    titles : tuple of str
        Titles of the panels of pitch, duration and IOI.
    unit : str
        Unit of the durations and IOIs.
    compact : bool
        Only show the durations and IOIs that are chosen or have a probability
        of at least 0.01 at some step (useful if there are many values).

    Returns
    -------
    A function that takes the melody (an array of shape (notes, 3) with the
    class of each feature) and returns the figure, a function that draws a
    frame in it, and the number of frames (two for each new note).
    """
    pitches = np.asarray(pitches, dtype=int)

    def frames(melody):
        pitch_p, duration_p, ioi_p = distributions
        values = pitches[melody[:, 0]]
        relevant = set(values)
        for distribution in pitch_p[n_seed:]:
            relevant.update(pitches[distribution > 0.03])
        low, high = min(relevant) - 1, max(relevant) + 1
        visible = (pitches >= low) & (pitches <= high)

        fig = plt.figure(figsize=(11, 7), dpi=80)
        grid = fig.add_gridspec(2, 4, height_ratios=[2.6, 1])
        roll = fig.add_subplot(grid[0, :3])
        pitch_bars = fig.add_subplot(grid[0, 3], sharey=roll)
        duration_bars = fig.add_subplot(grid[1, :2])
        ioi_bars = fig.add_subplot(grid[1, 2:])
        fig.subplots_adjust(
            left=0.07, right=0.98, bottom=0.11, top=0.92, wspace=0.35, hspace=0.35
        )
        plt.close(fig)
        ticks = np.arange(low, high + 1)
        if len(ticks) > 30:
            ticks = ticks[(ticks % 12 == 0) | (ticks % 12 == 7)]
        tick_names = [note_name(t) for t in ticks]
        highest = max(pitch_p[n_seed:].max(), 0.05)
        # the durations and IOIs that are shown
        shown = {}
        for feature, p in [(1, duration_p), (2, ioi_p)]:
            keep = np.ones(p.shape[1], dtype=bool)
            if compact:
                keep = p[n_seed:].max(0) >= 0.01
                keep[melody[:, feature]] = True
            shown[feature] = np.flatnonzero(keep)

        def square(t, value, **kwargs):
            return Rectangle((t - 0.45, value - 0.45), 0.9, 0.9, linewidth=0, **kwargs)

        def draw(frame):
            # two frames for each new note: the probabilities, then the choice
            step, chosen_now = n_seed + frame // 2, frame % 2 == 1

            roll.clear()
            roll.set_ylim(low - 0.5, high + 0.5)
            roll.set_xlim(-0.5, len(melody) - 0.5)
            roll.set_yticks(ticks, tick_names)
            every = max(1, len(melody) // 20)
            positions = np.arange(0, len(melody), every)
            roll.set_xticks(positions, positions + 1)
            roll.set_xlabel("Time step")
            roll.set_ylabel("Pitch")
            # the network sees all previous notes (blue)
            for t in range(step + int(chosen_now)):
                color = "firebrick" if chosen_now and t == step else "tab:blue"
                roll.add_patch(square(t, values[t], color=color))
            if not chosen_now:
                distribution = pitch_p[step]
                for value, p in zip(pitches[visible], distribution[visible]):
                    if p > 1e-3:
                        alpha = 0.15 + 0.85 * p / distribution.max()
                        roll.add_patch(
                            square(step, value, color="darkorange", alpha=alpha)
                        )
                roll.set_title(f"Note {step + 1}: which note comes next?")
            else:
                roll.set_title(
                    f"Note {step + 1}: {verb} {note_name(values[step])}, duration "
                    f"{durations[melody[step, 1]]:.3g} {unit}, "
                    f"IOI {iois[melody[step, 2]]:.3g} {unit}"
                )

            pitch_bars.clear()
            colors = np.full(len(pitches), "darkorange", dtype=object)
            if chosen_now:
                colors[melody[step, 0]] = "firebrick"
            pitch_bars.barh(
                pitches[visible],
                pitch_p[step][visible],
                height=0.8,
                color=list(colors[visible]),
            )
            pitch_bars.set_xlim(0, 1.05 * highest)
            pitch_bars.set_title(titles[0], fontsize=9)
            pitch_bars.tick_params(left=False, labelleft=False)
            # clearing a panel also resets the (shared) note axis
            roll.set_yticks(ticks, tick_names)
            roll.tick_params(labelleft=True)

            for ax, classes, p, feature in [
                (duration_bars, durations, duration_p, 1),
                (ioi_bars, iois, ioi_p, 2),
            ]:
                ax.clear()
                indices = shown[feature]
                colors = [
                    "firebrick"
                    if chosen_now and index == melody[step, feature]
                    else "darkorange"
                    for index in indices
                ]
                ax.bar(np.arange(len(indices)), p[step][indices], color=colors)
                ax.set_ylim(0, 1.05)
                ax.set_xticks(
                    np.arange(len(indices)),
                    [f"{value:.3g}" for value in classes[indices]],
                    rotation=90,
                    fontsize=7,
                )
                ax.set_title(titles[feature], fontsize=9)

        return fig, draw, 2 * (len(melody) - n_seed)

    return frames


def _plot_comparison(melodies, notes_of, n_seed, titles, selected):
    """Piano rolls (in seconds) of the melodies of all strategies"""
    fig, axes = plt.subplots(
        len(melodies), 1, figsize=(11, 2.2 * len(melodies)), sharex=True,
        sharey=True, dpi=80,
    )
    for ax, (name, melody) in zip(np.atleast_1d(axes), melodies.items()):
        notes = notes_of(melody)
        color = "firebrick" if name == selected else "0.35"
        for t, note in enumerate(notes):
            ax.add_patch(
                Rectangle(
                    (note["onset_sec"], note["pitch"] - 0.4),
                    note["duration_sec"] * 0.95,
                    0.8,
                    color="tab:blue" if t < n_seed else color,
                    linewidth=0,
                )
            )
        ax.autoscale_view()
        ax.set_title(titles[name], fontsize=10, color=color)
    ticks = np.atleast_1d(axes)[0].get_yticks()
    np.atleast_1d(axes)[0].set_yticks(
        [t for t in ticks if t == int(t)], [note_name(t) for t in ticks if t == int(t)]
    )
    np.atleast_1d(axes)[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    image = _image(_png(fig))
    plt.close(fig)
    return image


def decoding_explorer(
    decode,
    seeds: dict,
    classes,
    distributions_of,
    notes_of,
    bits_of,
    play=None,
    default_seed: str = None,
    default_strategy: str = "sampling",
    n_notes: int = 20,
    titles=RNN_TITLES,
    unit: str = "s",
    compact: bool = False,
):
    """
    Interactive comparison of decoding strategies for a recurrent network.

    Parameters
    ----------
    decode : callable
        decode(strategy, seed, n_notes, temperature, beam_width, rng, history)
        returns a melody (see the notebook): an array of shape (notes, 3).
    seeds : dict
        Name of each seed melody and the melody itself, shape (notes, 3).
    classes : tuple of three arrays
        The pitches, durations and IOIs that the network knows.
    distributions_of : callable
        distributions_of(melody, temperature) returns, for each feature, the
        probabilities of each note given the notes before it.
    notes_of : callable
        notes_of(melody) returns the note array of a melody.
    bits_of : callable
        bits_of(melody, n_seed) returns the bits per generated note.
    play : callable, optional
        play(melody) returns the audio signal and its sample rate.
    default_seed : str, optional
        The seed that is selected at the start.
    default_strategy : str
        The strategy that is selected at the start.
    n_notes : int
        Number of new notes at the start.
    titles, unit, compact :
        See `sequential_frames`.

    Returns
    -------
    ipywidgets.VBox
    """
    pitches, durations, iois = classes
    style = {"description_width": "initial"}
    controls = {
        "strategy": widgets.Dropdown(
            options=[(label, name) for name, label in STRATEGY_LABELS.items()],
            value=default_strategy,
            description="Strategy",
        ),
        "seed_melody": widgets.Dropdown(
            options=list(seeds),
            value=default_seed or list(seeds)[0],
            description="Seed melody",
            style=style,
        ),
        "n_notes": widgets.IntSlider(
            value=n_notes, min=5, max=40, description="New notes",
            continuous_update=False,
        ),
        "temperature": widgets.FloatSlider(
            value=1.0, min=0.1, max=3.0, step=0.1,
            description="Temperature (sampling)", style=style,
            continuous_update=False,
        ),
        "beam_width": widgets.IntSlider(
            value=5, min=1, max=50, description="Beam width (beam search)",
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

    def run(strategy, history=None):
        return decode(
            strategy,
            seed=seeds[controls["seed_melody"].value],
            n_notes=controls["n_notes"].value,
            temperature=controls["temperature"].value,
            beam_width=controls["beam_width"].value,
            # the same random numbers each time
            rng=np.random.RandomState(controls["random_seed"].value),
            history=history,
        )

    def show_frame(*_):
        if state["draw"] is None:
            return
        frame = slider.value
        if frame not in state["frames"]:
            state["draw"](frame)
            state["frames"][frame] = _png(state["figure"])
        animation_box.children = [_image(state["frames"][frame])]

    def build_animation(strategy, melodies):
        n_seed = len(seeds[controls["seed_melody"].value])
        if strategy == "beam search":
            history = []
            melody = run(strategy, history=history)
            # the search plot needs one number per note: the "event" of the
            # three features, and the pitch of every possible event
            shape = (len(pitches), len(durations), len(iois))
            pitch_of_event = np.repeat(pitches, len(durations) * len(iois))

            def to_events(notes):
                return np.ravel_multi_index(np.asarray(notes).T, shape)

            history = [
                ([(score, list(to_events(notes))) for score, notes in beams], n_kept)
                for beams, n_kept in history
            ]
            return search_frames(
                pitch_of_event,
                history,
                to_events(melody),
                STRATEGY_LABELS[strategy],
            )

        melody = melodies[strategy]
        temperature = controls["temperature"].value if strategy == "sampling" else 1.0
        frames = sequential_frames(
            pitches,
            durations,
            iois,
            distributions_of(melody, temperature),
            n_seed,
            verb="sampled" if strategy == "sampling" else "most probable:",
            titles=titles,
            unit=unit,
            compact=compact,
        )
        return frames(melody)

    def build_comparison(melodies):
        n_seed = len(seeds[controls["seed_melody"].value])
        selected = controls["strategy"].value
        titles, rows = {}, []
        for name, melody in melodies.items():
            label = STRATEGY_LABELS[name]
            if name == "beam search":
                label += f" (width {controls['beam_width'].value})"
            bits = bits_of(melody, n_seed)
            titles[name] = f"{label}: {bits:.2f} bits per new note"
            notes = " ".join(note_name(v) for v in pitches[melody[n_seed:, 0]])
            rows.append(
                f"<tr><td><b>{label}</b></td><td>{bits:.3f}</td>"
                f"<td>{-bits * (len(melody) - n_seed):.1f}</td>"
                f"<td>{len(set(melody[n_seed:, 0]))}</td>"
                f"<td style='text-align:left'>{notes}</td></tr>"
            )
        table = widgets.HTML(
            "<table style='border-spacing:8px 2px;border-collapse:separate'>"
            "<tr><th>Strategy</th><th>bits per new note<br>(lower: more probable)"
            "</th><th>log2 p(new notes | seed)</th><th>different pitches</th>"
            "<th>new notes</th></tr>" + "".join(rows) + "</table>"
        )
        children = [
            widgets.HTML(
                "<h4>Compare the strategies (same seed melody and length; the "
                "seed is blue)</h4>"
            ),
            _plot_comparison(melodies, notes_of, n_seed, titles, selected),
            table,
        ]
        if play is not None:
            for name, melody in melodies.items():
                signal, sample_rate = play(melody)
                audio = widgets.Audio(
                    value=_wav(signal, sample_rate), format="wav", autoplay=False,
                    loop=False,
                )
                label = widgets.Label(STRATEGY_LABELS[name], layout={"width": "190px"})
                children.append(widgets.HBox([label, audio]))
        comparison_box.children = children

    def update(*_):
        strategy = controls["strategy"].value
        # only the settings that the strategy uses are active
        controls["temperature"].disabled = strategy != "sampling"
        controls["beam_width"].disabled = strategy != "beam search"
        state["draw"] = None
        player.playing = False
        try:
            melodies = {name: run(name) for name in STRATEGY_LABELS}
            figure, draw, n_frames = build_animation(strategy, melodies)
            state.update(figure=figure, draw=None, frames={})
            slider.value = 0
            player.max = slider.max = n_frames - 1
            state["draw"] = draw
            show_frame()
            build_comparison(melodies)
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
        ("strategy", "seed_melody", "n_notes"),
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
