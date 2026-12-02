"""
Interactive widget of the notebook on Markov models: choose a model and a
decoding strategy, watch how the melody is built, and compare the strategies.
"""

import io

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets

from markov_plots import markov_frames, search_frames, note_name

# the names that `decode` knows, and how they are shown
STRATEGY_LABELS = {
    "sampling": "Sampling",
    "greedy": "Greedy",
    "beam search": "Beam search",
    "viterbi": "Viterbi-like (most probable)",
}


def _png(figure, dpi=80) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def _image(data: bytes) -> widgets.Image:
    return widgets.Image(value=data, format="png", layout={"max_width": "100%"})


def decoding_explorer(
    models: dict,
    decode,
    values,
    melody_bits,
    play=None,
    longest_copy=None,
    default_model: str = None,
    default_strategy: str = "sampling",
    length: int = 20,
):
    """
    Interactive comparison of decoding strategies.

    Parameters
    ----------
    models : dict
        Name of each model and the model itself. A model has the attribute
        `order`, a method `next_distribution(melody)` (which returns the
        probabilities and the length of the context that was used) and,
        optionally, `times_seen(context)`.
    decode : callable
        decode(model, strategy, start, length, temperature, beam_width, history)
        returns a melody (see the notebook).
    values : array
        The note (MIDI pitch or pitch class) of each index of the alphabet.
    melody_bits : callable
        melody_bits(melody, model) returns the bits per note of a melody.
    play : callable, optional
        play(melody) returns the audio signal and its sample rate.
    longest_copy : callable, optional
        longest_copy(melody) returns the length of the longest passage of the
        melody that appears in the training data.
    default_model : str, optional
        The model that is selected at the start.
    default_strategy : str
        The strategy that is selected at the start.
    length : int
        Number of notes at the start.

    Returns
    -------
    ipywidgets.VBox
    """
    values = np.asarray(values, dtype=int)
    style = {"description_width": "initial"}

    note_options = [("none (the strategy decides)", None)] + [
        (note_name(value), index) for index, value in enumerate(values)
    ]
    c_values = np.flatnonzero(values == (60 if values.max() > 11 else 0))
    controls = {
        "model": widgets.Dropdown(
            options=list(models),
            value=default_model or list(models)[0],
            description="Model",
        ),
        "strategy": widgets.Dropdown(
            options=[(label, name) for name, label in STRATEGY_LABELS.items()],
            value=default_strategy,
            description="Strategy",
        ),
        "start": widgets.Dropdown(
            options=note_options,
            value=int(c_values[0]) if len(c_values) else None,
            description="First note",
        ),
        "length": widgets.IntSlider(
            value=length, min=8, max=40, description="Notes", continuous_update=False
        ),
        "temperature": widgets.FloatSlider(
            value=1.0,
            min=0.1,
            max=5.0,
            step=0.1,
            description="Temperature (sampling)",
            style=style,
            continuous_update=False,
        ),
        "beam_width": widgets.IntSlider(
            value=5,
            min=1,
            max=50,
            description="Beam width (beam search)",
            style=style,
            continuous_update=False,
        ),
        "seed": widgets.BoundedIntText(
            value=0, min=0, max=100000, description="Seed (sampling)", style=style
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
        start = [] if controls["start"].value is None else [controls["start"].value]
        # the same random numbers each time, without changing the global state
        random_state = np.random.get_state()
        np.random.seed(controls["seed"].value)
        try:
            return decode(
                models[controls["model"].value],
                strategy,
                start=start,
                length=controls["length"].value,
                temperature=controls["temperature"].value,
                beam_width=controls["beam_width"].value,
                history=history,
            )
        finally:
            np.random.set_state(random_state)

    def show_frame(*_):
        if state["draw"] is None:
            return
        frame = slider.value
        if frame not in state["frames"]:
            state["draw"](frame)
            state["frames"][frame] = _png(state["figure"])
        animation_box.children = [_image(state["frames"][frame])]

    def build_animation(strategy):
        model = models[controls["model"].value]
        history = [] if strategy in ("beam search", "viterbi") else None
        melody = run(strategy, history=history)
        if history is not None:
            return search_frames(values, history, melody, STRATEGY_LABELS[strategy])

        temperature = controls["temperature"].value

        def shown_distribution(so_far):
            """The probabilities from which the note is really chosen"""
            distribution, n = model.next_distribution(so_far)
            if strategy == "sampling" and len(so_far) > 0 and temperature != 1:
                possible = distribution > 0
                scaled = np.zeros_like(distribution)
                scaled[possible] = distribution[possible] ** (1 / temperature)
                distribution = scaled / scaled.sum()
            return distribution, n

        n_given = 0 if controls["start"].value is None else 1
        return markov_frames(
            melody,
            values,
            shown_distribution,
            model.order,
            n_notes=len(melody),
            n_given=n_given,
            times_seen=getattr(model, "times_seen", None),
            verb="sampled" if strategy == "sampling" else "most probable:",
        )

    def build_comparison():
        model = models[controls["model"].value]
        selected = controls["strategy"].value
        melodies = {name: run(name) for name in STRATEGY_LABELS}

        fig, axes = plt.subplots(
            len(melodies), 1, figsize=(11, 7), sharex=True, sharey=True, dpi=80
        )
        rows = []
        for ax, (name, melody) in zip(axes, melodies.items()):
            color = "firebrick" if name == selected else "0.35"
            ax.step(
                # note t (counted from 1) goes from t - 0.5 to t + 0.5
                np.arange(len(melody) + 1) + 0.5,
                np.r_[values[melody], values[melody[-1]]],
                where="post",
                color=color,
                linewidth=3 if name == selected else 2,
            )
            bits = melody_bits(melody, model)
            label = STRATEGY_LABELS[name]
            if name == "beam search":
                label += f" (width {controls['beam_width'].value})"
            ax.set_title(f"{label}: {bits:.2f} bits per note", fontsize=10, color=color)
            copy = "" if longest_copy is None else f"<td>{longest_copy(melody)}</td>"
            notes = " ".join(note_name(v) for v in values[melody])
            rows.append(
                f"<tr><td><b>{label}</b></td><td>{bits:.3f}</td>"
                f"<td>{len(set(melody))}</td>{copy}"
                f"<td style='text-align:left'>{notes}</td></tr>"
            )
        ticks = axes[0].get_yticks()
        axes[0].set_yticks(
            [t for t in ticks if t == int(t)],
            [note_name(t) for t in ticks if t == int(t)],
        )
        steps = np.arange(1, controls["length"].value + 1)
        axes[-1].set_xticks(steps[:: max(1, len(steps) // 20)])
        axes[-1].set_xlabel("Time step")
        fig.tight_layout()
        image = _image(_png(fig))
        plt.close(fig)

        copy_header = "" if longest_copy is None else "<th>longest copy</th>"
        table = widgets.HTML(
            "<table style='border-spacing:8px 2px;border-collapse:separate'>"
            "<tr><th>Strategy</th><th>bits per note<br>(lower: more probable)</th>"
            f"<th>different notes</th>{copy_header}<th>melody</th></tr>"
            + "".join(rows)
            + "</table>"
        )
        children = [
            widgets.HTML(
                "<h4>Compare the strategies (same model, first note and length)</h4>"
            ),
            image,
            table,
        ]
        if play is not None:
            for name, melody in melodies.items():
                signal, sample_rate = play(melody)
                audio = widgets.Audio(
                    value=_wav(signal, sample_rate), format="wav", autoplay=False,
                    loop=False,
                )
                children.append(
                    widgets.HBox(
                        [
                            widgets.Label(
                                STRATEGY_LABELS[name], layout={"width": "190px"}
                            ),
                            audio,
                        ]
                    )
                )
        comparison_box.children = children

    def update(*_):
        strategy = controls["strategy"].value
        # only the settings that the strategy uses are active
        controls["temperature"].disabled = strategy != "sampling"
        controls["beam_width"].disabled = strategy != "beam search"
        state["draw"] = None
        player.playing = False
        try:
            figure, draw, n_frames = build_animation(strategy)
            state.update(figure=figure, draw=None, frames={})
            slider.value = 0
            player.max = slider.max = n_frames - 1
            state["draw"] = draw
            show_frame()
            build_comparison()
        except Exception as error:  # show the error in the widget
            animation_box.children = [
                widgets.HTML(f"<pre>{type(error).__name__}: {error}</pre>")
            ]
            comparison_box.children = []
            raise

    for control in controls.values():
        control.observe(update, names="value")
    slider.observe(show_frame, names="value")

    first_row = [controls[k] for k in ("strategy", "start", "length")]
    if len(models) > 1:
        first_row.insert(0, controls["model"])
    box = widgets.VBox(
        [
            widgets.HBox(first_row, layout={"flex_flow": "row wrap"}),
            widgets.HBox(
                [controls[k] for k in ("temperature", "beam_width", "seed")],
                layout={"flex_flow": "row wrap"},
            ),
            widgets.HBox([player, slider]),
            animation_box,
            comparison_box,
        ]
    )
    update()
    # for tests and for changing the settings from code
    box.controls, box.frame_slider = controls, slider
    return box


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
