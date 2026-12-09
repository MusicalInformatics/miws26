"""
Interactive view of how the selection strategies of the notebook on genetic
algorithms choose the parents, one after the other.
"""

import io

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets

CHOSEN = "firebrick"
CONTESTANT = "#eb6834"


def _png(figure, dpi=80) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def _draw_wheel(ax, probabilities, fitness, order, chosen):
    """
    A roulette wheel with one sector for each individual (from the least to the
    most fit, darker means fitter) and a pointer to the chosen one.
    """
    low, high = fitness.min(), fitness.max()
    shades = 0.2 + 0.7 * (fitness - low) / (high - low if high > low else 1)
    colors = [plt.cm.Blues(shades[i]) for i in order]
    if chosen is not None:
        colors[int(np.flatnonzero(order == chosen)[0])] = CHOSEN
    wedges, _ = ax.pie(
        probabilities[order],
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(edgecolor="white", linewidth=0.5),
    )
    if chosen is not None:
        wedge = wedges[int(np.flatnonzero(order == chosen)[0])]
        angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        direction = np.array([np.cos(angle), np.sin(angle)])
        ax.annotate(
            "",
            xy=1.02 * direction,
            xytext=1.3 * direction,
            arrowprops=dict(arrowstyle="-|>", color="black", linewidth=2),
        )
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)


def _draw_tournament(ax, population, fitness, curve, contestants, chosen):
    """The population on the fitness function, with the contestants and winner"""
    ax.plot(curve[0], curve[1], color="0.8", zorder=1)
    ax.scatter(population, fitness, color="0.55", s=18, zorder=2)
    if contestants is not None:
        ax.scatter(
            population[contestants],
            fitness[contestants],
            s=110,
            facecolor="none",
            edgecolor=CONTESTANT,
            linewidth=2,
            zorder=3,
        )
        ax.scatter(
            population[chosen],
            fitness[chosen],
            marker="*",
            s=260,
            color=CHOSEN,
            zorder=4,
        )
    ax.set_xlabel("$x$")
    ax.set_ylabel("Fitness")


def selection_explorer(
    strategies: dict,
    probabilities: dict,
    fitness_function,
    bounds=(-14, 14),
    population_size: int = 20,
    tournament_size: int = 3,
):
    """
    Interactive comparison of selection strategies.

    Parameters
    ----------
    strategies : dict
        Names and selection functions, called as
        f(population, fitness, rng=..., history=...). They are shown in this
        order. The one called "tournament" also takes `tournament_size` and
        `replacement`; the others are shown as wheels. Known names: "roulette",
        "roulette_softmax", "tournament" and "rank".
    probabilities : dict
        For the same names, a function of the fitness (and, for the tournament,
        the tournament size) that returns the probability of each individual.
    fitness_function : callable
        Fitness of an array of individuals.
    bounds : tuple
        The individuals are drawn uniformly between these values.
    population_size : int
        Size of the population at the start.
    tournament_size : int
        Size of the tournaments at the start.

    Returns
    -------
    ipywidgets.VBox
    """
    style = {"description_width": "initial"}
    controls = {
        "population_size": widgets.IntSlider(
            value=population_size, min=6, max=60, step=2,
            description="Population size", style=style, continuous_update=False,
        ),
        "tournament_size": widgets.IntSlider(
            value=tournament_size, min=1, max=10, description="Tournament size",
            style=style, continuous_update=False,
        ),
        "replacement": widgets.Checkbox(
            value=True, description="Tournament: same parent twice in a pair",
            style=style, indent=False,
        ),
        "seed": widgets.BoundedIntText(
            value=0, min=0, max=100000, description="Random seed", style=style
        ),
    }
    player = widgets.Play(value=0, min=0, max=population_size, interval=700)
    slider = widgets.IntSlider(
        value=0, min=0, max=population_size, description="Parents selected",
        style=style,
    )
    # the play button moves the slider (in the browser)
    widgets.jslink((player, "value"), (slider, "value"))
    image = widgets.Image(format="png", layout={"max_width": "100%"})
    state = {}

    names = list(strategies)
    titles = {
        "roulette": "Roulette wheel (fitness / total)",
        "roulette_softmax": "Roulette wheel (softmax)",
        "tournament": "Double tournament",
        "rank": "Rank",
    }

    def simulate():
        size = controls["population_size"].value
        k = min(controls["tournament_size"].value, size - 1)
        rng = np.random.RandomState(controls["seed"].value)
        population = rng.uniform(bounds[0], bounds[1], size)
        fitness = fitness_function(population)
        histories, expected = {}, {}
        for offset, name in enumerate(names, start=1):
            history = []
            extra = {}
            if name == "tournament":
                extra = dict(
                    tournament_size=k, replacement=controls["replacement"].value
                )
            strategies[name](
                population,
                fitness,
                # each strategy gets its own random numbers
                rng=np.random.RandomState(1000 * offset + controls["seed"].value),
                history=history,
                **extra,
            )
            histories[name] = history
            if name == "tournament":
                expected[name] = probabilities[name](fitness, k)
            else:
                expected[name] = probabilities[name](fitness)
        x = np.linspace(bounds[0], bounds[1], 400)
        state.update(
            population=population,
            fitness=fitness,
            order=np.argsort(fitness, kind="stable"),
            curve=(x, fitness_function(x)),
            histories=histories,
            expected=expected,
            frames={},
        )

    def render(step):
        population, fitness = state["population"], state["fitness"]
        order = state["order"]
        fig, axes = plt.subplots(
            2, len(names), figsize=(4.2 * len(names), 7.2), dpi=80,
            gridspec_kw={"height_ratios": [1.4, 1]},
        )
        # the highest count of the whole run, so that the axes do not jump
        top = 1.0
        for name in names:
            indices = [draw["index"] for draw in state["histories"][name]]
            top = max(
                top,
                np.bincount(indices).max(),
                state["expected"][name].max() * len(indices),
            )
        for column, name in enumerate(names):
            history = state["histories"][name]
            current = history[step - 1] if step > 0 else None
            chosen = None if current is None else current["index"]
            ax = axes[0, column]
            if name == "tournament":
                contestants = None if current is None else current["contestants"]
                _draw_tournament(
                    ax, population, fitness, state["curve"], contestants, chosen
                )
            else:
                _draw_wheel(ax, state["expected"][name], fitness, order, chosen)
            title = titles[name]
            if chosen is not None:
                title += (
                    f"\nparent {step}: x = {population[chosen]:.2f}, "
                    f"fitness {fitness[chosen]:.3f}"
                )
            else:
                title += "\n"
            ax.set_title(title, fontsize=11)

            ax = axes[1, column]
            counts = np.bincount(
                [draw["index"] for draw in history[:step]], minlength=len(population)
            )
            positions = np.arange(len(population))
            colors = [CHOSEN if i == chosen else "#2a78d6" for i in order]
            ax.bar(positions, counts[order], color=colors)
            ax.plot(
                positions,
                state["expected"][name][order] * step,
                color="black",
                linewidth=1.5,
                label="expected",
            )
            ax.set_ylim(0, top * 1.1)
            ax.set_xlabel("Individuals, from least to most fit")
            ax.set_title(
                f"{np.count_nonzero(counts)} different parents", fontsize=10
            )
        axes[1, 0].set_ylabel("Times selected")
        axes[1, 0].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        data = _png(fig)
        plt.close(fig)
        return data

    def show_frame(*_):
        step = slider.value
        if step not in state["frames"]:
            state["frames"][step] = render(step)
        image.value = state["frames"][step]

    def update(*_):
        player.playing = False
        simulate()
        size = controls["population_size"].value
        slider.value = 0
        slider.max = player.max = size
        show_frame()

    for control in controls.values():
        control.observe(update, names="value")
    slider.observe(show_frame, names="value")

    box = widgets.VBox(
        [
            widgets.HBox(
                [controls["population_size"], controls["tournament_size"]],
                layout={"flex_flow": "row wrap"},
            ),
            widgets.HBox(
                [controls["replacement"], controls["seed"]],
                layout={"flex_flow": "row wrap"},
            ),
            widgets.HBox([player, slider]),
            image,
        ]
    )
    update()
    # for tests and for changing the settings from code
    box.controls, box.step_slider, box.state = controls, slider, state
    return box
