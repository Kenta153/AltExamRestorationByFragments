import os
from statistics import median
from math import floor, ceil, log10

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_references import (
    DATASETS, DEFAULT_REFERENCES, dataset_folder,
    dataset_reference, reference_match
)
from branch_and_bound import BranchAndBoundSolver, DEFAULT_TIME_LIMIT
from greedy import GreedySolver
from mosaic_graph import WeightedGraph


SHAPE_LABELS = {
    "square": "Квадраты",
    "rectangle": "Прямоугольники"
}

ALGORITHM_LABELS = {
    "greedy": "Жадный алгоритм",
    "branch_and_bound": "Метод ветвей и границ"
}


def measure(solve, repeats):
    """Измеряет время нескольких запусков алгоритма."""
    times = []

    for _ in range(repeats):
        result = solve()
        times.append(result.elapsed)

        if result.status == "TIME_LIMIT":
            return result, result.elapsed, len(times)

    return result, median(times), len(times)


def plot_runtime(records, shape, time_limit, output, common_records=None):
    """Строит общий график времени двух алгоритмов."""

    if common_records is None:
        common_records = records

    counts = sorted(set(item["fragments"] for item in records))

    times = [
        item["elapsed_seconds"]
        for item in common_records
        if item["elapsed_seconds"] > 0
    ]

    has_timeout = any(
        item["status"] == "TIME_LIMIT"
        for item in common_records
    )

    if has_timeout and time_limit:
        times.append(time_limit)

    if not counts or not times:
        return

    y_min = 10 ** floor(log10(min(times) * 0.8))
    y_max = 10 ** ceil(log10(max(times) * 1.2))

    fig, ax = plt.subplots(figsize=(8, 5))

    styles = {
        "greedy": ("tab:blue", "o", "-"),
        "branch_and_bound": ("tab:orange", "s", "-")
    }

    for algorithm in ALGORITHM_LABELS:
        color, marker, linestyle = styles[algorithm]

        series = sorted(
            [
                item for item in records
                if item["algorithm"] == algorithm
                and item["status"] != "TIME_LIMIT"
            ],
            key=lambda item: item["fragments"]
        )

        ax.plot(
            [item["fragments"] for item in series],
            [item["elapsed_seconds"] for item in series],
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=ALGORITHM_LABELS[algorithm]
        )

        stopped = [
            item for item in records
            if item["algorithm"] == algorithm
            and item["status"] == "TIME_LIMIT"
        ]

        if stopped:
            ax.scatter(
                [item["fragments"] for item in stopped],
                [item["elapsed_seconds"] for item in stopped],
                marker="^",
                color=color,
                label="Поиск прерван",
                zorder=3
            )

    if has_timeout and time_limit:
        ax.axhline(
            time_limit,
            color="gray",
            linestyle=":",
            label="Лимит времени"
        )

    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)

    ax.set_xlim(min(counts) - 0.3, max(counts) + 0.3)
    ax.set_xticks(counts)

    ax.set_title(SHAPE_LABELS[shape])
    ax.set_xlabel("Количество фрагментов")
    ax.set_ylabel("Время, с (лог. шкала)")

    ax.grid(alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(f"{output}/runtime_{shape}.png", dpi=180)
    plt.close(fig)


def run_benchmark(fragments, references, time_limit):
    """Измеряет время и качество сборки основных наборов."""

    records = []

    for shape in DATASETS:
        for rows, cols in DATASETS[shape]:
            count = rows * cols
            name = f"{count}_{shape}"

            graph = WeightedGraph().build(
                dataset_folder(fragments, shape, count),
                rows,
                cols
            )

            reference = dataset_reference(graph, name, references)

            greedy, elapsed, runs = measure(
                GreedySolver(graph).solve, 5
            )

            solver = BranchAndBoundSolver(graph)

            def solve_exact():
                return solver.solve(time_limit)

            exact, exact_elapsed, exact_runs = measure(
                solve_exact, 5
            )

            results = [
                ("greedy", greedy, elapsed, runs),
                (
                    "branch_and_bound",
                    exact,
                    exact_elapsed,
                    exact_runs
                )
            ]

            for algorithm, result, elapsed, runs in results:
                match = None

                if result.board is not None:
                    match = reference_match(
                        graph.assemble_image(result.board),
                        reference
                    )

                records.append({
                    "dataset": name,
                    "shape": shape,
                    "fragments": count,
                    "rows": rows,
                    "cols": cols,
                    "algorithm": algorithm,
                    "elapsed_seconds": elapsed,
                    "runs": runs,
                    "status": result.status,
                    "score": result.score,
                    "reference_match": match,
                    "reference_coverage": (
                        1.0 if match is not None else None
                    ),
                    "checked": result.stats.get("checked"),
                    "visited": result.stats.get("visited"),
                    "pruned": result.stats.get("pruned")
                })

                print(name, algorithm, elapsed, result.status)

    return records


def main():
    """Запускает измерение времени и сохраняет графики."""

    fragments = "./pieces"
    references = DEFAULT_REFERENCES
    output = "./benchmark_results"
    time_limit = DEFAULT_TIME_LIMIT

    os.makedirs(output, exist_ok=True)

    records = run_benchmark(
        fragments, references, time_limit
    )

    for shape in DATASETS:
        series = [
            record for record in records
            if record["shape"] == shape
        ]

        plot_runtime(
            series,
            shape,
            time_limit,
            output,
            records
        )


if __name__ == "__main__":
    main()