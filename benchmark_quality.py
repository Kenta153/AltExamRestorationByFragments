import os
from math import isfinite

from benchmark import ALGORITHM_LABELS, SHAPE_LABELS, plt
from benchmark_references import (
    DATASETS, DEFAULT_REFERENCES, dataset_folder, build_reference_board, dataset_reference,
    reference_match,
)
from branch_and_bound import BranchAndBoundSolver, DEFAULT_TIME_LIMIT
from greedy import GreedySolver
from mosaic_graph import WeightedGraph


def reference_orientations(graph, board):
    """Получает допустимые общие повороты эталонной раскладки.
    graph: объект WeightedGraph.
    board: список номеров вершин эталонной раскладки.
    Return: Список эталонных раскладок с учётом допустимых поворотов.
    """
    by_angle = {}
    for index, state in enumerate(graph.states):
        by_angle[(state.fragment_id, state.angle)] = index

    if graph.width == graph.height and graph.rows == graph.cols:
        step = 90
        old_positions = []
        for row in range(graph.rows):
            for col in range(graph.cols):
                old_positions.append((graph.rows - 1 - col) * graph.cols + row)
    else:
        step = 180
        old_positions = list(reversed(range(graph.n)))

    targets = [board]
    for angle in range(step, 360, step):
        rotated = []
        for pos in old_positions:
            state = graph.states[board[pos]]
            new_angle = (state.angle + step) % 360
            rotated.append(by_angle[(state.fragment_id, new_angle)])
        board = rotated
        targets.append(board)
    return targets


def board_accuracy(graph, board, targets):
    """Вычисляет точность позиций и стыков относительно эталона.
    graph: объект WeightedGraph.
    board: список номеров вершин восстановленной раскладки.
    targets: список допустимых эталонных раскладок.
    Return: Кортеж из доли правильных позиций и доли правильных стыков.
    """
    actual_seams = set()
    for a, b, direction in graph.edges:
        actual_seams.add((board[a], board[b], direction))

    best_positions = 0
    best_seams = 0
    for target in targets:
        positions = 0
        seams = 0
        for pos in range(graph.n):
            if board[pos] == target[pos]:
                positions += 1
        for a, b, direction in graph.edges:
            if (target[a], target[b], direction) in actual_seams:
                seams += 1

        best_positions = max(best_positions, positions)
        best_seams = max(best_seams, seams)

    seam_accuracy = best_seams / len(graph.edges) if graph.edges else None
    return best_positions / graph.n, seam_accuracy


def solve_dataset(graph, count, time_limit, track_history):
    """Запускает оба алгоритма и записывает ход сборки.
    graph: объект WeightedGraph.
    count: количество физических фрагментов.
    time_limit: лимит точного поиска в секундах.
    track_history: нужно ли записывать историю изменения веса.
    Return: Список кортежей с названием алгоритма, результатом и историей веса.
    """
    greedy_steps = [(0.0, 0, 0)]
    exact_steps = []

    def greedy_step(elapsed, placed, score):
        """Добавляет шаг жадной сборки в историю.
        elapsed: прошедшее время в секундах.
        placed: количество размещённых фрагментов.
        score: текущий суммарный вес стыков.
        """
        greedy_steps.append((elapsed, placed, score))

    def exact_step(elapsed, score):
        """Записывает улучшение результата точного поиска.
        elapsed: прошедшее время в секундах.
        score: вес новой лучшей полной раскладки.
        """
        exact_steps.append((elapsed, count, score))

    greedy = GreedySolver(graph).solve(on_step=greedy_step if track_history else None)
    exact = BranchAndBoundSolver(graph).solve(time_limit, on_improvement=exact_step if track_history else None)

    return [
        ("greedy", greedy, greedy_steps),
        ("branch_and_bound", exact, exact_steps)
    ]


def accuracy_record(graph, reference, targets, reference_score, name, shape,
                    algorithm, result, optimum):
    """Формирует показатели точности одного результата сборки.
    graph: объект WeightedGraph.
    reference: эталонное изображение Pillow.
    targets: список допустимых эталонных раскладок.
    reference_score: вес эталонной раскладки.
    name: название набора фрагментов.
    shape: тип фрагментов.
    algorithm: название алгоритма.
    result: объект AssemblyResult.
    optimum: доказанный оптимальный вес или None.
    Return: Словарь с показателями точности.
    """
    pixels = None
    positions = None
    seams = None
    fraction = None
    if result.board is not None:
        assembly = graph.assemble_image(result.board)
        pixels = reference_match(assembly, reference)
        positions, seams = board_accuracy(graph, result.board, targets)
        if optimum is not None and optimum != 0:
            fraction = result.score / optimum

    return {
        "dataset": name, "shape": shape, "fragments": graph.n,
        "algorithm": algorithm, "status": result.status,
        "score": result.score, "reference_score": reference_score,
        "pixel_accuracy": pixels, "pixel_coverage": 1.0 if pixels is not None else None,
        "position_accuracy": positions, "seam_accuracy": seams,
        "score_ratio_to_optimum": fraction
    }


def history_records(name, shape, count, algorithm, result, steps, reference_score):
    """Формирует данные об изменении веса при сборке.
    name: название набора фрагментов.
    shape: тип фрагментов.
    count: число фрагментов.
    algorithm: название алгоритма.
    result: объект AssemblyResult.
    steps: список шагов в виде кортежей (время, число фрагментов, вес).
    reference_score: вес эталонной раскладки.
    Return: Список словарей с данными о ходе сборки.
    """
    records = []
    if result.board is not None:
        steps.append((result.elapsed, count, result.score))

    for i, (elapsed, placed, score) in enumerate(steps):
        if i == len(steps) - 1:
            event = result.status
        elif algorithm == "greedy":
            event = "PLACEMENT"
        else:
            event = "IMPROVEMENT"

        records.append({
            "dataset": name, "shape": shape, "fragments": count,
            "algorithm": algorithm, "elapsed_seconds": elapsed,
            "placed": placed, "score": score,
            "score_ratio_to_reference": score / reference_score if reference_score else 0,
            "event": event
        })
    return records


def run_quality(fragments, reference_source, time_limit):
    """Проверяет качество обоих алгоритмов на основных наборах.
    fragments: путь к папке с наборами фрагментов.
    reference_source: папка эталонов или общее изображение Pillow.
    time_limit: лимит точного поиска в секундах.
    Return: Кортеж из списков показателей точности и истории изменения веса.
    """
    accuracy = []
    convergence = []

    for shape, grids in DATASETS.items():
        for rows, cols in grids:
            count = rows * cols
            name = f"{count}_{shape}"
            graph = WeightedGraph().build(dataset_folder(fragments, shape, count), rows, cols)
            reference = dataset_reference(graph, name, reference_source)
            board = build_reference_board(graph, reference)
            reference_score = graph.score(board)
            targets = reference_orientations(graph, board)
            track_history = count == max(r * c for r, c in grids)
            results = solve_dataset(graph, count, time_limit, track_history)

            exact = results[1][1]
            optimum = exact.score if exact.optimal else None
            for algorithm, result, steps in results:
                record = accuracy_record(graph, reference, targets, reference_score,
                                         name, shape, algorithm, result, optimum)
                accuracy.append(record)
                if track_history:
                    history = history_records(name, shape, count, algorithm, result, steps, reference_score)
                    convergence.extend(history)

            print(name, exact.status, exact.elapsed, flush=True)

    return accuracy, convergence


def plot_accuracy(accuracy, output):
    """Строит и сохраняет график точности сборки.
    accuracy: список словарей с показателями точности.
    output: путь к папке графиков.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    metrics = ["pixel_accuracy", "seam_accuracy"]
    labels = ["Совпавшие пиксели, %", "Правильные стыки, %"]

    for col, shape in enumerate(DATASETS):
        counts = [rows * cols for rows, cols in DATASETS[shape]]
        for row, metric in enumerate(metrics):
            ax = axes[row][col]
            for i, algorithm in enumerate(ALGORITHM_LABELS):
                series = [r for r in accuracy if r["shape"] == shape and r["algorithm"] == algorithm]
                positions = [j + (i - 0.5) * 0.4 for j in range(len(counts))]
                values = []
                for item in series:
                    value = item[metric]
                    values.append(100 * value if value is not None else float("nan"))
                bars = ax.bar(positions, values, width=0.4, label=ALGORITHM_LABELS[algorithm])
                for bar, item in zip(bars, series):
                    if item["status"] == "TIME_LIMIT":
                        bar.set_hatch("//")
                ax.bar_label(bars, fmt="%.0f", fontsize=7)

            ax.set_title(SHAPE_LABELS[shape])
            ax.set_ylabel(labels[row])
            ax.set_xticks(range(len(counts)), counts)
            ax.set_ylim(0, 110)
            ax.grid(axis="y")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(f"{output}/accuracy.png", dpi=180)
    plt.close(fig)


def plot_convergence(convergence, algorithm, output):
    """Строит и сохраняет график изменения веса раскладки.
    convergence: список словарей с историей изменения веса.
    algorithm: название алгоритма.
    output: путь к папке графиков.
    """
    exact = algorithm == "branch_and_bound"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, shape in zip(axes, DATASETS):
        count = max(rows * cols for rows, cols in DATASETS[shape])
        points = [r for r in convergence if r["shape"] == shape
                  and r["algorithm"] == algorithm and r["fragments"] == count]
        if not points:
            continue

        if exact:
            x = [r["elapsed_seconds"] for r in points]
        else:
            x = [r["placed"] for r in points]
        y = [100 * r["score_ratio_to_reference"] for r in points]
        line, = ax.step(x, y, where="post")
        if exact:
            if points[-1]["event"] == "TIME_LIMIT":
                ax.scatter(x[-1], y[-1], marker="^", color=line.get_color(),
                           label="Поиск прерван")
                ax.legend()
            else:
                ax.scatter(x[-1], y[-1], color=line.get_color())

        ax.axhline(100, linestyle="--", color="gray")
        title = "квадратов" if shape == "square" else "прямоугольников"
        ax.set_title(f"{count} {title}")
        ax.set_ylabel("Вес относительно эталона, %")
        if exact:
            ax.set_xscale("log")
            ax.set_xlabel("Время поиска, с (лог. шкала)")
        else:
            ax.set_xlabel("Уложено фрагментов")
            ax.set_xticks(range(count + 1))
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(ALGORITHM_LABELS[algorithm])
    fig.tight_layout()
    fig.savefig(f"{output}/convergence_{algorithm}.png", dpi=180)
    plt.close(fig)


def main():
    """Запускает исследование точности и сохраняет графики."""
    fragments = "./pieces"
    references = DEFAULT_REFERENCES
    output = "./benchmark_results/quality"
    time_limit = DEFAULT_TIME_LIMIT

    if not isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Лимит времени должен быть положительным числом.")

    accuracy, convergence = run_quality(fragments, references, time_limit)
    os.makedirs(output, exist_ok=True)
    plot_accuracy(accuracy, output)
    for algorithm in ALGORITHM_LABELS:
        plot_convergence(convergence, algorithm, output)
    print(f"Графики сохранены в {output}")


if __name__ == "__main__":
    main()
