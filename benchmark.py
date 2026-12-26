import os
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_references import DATASETS, DEFAULT_REFERENCES, dataset_folder, dataset_reference, reference_match
from branch_and_bound import BranchAndBoundSolver, DEFAULT_TIME_LIMIT
from greedy import GreedySolver
from mosaic_graph import WeightedGraph


SHAPE_LABELS = {"square": "Квадраты", "rectangle": "Прямоугольники"}
ALGORITHM_LABELS = {"greedy": "Жадный алгоритм", "branch_and_bound": "Метод ветвей и границ"}


def measure(solve, repeats):
    """Измеряет время нескольких запусков алгоритма.
    solve: функция запуска алгоритма.
    repeats: количество запусков.
    Return: Кортеж из последнего результата, времени и числа выполненных запусков.
    """
    times = []
    for _ in range(repeats):
        result = solve()
        times.append(result.elapsed)
        if result.status == "TIME_LIMIT":
            return result, result.elapsed, len(times)
    return result, median(times), len(times)


def plot_runtime(records, algorithm, shape, time_limit, output):
    """Строит и сохраняет график времени поиска.
    records: список результатов измерений.
    algorithm: название алгоритма.
    shape: тип фрагментов: square или rectangle.
    time_limit: ограничение времени в секундах или None.
    output: путь к папке графиков.
    """
    exact = algorithm == "branch_and_bound"
    scale = 1 if exact else 1000
    x = []
    y = []
    stopped = []
    for item in records:
        if item["status"] == "TIME_LIMIT":
            stopped.append(item["fragments"])
        else:
            x.append(item["fragments"])
            y.append(item["elapsed_seconds"] * scale)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", label="Оптимум доказан" if exact else "Жадный поиск")
    if exact:
        plt.yscale("log")
        if time_limit is not None:
            plt.axhline(time_limit, linestyle="--", label="Лимит времени")
            if stopped:
                plt.scatter(stopped, [time_limit] * len(stopped), marker="^", label="Поиск прерван")
        plt.legend()
    else:
        plt.ylim(bottom=0)

    plt.title(ALGORITHM_LABELS[algorithm] + " — " + SHAPE_LABELS[shape])
    plt.xlabel("Количество фрагментов")
    plt.ylabel("Время, с (лог. шкала)" if exact else "Время, мс")
    plt.xticks(sorted(set(x + stopped)))
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"{output}/{algorithm}_{shape}.png", dpi=180)
    plt.close()


def run_benchmark(fragments, references, time_limit):
    """Измеряет время и качество сборки основных наборов.
    fragments: путь к папке с наборами фрагментов.
    references: путь к папке эталонов или изображение-эталон.
    time_limit: лимит точного поиска в секундах.
    Return: Список словарей с результатами измерений.
    """
    records = []
    for shape in DATASETS:
        for rows, cols in DATASETS[shape]:
            count = rows * cols
            name = f"{count}_{shape}"
            graph = WeightedGraph().build(dataset_folder(fragments, shape, count), rows, cols)
            reference = dataset_reference(graph, name, references)

            greedy, elapsed, runs = measure(GreedySolver(graph).solve, 51)
            solver = BranchAndBoundSolver(graph)

            def solve_exact():
                """Запускает точный поиск с заданным лимитом времени.
                Return: Объект AssemblyResult с результатом точного поиска.
                """
                return solver.solve(time_limit)

            exact, exact_elapsed, exact_runs = measure(solve_exact, 1 if shape == "rectangle" else 3)
            results = [
                ("greedy", greedy, elapsed, runs),
                ("branch_and_bound", exact, exact_elapsed, exact_runs)
            ]
            for algorithm, result, elapsed, runs in results:
                match = None
                if result.board is not None:
                    match = reference_match(graph.assemble_image(result.board), reference)
                records.append({
                    "dataset": name, "shape": shape, "fragments": count,
                    "rows": rows, "cols": cols, "algorithm": algorithm,
                    "elapsed_seconds": elapsed, "runs": runs, "status": result.status,
                    "score": result.score, "reference_match": match,
                    "reference_coverage": 1.0 if match is not None else None,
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
    records = run_benchmark(fragments, references, time_limit)
    for shape in DATASETS:
        for algorithm in ALGORITHM_LABELS:
            series = [r for r in records if r["shape"] == shape and r["algorithm"] == algorithm]
            plot_runtime(series, algorithm, shape, time_limit, output)


if __name__ == "__main__":
    main()
