import os
from random import Random
from statistics import median

from PIL import Image

from benchmark import measure, plot_runtime
from benchmark_references import SOURCE_IMAGE, read_rgb, grid_size
from branch_and_bound import BranchAndBoundSolver, DEFAULT_TIME_LIMIT
from greedy import GreedySolver
from mosaic_graph import WeightedGraph


CROP_NAMES = ["upper_left", "center", "lower_right"]


def make_dataset(image, count, crop_index, output, tile_size):
    """Создаёт перемешанные фрагменты, эталон и граф.
    image: исходное изображение Pillow.
    count: количество фрагментов.
    crop_index: номер области вырезки: 0, 1 или 2.
    output: путь к папке исследования.
    tile_size: кортеж ширины и высоты фрагмента в пикселях.
    Return: Кортеж из названия набора и объекта WeightedGraph.
    """
    rows, cols = grid_size(count)
    tile_width, tile_height = tile_size
    width = cols * tile_width
    height = rows * tile_height
    if width > image.width or height > image.height:
        raise ValueError("Исходное изображение слишком маленькое.")

    x = (image.width - width) * crop_index // 2
    y = (image.height - height) * crop_index // 2
    reference = image.crop((x, y, x + width, y + height))

    name = f"{count:02d}_{CROP_NAMES[crop_index]}"
    folder = f"{output}/pieces/{name}"
    os.makedirs(folder, exist_ok=True)
    os.makedirs(f"{output}/references", exist_ok=True)
    reference.save(f"{output}/references/{name}.png")

    random = Random(2026 + 10 * count + crop_index)
    positions = list(range(count))
    random.shuffle(positions)
    angles = [0, 90, 180, 270] if tile_width == tile_height else [0, 180]

    for index, pos in enumerate(positions, 1):
        x = pos % cols * tile_width
        y = pos // cols * tile_height
        tile = reference.crop((x, y, x + tile_width, y + tile_height))
        tile = tile.rotate(-random.choice(angles), expand=True)
        tile.save(f"{folder}/piece_{index:02d}.png")

    return name, WeightedGraph().build(folder, rows, cols, tile_width, tile_height)


def make_record(name, graph, crop, algorithm, result, elapsed, runs):
    """Формирует данные одного выполнения алгоритма.
    name: название набора.
    graph: объект WeightedGraph.
    crop: название области вырезки.
    algorithm: название алгоритма.
    result: объект AssemblyResult.
    elapsed: измеренное время в секундах.
    runs: число запусков.
    Return: Словарь с результатами измерения.
    """
    directions = 0
    if graph.rows > 1:
        directions += 1
    if graph.cols > 1:
        directions += 1

    return {
        "dataset": name, "fragments": graph.n, "crop": crop,
        "rows": graph.rows, "cols": graph.cols,
        "orientations": len(graph.states) // graph.n,
        "algorithm": algorithm, "elapsed_seconds": elapsed,
        "runs": runs, "status": result.status, "score": result.score,
        "pair_checks": directions * len(graph.states) ** 2 if algorithm == "greedy" else None,
        "placement_checks": result.stats.get("checked"),
        "visited": result.stats.get("visited"), "pruned": result.stats.get("pruned")
    }


def run_benchmark(image, output, time_limit, tile_size, max_count, max_exact_count):
    """Создаёт наборы разного размера и измеряет время сборки.
    image: исходное изображение Pillow.
    output: путь к папке исследования.
    time_limit: лимит точного поиска в секундах.
    tile_size: кортеж ширины и высоты фрагмента.
    max_count: максимальное число фрагментов.
    max_exact_count: максимальное число фрагментов для точного поиска.
    Return: Список словарей с результатами измерений.
    """
    records = []
    crop_indices = range(len(CROP_NAMES)) if tile_size[0] == tile_size[1] else [1]
    min_count = 3 if tile_size[0] == tile_size[1] else 1
    for count in range(min_count, max_count + 1):
        for crop_index in crop_indices:
            crop = CROP_NAMES[crop_index]
            name, graph = make_dataset(image, count, crop_index, output, tile_size)
            greedy, elapsed, runs = measure(GreedySolver(graph).solve, 51)
            records.append(make_record(name, graph, crop, "greedy", greedy, elapsed, runs))
            print(name, "жадный:", elapsed, "с", flush=True)

            if count <= max_exact_count:
                exact = BranchAndBoundSolver(graph).solve(time_limit)
                records.append(make_record(name, graph, crop, "branch_and_bound",
                                           exact, exact.elapsed, 1))
                print(name, "ветви и границы:", exact.elapsed, exact.status, flush=True)

    return records


def plot_results(records, shape, output, time_limit):
    """Строит графики медианного времени по размерам наборов.
    records: список результатов измерений.
    shape: тип фрагментов.
    output: путь к папке исследования.
    time_limit: ограничение времени точного поиска в секундах.
    """
    folder = f"{output}/runtime_charts"
    os.makedirs(folder, exist_ok=True)
    for algorithm, status in [("greedy", "HEURISTIC"), ("branch_and_bound", "OPTIMAL")]:
        times = {}
        stopped = set()
        for record in records:
            if record["algorithm"] == algorithm and record["status"] == "TIME_LIMIT":
                stopped.add(record["fragments"])
            if record["algorithm"] == algorithm and record["status"] == status:
                count = record["fragments"]
                if count not in times:
                    times[count] = []
                times[count].append(record["elapsed_seconds"])

        series = []
        for count in sorted(times):
            series.append({"fragments": count, "elapsed_seconds": median(times[count]), "status": status})
        for count in sorted(stopped):
            series.append({"fragments": count, "elapsed_seconds": time_limit, "status": "TIME_LIMIT"})
        plot_runtime(series, algorithm, shape, time_limit, folder)


def main():
    """Запускает исследование времени для выбранного типа фрагментов."""
    shape = "rectangle"
    image_path = SOURCE_IMAGE
    time_limit = DEFAULT_TIME_LIMIT

    if shape == "square":
        output = "./square_scaling_study"
        size = (32, 32)
        max_count = 9
    elif shape == "rectangle":
        output = "./rectangle_scaling_study"
        size = (26, 17)
        max_count = 10
    else:
        raise ValueError("Неизвестный тип фрагментов.")

    os.makedirs(output, exist_ok=True)
    image = read_rgb(image_path)
    records = run_benchmark(image, output, time_limit, size, max_count, max_count)
    plot_results(records, shape, output, time_limit)


if __name__ == "__main__":
    main()
