import os
from math import isqrt
from PIL import Image, ImageChops

from mosaic_graph import WeightedGraph


def grid_size(count):
    """Подбирает размеры сетки для заданного числа фрагментов.
    count: количество фрагментов.
    Return: Кортеж из количества строк и столбцов.
    """
    rows = isqrt(count)
    while count % rows != 0:
        rows -= 1
    return rows, count // rows


DATASETS = {
    "square": ((1, 3), (2, 3), (3, 3)),
    "rectangle": tuple(grid_size(count) for count in range(2, 11, 2)),
}
SOURCE_IMAGE = "./references/source_image.png"
DEFAULT_REFERENCES = "./references/datasets"


def read_rgb(path):
    """Открывает изображение и переводит его в RGB.
    path: путь к файлу изображения.
    Return: Объект Image с изображением в формате RGB.
    """
    with Image.open(path) as source:
        return source.convert("RGB")


def dataset_folder(fragments, shape, count):
    """Получает путь к набору фрагментов.
    fragments: папка основных наборов.
    shape: тип фрагментов.
    count: количество фрагментов.
    Return: Путь к папке набора.
    """
    return f"{fragments}/{count}_{shape}"


def build_reference_board(graph, reference):
    """Находит правильные позиции и углы по эталонному изображению.
    graph: объект WeightedGraph.
    reference: эталонное изображение Pillow.
    Return: Список номеров вершин правильной раскладки.
    """
    w, h = graph.width, graph.height
    offset_x = (reference.width - graph.cols * w + 1) // 2
    offset_y = (reference.height - graph.rows * h + 1) // 2
    tiles = []
    for state in graph.states:
        fragment = graph.fragments[state.fragment_id]
        tiles.append(fragment.get_image(state.angle))

    board = []
    for pos in range(graph.n):
        x = offset_x + (pos % graph.cols) * w
        y = offset_y + (pos // graph.cols) * h
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + w, reference.width), min(y + h, reference.height)
        if right <= left or bottom <= top:
            raise ValueError(f"Эталон не покрывает ячейку {pos + 1}.")
        expected = reference.crop((left, top, right, bottom))
        local_box = (left - x, top - y, right - x, bottom - y)
        matches = []
        for index, tile in enumerate(tiles):
            difference = ImageChops.difference(tile.crop(local_box), expected)
            if difference.getbbox() is None:
                matches.append(index)
        if len(matches) != 1:
            raise ValueError(f"В эталоне для ячейки {pos + 1} найдено совпадений: {len(matches)}.")
        board.append(matches[0])

    graph.score(board)
    return board


def dataset_reference(graph, dataset, source):
    """Получает эталон для выбранного набора.
    graph: объект WeightedGraph.
    dataset: название набора фрагментов.
    source: путь к папке эталонов или общее изображение Pillow.
    Return: Эталонное изображение Pillow.
    """
    if isinstance(source, Image.Image):

        return graph.assemble_image(build_reference_board(graph, source))
    path = f"{source}/{dataset}.png"
    reference = read_rgb(path)
    if reference.size != (graph.cols * graph.width, graph.rows * graph.height):
        raise ValueError(f"Размер эталона {path} не совпадает с размером сборки.")
    return reference


def reference_match(assembly, reference):
    """Сравнивает пиксели сборки и эталона с учётом общих поворотов.
    assembly: собранное изображение Pillow.
    reference: эталонное изображение Pillow.
    Return: Максимальную долю совпавших RGB-пикселей от 0 до 1.
    """
    if assembly.size != reference.size:
        raise ValueError("Размеры эталона и сборки должны совпадать.")

    angles = [0, 180]
    if assembly.width == assembly.height:
        angles = [0, 90, 180, 270]

    matching_pixels = 0
    for angle in angles:
        rotated = assembly.rotate(angle, expand=True)
        red, green, blue = ImageChops.difference(rotated, reference).split()
        largest_difference = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        matching_pixels = max(matching_pixels, largest_difference.histogram()[0])

    return matching_pixels / (assembly.width * assembly.height)


def main():
    """Создаёт эталонные изображения для основных наборов."""
    fragments = "./pieces"
    reference = "./original.png"
    output = DEFAULT_REFERENCES

    anchor = read_rgb(reference)
    os.makedirs(output, exist_ok=True)
    for shape, grids in DATASETS.items():
        for rows, cols in grids:
            dataset = f"{rows * cols}_{shape}"
            graph = WeightedGraph().build(dataset_folder(fragments, shape, rows * cols), rows, cols)
            width = cols * graph.width
            height = rows * graph.height
            x = (anchor.width - width) // 2
            y = (anchor.height - height) // 2
            reference = anchor.crop((x, y, x + width, y + height))
            board = build_reference_board(graph, reference)
            graph.render(board, f"{output}/{dataset}.png")
            print(f"{dataset:13s}  {graph.cols * graph.width} x {graph.rows * graph.height}")


if __name__ == "__main__":
    main()
