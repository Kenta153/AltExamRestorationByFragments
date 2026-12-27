import json
import os
from time import perf_counter

from PIL import Image


class Fragment:
    def __init__(self, fragment_id, path):
        """Создаёт объект фрагмента изображения.
        self: объект Fragment.
        fragment_id: целочисленный номер фрагмента.
        path: путь к файлу изображения.
        """
        self.id = fragment_id
        self.path = path
        self.width = 0
        self.height = 0
        self.borders = None
        self.inner_borders = None

    def read_borders(self):
        """Считывает внешние и внутренние ряды пикселей.
        self: объект Fragment.
        """
        with Image.open(self.path) as source:
            image = source.convert("RGB")
            self.width, self.height = image.size
            pixels = image.load()

            self.borders = [
                [pixels[x, 0] for x in range(self.width)],
                [pixels[self.width - 1, y] for y in range(self.height)],
                [pixels[x, self.height - 1] for x in range(self.width)],
                [pixels[0, y] for y in range(self.height)]
            ]
            self.inner_borders = [
                [pixels[x, min(1, self.height - 1)] for x in range(self.width)],
                [pixels[max(0, self.width - 2), y] for y in range(self.height)],
                [pixels[x, max(0, self.height - 2)] for x in range(self.width)],
                [pixels[min(1, self.width - 1), y] for y in range(self.height)]
            ]

    def get_image(self, angle):
        """Открывает фрагмент и поворачивает его.
        self: объект Fragment.
        angle: угол поворота по часовой стрелке в градусах.
        Return: Повёрнутое RGB-изображение Pillow.
        """
        with Image.open(self.path) as source:
            image = source.convert("RGB")
        return image.rotate(-angle, expand=True)


class State:
    def __init__(self, fragment_id, angle):
        """Создаёт вершину графа с заданной ориентацией.
        self: объект State.
        fragment_id: номер физического фрагмента.
        angle: угол поворота в градусах.
        """
        self.fragment_id = fragment_id
        self.angle = angle


class AssemblyResult:
    def __init__(self, board, score, elapsed, optimal, status, stats):
        """Сохраняет результат работы алгоритма.
        self: объект AssemblyResult.
        board: список номеров вершин раскладки или None.
        score: суммарный вес раскладки или None.
        elapsed: время поиска в секундах.
        optimal: признак доказанного оптимума.
        status: строка со статусом поиска.
        stats: словарь со статистикой алгоритма.
        """
        self.board = board
        self.score = score
        self.elapsed = elapsed
        self.optimal = optimal
        self.status = status
        self.stats = stats


class WeightedGraph:
    def __init__(self):
        """Создаёт пустой взвешенный граф.
        self: объект WeightedGraph.
        """
        self.fragments = []
        self.states = []
        self.weights = {}
        self.rows = 0
        self.cols = 0
        self.width = 0
        self.height = 0
        self.n = 0
        self.edges = []
        self.neighbours = []

    def _rotate_borders(self, borders):
        """Поворачивает массивы границ на 90 градусов по часовой стрелке.
        self: объект WeightedGraph.
        borders: список четырёх рядов пикселей в порядке верх, право, низ, лево.
        Return: Список границ после поворота.
        """
        top, right, bottom, left = borders
        return [left[::-1], top, right[::-1], bottom]

    def brightness(self, row):
        """Вычисляет яркость пикселей границы.
        self: объект WeightedGraph.
        row: список RGB-пикселей.
        Return: Список целочисленных значений яркости.
        """
        values = []
        for red, green, blue in row:
            values.append((299 * red + 587 * green + 114 * blue + 500) // 1000)
        return values

    def _edge_features(self, border, inner):
        """Вычисляет признаки цвета, текстуры и контура границы.
        self: объект WeightedGraph.
        border: список RGB-пикселей внешнего ряда.
        inner: список RGB-пикселей соседнего внутреннего ряда.
        Return: Список кортежей (RGB, контраст, касательный и внешний градиенты).
        """
        outer = self.brightness(border)
        inner = self.brightness(inner)
        features = []

        for i in range(len(border)):
            left = max(0, i - 1)
            right = min(len(border) - 1, i + 1)
            tangent = outer[right] - outer[left]
            outward = outer[i] - inner[i]

            start = max(0, i - 2)
            stop = min(len(border), i + 3)
            variation = 0
            for j in range(start + 1, stop):
                variation += abs(outer[j] - outer[j - 1])
                variation += abs(inner[j] - inner[j - 1])
            contrast = variation // max(1, 2 * (stop - start - 1))
            features.append((border[i], contrast, tangent, outward))

        return features

    def _compatibility(self, edge_a, edge_b):
        """Вычисляет вес стыка двух границ.
        self: объект WeightedGraph.
        edge_a: список признаков первой границы.
        edge_b: список признаков второй границы.
        Return: Целочисленный вес совместимости.
        """
        if len(edge_a) != len(edge_b):
            raise ValueError("Длины границ не совпадают.")

        weight = 0
        for i in range(len(edge_a)):
            rgb_a, tex_a, tan_a, out_a = edge_a[i]
            rgb_b, tex_b, tan_b, out_b = edge_b[i]

            color_difference = 0
            for channel in range(3):
                color_difference += abs(rgb_a[channel] - rgb_b[channel])

            color = 255 - color_difference // 3
            texture = 255 - abs(tex_a - tex_b)
            contour = 255 - (abs(tan_a - tan_b) + abs(out_a + out_b)) // 4
            weight += color + texture + contour

        return weight

    def _add_grid_edge(self, a, b, direction):
        """Добавляет ребро сетки и записи в списки соседей.
        self: объект WeightedGraph.
        a: индекс начальной ячейки.
        b: индекс конечной ячейки.
        direction: направление стыка, R или D.
        """
        self.edges.append((a, b, direction))
        self.neighbours[a].append((b, direction, True))
        self.neighbours[b].append((a, direction, False))

    def _build_grid(self):
        """Создаёт рёбра и списки соседей позиций сетки.
        self: объект WeightedGraph.
        """
        self.n = len(self.fragments)
        self.edges = []
        self.neighbours = [[] for _ in range(self.n)]

        for row in range(self.rows):
            for col in range(self.cols):
                pos = row * self.cols + col
                if col + 1 < self.cols:
                    self._add_grid_edge(pos, pos + 1, "R")
                if row + 1 < self.rows:
                    self._add_grid_edge(pos, pos + self.cols, "D")

    def read_fragments(self, folder):
        """Загружает фрагменты из указанной папки.
        self: объект WeightedGraph.
        folder: строка с путём к папке изображений.
        """
        extensions = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        paths = []
        for name in sorted(os.listdir(folder)):
            path = f"{folder}/{name}"
            if os.path.isfile(path) and name.lower().endswith(extensions):
                paths.append(path)

        if len(paths) != self.rows * self.cols:
            raise ValueError("Количество фрагментов не совпадает с размером сетки.")

        self.fragments = []
        for i, path in enumerate(paths):
            fragment = Fragment(i, path)
            fragment.read_borders()
            self.fragments.append(fragment)

    def set_cell_size(self, width, height):
        """Определяет и проверяет размеры ячеек.
        self: объект WeightedGraph.
        width: ширина ячейки в пикселях или None.
        height: высота ячейки в пикселях или None.
        """
        first = self.fragments[0]
        if width is None and height is None:
            width = max(first.width, first.height)
            height = min(first.width, first.height)

        if width is None or height is None:
            raise ValueError("Укажите оба размера ячейки.")
        if width < 1 or height < 1:
            raise ValueError("Размеры ячейки должны быть положительными.")

        self.width = width
        self.height = height
        for fragment in self.fragments:
            if sorted([fragment.width, fragment.height]) != sorted([width, height]):
                raise ValueError("Фрагменты имеют разные размеры.")

    def build_states(self):
        """Создаёт вершины для допустимых поворотов фрагментов.
        self: объект WeightedGraph.
        Return: Список признаков четырёх границ для каждой вершины.
        """
        self.states = []
        borders_by_state = []
        for fragment in self.fragments:
            width = fragment.width
            height = fragment.height
            borders = fragment.borders
            inner = fragment.inner_borders

            for angle in (0, 90, 180, 270):
                if width == self.width and height == self.height:
                    self.states.append(State(fragment.id, angle))
                    features = []
                    for side in range(4):
                        features.append(self._edge_features(borders[side], inner[side]))
                    borders_by_state.append(features)

                borders = self._rotate_borders(borders)
                inner = self._rotate_borders(inner)
                width, height = height, width

        return borders_by_state

    def build_weights(self, borders):
        """Заполняет матрицы горизонтальных и вертикальных весов.
        self: объект WeightedGraph.
        borders: список признаков границ всех вершин.
        """
        count = len(self.states)
        self.weights = {
            "R": [[-1] * count for _ in range(count)],
            "D": [[-1] * count for _ in range(count)]
        }

        for a in range(count):
            for b in range(count):
                if self.fragment_id(a) != self.fragment_id(b):
                    self.weights["R"][a][b] = self._compatibility(borders[a][1], borders[b][3])
                    self.weights["D"][a][b] = self._compatibility(borders[a][2], borders[b][0])

    def build(self, folder, rows, cols, cell_width=None, cell_height=None):
        """Строит взвешенный граф по изображениям фрагментов.
        self: объект WeightedGraph.
        folder: путь к папке фрагментов.
        rows: количество строк сетки.
        cols: количество столбцов сетки.
        cell_width: ширина ячейки в пикселях или None.
        cell_height: высота ячейки в пикселях или None.
        Return: Объект WeightedGraph с построенным графом.
        """
        if type(rows) != int or type(cols) != int or rows < 1 or cols < 1:
            raise ValueError("Размеры сетки должны быть положительными целыми числами.")
        if not os.path.isdir(folder):
            raise ValueError(f"Папка не найдена: {folder}")

        self.rows = rows
        self.cols = cols
        self.read_fragments(folder)
        self.set_cell_size(cell_width, cell_height)
        borders = self.build_states()
        self.build_weights(borders)
        self._build_grid()
        return self

    def weight(self, a, b, direction):
        """Получает вес ребра из матрицы.
        self: объект WeightedGraph.
        a: номер начальной вершины.
        b: номер конечной вершины.
        direction: направление стыка, R или D.
        Return: Целочисленный вес ребра, -1 для недопустимой пары.
        """
        return self.weights[direction][a][b]

    def fragment_id(self, state_id):
        """Определяет физический фрагмент по номеру вершины.
        self: объект WeightedGraph.
        state_id: номер вершины графа.
        Return: Номер физического фрагмента.
        """
        return self.states[state_id].fragment_id

    def score(self, board):
        """Проверяет раскладку и вычисляет её суммарный вес.
        self: объект WeightedGraph.
        board: список номеров вершин по позициям сетки.
        Return: Суммарный вес всех стыков раскладки.
        """
        if len(board) != self.n:
            raise ValueError("Раскладка неполная.")

        used = [False] * self.n
        for state_id in board:
            if not isinstance(state_id, int) or not 0 <= state_id < len(self.states):
                raise ValueError("Некорректная вершина.")
            fragment_id = self.fragment_id(state_id)
            if used[fragment_id]:
                raise ValueError("Фрагмент использован несколько раз.")
            used[fragment_id] = True


        result = 0
        for a, b, direction in self.edges:
            result += self.weight(board[a], board[b], direction)
        return result

    def save(self, path):
        """Сохраняет построенный граф в JSON.
        self: объект WeightedGraph.
        path: путь к выходному JSON-файлу.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        data = {
            "version": 1,
            "rows": self.rows,
            "cols": self.cols,
            "width": self.width,
            "height": self.height,
            "fragments": [],
            "states": [],
            "weights": self.weights
        }

        for fragment in self.fragments:
            data["fragments"].append({
                "id": fragment.id,
                "path": fragment.path
            })

        for state in self.states:
            data["states"].append({
                "fragment_id": state.fragment_id,
                "angle": state.angle
            })

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False)

    def load(self, path):
        """Восстанавливает граф из JSON-файла.
        self: объект WeightedGraph.
        path: путь к сохранённому JSON-файлу.
        Return: Объект WeightedGraph с загруженным графом.
        """
        if not os.path.isfile(path):
            raise ValueError("Граф не найден. Сначала запустите mosaic_graph.py.")

        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        if data.get("version") != 1:
            raise ValueError("Неизвестная версия графа.")

        self.rows = data["rows"]
        self.cols = data["cols"]
        self.width = data["width"]
        self.height = data["height"]
        self.weights = data["weights"]

        self.fragments = []
        for f in data["fragments"]:
            self.fragments.append(Fragment(f["id"], f["path"]))

        self.states = []
        for s in data["states"]:
            self.states.append(State(s["fragment_id"], s["angle"]))

        self._build_grid()
        return self

    def assemble_image(self, board):
        """Собирает итоговое изображение по раскладке.
        self: объект WeightedGraph.
        board: список номеров вершин по позициям сетки.
        Return: Собранное RGB-изображение Pillow.
        """
        self.score(board)
        image = Image.new("RGB", (self.cols * self.width, self.rows * self.height))

        for pos in range(len(board)):
            state = self.states[board[pos]]
            fragment = self.fragments[state.fragment_id]
            tile = fragment.get_image(state.angle)

            x = pos % self.cols * self.width
            y = pos // self.cols * self.height
            image.paste(tile, (x, y))

        return image

    def render(self, board, path):
        """Собирает изображение и сохраняет его в файл.
        self: объект WeightedGraph.
        board: список номеров вершин раскладки.
        path: путь к выходному изображению.
        """
        image = self.assemble_image(board)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        image.save(path)


def build_graph(fragments, rows, cols, graph_path, cell_width=None, cell_height=None):
    """Строит и сохраняет граф, выводит данные о нём.
    fragments: путь к папке фрагментов.
    rows: число строк сетки.
    cols: число столбцов сетки.
    graph_path: путь к выходному JSON-файлу.
    cell_width: ширина ячейки в пикселях или None.
    cell_height: высота ячейки в пикселях или None.
    Return: Объект WeightedGraph с построенным графом.
    """
    start = perf_counter()
    graph = WeightedGraph()
    graph.build(fragments, rows, cols, cell_width, cell_height)
    elapsed = perf_counter() - start
    graph.save(graph_path)

    print("Фрагментов:", graph.n)
    print("Размер сетки:", graph.rows, "x", graph.cols)
    print("Размер ячейки:", graph.width, "x", graph.height)
    print("Количество вершин графа:", len(graph.states))
    print("Время построения графа:", f"{elapsed:.6f} с")
    print("Граф сохранен:", graph_path)

    return graph


def print_result(graph, result, output):
    """Выводит результат алгоритма и сохраняет изображение.
    graph: объект WeightedGraph.
    result: объект AssemblyResult.
    output: путь к выходному изображению.
    """
    print("Статус:", result.status)
    print("Оптимальность доказана:", "да" if result.optimal else "нет")
    print("Сумма весов:", result.score)
    print("Время сборки:", f"{result.elapsed:.6f} с")
    print("Статистика:", result.stats)

    if result.board is not None:
        assert graph.score(result.board) == result.score
        graph.render(result.board, output)
        print("Изображение сохранено:", output)
    else:
        print("Полная раскладка не найдена; изображение не сохранено.")


def main():
    """Строит и сохраняет граф выбранного набора."""
    fragments = "./rectangle_scaling_study/pieces/09_center"
    rows = 3
    cols = 3
    graph_path = "./graph.json"
    cell_width = None
    cell_height = None

    build_graph(fragments, rows, cols, graph_path, cell_width, cell_height)


if __name__ == "__main__":
    main()
