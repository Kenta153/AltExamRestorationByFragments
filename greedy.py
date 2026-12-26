from time import perf_counter

from mosaic_graph import AssemblyResult, WeightedGraph, print_result


class GreedySolver:
    def __init__(self, graph):
        """Сохраняет граф для жадной сборки.
        self: объект GreedySolver.
        graph: объект WeightedGraph.
        """
        self.graph = graph

    def best_initial_edge(self):
        """Находит допустимое ребро с максимальным весом.
        self: объект GreedySolver.
        Return: Кортеж из двух номеров вершин и направления стыка или None.
        """
        graph = self.graph
        directions = []
        if graph.cols > 1:
            directions.append("R")
        if graph.rows > 1:
            directions.append("D")

        best_weight = -1
        best_edge = None
        for a in range(len(graph.states)):
            for b in range(len(graph.states)):
                for direction in directions:
                    weight = graph.weight(a, b, direction)
                    if weight > best_weight:
                        best_weight = weight
                        best_edge = (a, b, direction)
        return best_edge

    def occupied_neighbours(self, board, pos):
        """Находит размещённые фрагменты по соседству с ячейкой.
        self: объект GreedySolver.
        board: список номеров вершин или None в пустых позициях.
        pos: индекс проверяемой ячейки.
        Return: Список кортежей (вершина соседа, направление стыка, признак начала ребра).
        """
        neighbours = []
        for other, direction, first in self.graph.neighbours[pos]:
            if board[other] is not None:
                neighbours.append((board[other], direction, first))
        return neighbours

    def gain(self, state, neighbours):
        """Считает прирост веса к занятым соседям.
        self: объект GreedySolver.
        state: номер вершины с ориентацией фрагмента.
        neighbours: список кортежей с занятыми соседями и направлениями.
        Return: Сумму весов новых стыков.
        """
        result = 0
        for other, direction, first in neighbours:
            if first:
                result += self.graph.weight(state, other, direction)
            else:
                result += self.graph.weight(other, state, direction)
        return result

    def solve(self, on_step=None):
        """Последовательно собирает изображение жадным методом.
        self: объект GreedySolver.
        on_step: функция записи шага или None, принимает время, число фрагментов и вес.
        Return: Объект AssemblyResult с полученной раскладкой и статистикой.
        """
        start = perf_counter()
        graph = self.graph
        board = [None] * graph.n
        used = [False] * graph.n
        checked = 0
        score = 0

        if graph.n == 1:
            board[0] = 0
            if on_step is not None:
                on_step(perf_counter() - start, 1, score)
        else:
            a, b, direction = self.best_initial_edge()
            second = 1 if direction == "R" else graph.cols
            board[0] = a
            board[second] = b
            used[graph.fragment_id(a)] = True
            used[graph.fragment_id(b)] = True
            score = graph.weight(a, b, direction)

            if on_step is not None:
                on_step(perf_counter() - start, 2, score)

            for placed in range(3, graph.n + 1):
                best_gain = -1
                best_pos = None
                best_state = None

                for pos in range(graph.n):
                    if board[pos] is not None:
                        continue
                    neighbours = self.occupied_neighbours(board, pos)
                    if not neighbours:
                        continue

                    for state in range(len(graph.states)):
                        if used[graph.fragment_id(state)]:
                            continue
                        gain = self.gain(state, neighbours)
                        checked += 1
                        if gain > best_gain:
                            best_gain = gain
                            best_pos = pos
                            best_state = state

                board[best_pos] = best_state
                used[graph.fragment_id(best_state)] = True
                score += best_gain
                if on_step is not None:
                    on_step(perf_counter() - start, placed, score)

        return AssemblyResult(board, score, perf_counter() - start,
                              False, "HEURISTIC", {"checked": checked})


def main():
    """Загружает готовый граф и запускает жадный поиск."""
    graph_path = "./graph.json"
    output = "./greedy_result.png"

    graph = WeightedGraph().load(graph_path)
    result = GreedySolver(graph).solve()
    print_result(graph, result, output)


if __name__ == "__main__":
    main()
