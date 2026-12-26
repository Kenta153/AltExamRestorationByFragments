from time import perf_counter

from mosaic_graph import AssemblyResult, WeightedGraph, print_result


DEFAULT_TIME_LIMIT = 1000.0


class BranchAndBoundSolver:
    def __init__(self, graph):
        """Сохраняет граф для точного поиска.
        self: объект BranchAndBoundSolver.
        graph: объект WeightedGraph.
        """
        self.graph = graph

    def prepare_bounds(self):
        """Вычисляет максимальные веса для верхней оценки.
        self: объект BranchAndBoundSolver.
        """
        self.outgoing_max = {}
        self.global_max = {}
        for direction in ("R", "D"):
            row_maximums = []
            for row in self.graph.weights[direction]:
                row_maximums.append(max(0, max(row)))
            self.outgoing_max[direction] = row_maximums
            self.global_max[direction] = max(row_maximums)

    def upper_bound(self, pos, score):
        """Вычисляет верхнюю оценку веса будущей полной раскладки.
        self: объект BranchAndBoundSolver.
        pos: индекс следующей свободной позиции.
        score: суммарный вес уже размещённых стыков.
        Return: Верхнюю оценку суммарного веса.
        """
        bound = score
        for a, b, direction in self.graph.edges:
            if b >= pos:
                if a < pos:
                    bound += self.outgoing_max[direction][self.board[a]]
                else:
                    bound += self.global_max[direction]
        return bound

    def gain(self, pos, state):
        """Вычисляет прирост веса при заполнении очередной ячейки.
        self: объект BranchAndBoundSolver.
        pos: индекс заполняемой позиции.
        state: номер вершины с ориентацией фрагмента.
        Return: Сумму весов новых стыков.
        """
        cols = self.graph.cols
        added = 0
        if pos % cols != 0:
            added += self.graph.weight(self.board[pos - 1], state, "R")
        if pos >= cols:
            added += self.graph.weight(self.board[pos - cols], state, "D")
        return added

    def search(self, pos, score):
        """Рекурсивно перебирает раскладки и отсекает неперспективные ветви.
        self: объект BranchAndBoundSolver.
        pos: индекс следующей позиции.
        score: вес текущей частичной раскладки.
        """
        if self.deadline is not None and perf_counter() >= self.deadline:
            self.timed_out = True
            return

        self.visited += 1
        if self.upper_bound(pos, score) <= self.best_score:
            self.pruned += 1
            return

        if pos == self.graph.n:
            self.best_score = score
            self.best_board = self.board.copy()
            if self.on_improvement is not None:
                self.on_improvement(perf_counter() - self.start, score)
            return

        candidates = []
        for state in range(len(self.graph.states)):
            if not self.used[self.graph.fragment_id(state)]:
                candidates.append((self.gain(pos, state), state))
        candidates.sort(reverse=True)

        for gain, state in candidates:
            fragment = self.graph.fragment_id(state)
            self.board[pos] = state
            self.used[fragment] = True
            self.search(pos + 1, score + gain)
            self.used[fragment] = False
            self.board[pos] = None
            if self.timed_out:
                return

    def solve(self, time_limit=None, on_improvement=None):
        """Выполняет поиск методом ветвей и границ.
        self: объект BranchAndBoundSolver.
        time_limit: лимит поиска в секундах, 0 или None без ограничения.
        on_improvement: функция записи улучшений или None, принимает время и вес.
        Return: Объект AssemblyResult с лучшей найденной раскладкой и статистикой.
        """
        if time_limit is not None and time_limit < 0:
            raise ValueError("Лимит времени не может быть отрицательным.")

        self.start = perf_counter()
        self.deadline = self.start + time_limit if time_limit else None
        self.on_improvement = on_improvement
        self.board = [None] * self.graph.n
        self.used = [False] * self.graph.n
        self.best_board = None
        self.best_score = -1
        self.visited = 0
        self.pruned = 0
        self.timed_out = False

        self.prepare_bounds()
        self.search(0, 0)
        elapsed = perf_counter() - self.start
        score = self.best_score if self.best_board is not None else None
        status = "TIME_LIMIT" if self.timed_out else "OPTIMAL"
        optimal = not self.timed_out and self.best_board is not None
        stats = {"visited": self.visited, "pruned": self.pruned}
        return AssemblyResult(self.best_board, score, elapsed, optimal, status, stats)


def main():
    """Загружает готовый граф и запускает точный поиск."""
    graph_path = "./graph.json"
    output = "./branch_and_bound_result.png"
    time_limit = DEFAULT_TIME_LIMIT

    graph = WeightedGraph().load(graph_path)
    result = BranchAndBoundSolver(graph).solve(time_limit)
    print_result(graph, result, output)


if __name__ == "__main__":
    main()
