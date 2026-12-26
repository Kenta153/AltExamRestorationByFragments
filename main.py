
from mosaic_graph import build_graph, print_result
from greedy import GreedySolver
from branch_and_bound import BranchAndBoundSolver, DEFAULT_TIME_LIMIT


def main():
    """Строит общий граф и запускает оба алгоритма сборки."""
    fragments = "./rectangle_scaling_study/pieces/09_center"
    rows = 3
    cols = 3
    cell_width = None
    cell_height = None
    graph_path = "./graph.json"
    time_limit = DEFAULT_TIME_LIMIT

    graph = build_graph(fragments, rows, cols, graph_path, cell_width, cell_height)

    print("\nЖадный алгоритм")
    greedy = GreedySolver(graph).solve()
    print_result(graph, greedy, "./greedy_result.png")

    print("\nМетод ветвей и границ")
    exact = BranchAndBoundSolver(graph).solve(time_limit)
    print_result(graph, exact, "./branch_and_bound_result.png")

    if exact.optimal:
        print("Точный оптимум:", exact.score)
        if exact.score:
            print(f"Доля оптимума: {greedy.score / exact.score:.2%}")
    else:
        print("Оптимальность не доказана.")


if __name__ == "__main__":
    main()
