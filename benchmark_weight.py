from mosaic_graph import WeightedGraph
from greedy import GreedySolver
import benchmark_references as refs
import benchmark_quality as quality


class WeightGraph(WeightedGraph):
    def __init__(self, texture, contour):
        super().__init__()
        self.texture = texture
        self.contour = contour

    def _compatibility(self, edge_a, edge_b):
        if len(edge_a) != len(edge_b):
            raise ValueError("Длины границ не совпадают.")

        weight = 0
        for i in range(len(edge_a)):
            rgb_a, q_a, t_a, g_a = edge_a[i]
            rgb_b, q_b, t_b, g_b = edge_b[i]

            difference = 0
            for channel in range(3):
                difference += abs(rgb_a[channel] - rgb_b[channel])

            weight += 255 - difference // 3

            if self.texture:
                weight += 255 - abs(q_a - q_b)

            if self.contour:
                weight += 255 - (abs(t_a - t_b) + abs(g_a + g_b)) // 4

        return weight


def main():
    variants = [
        ("C", False, False),
        ("C+T", True, False),
        ("C+K", False, True),
        ("C+T+K", True, True)
    ]

    for shape, grids in refs.DATASETS.items():
        for rows, cols in grids:
            count = rows * cols
            name = f"{count}_{shape}"
            folder = refs.dataset_folder("./pieces", shape, count)

            for label, texture, contour in variants:
                graph = WeightGraph(texture, contour).build(folder, rows, cols)
                reference = refs.dataset_reference(graph, name, refs.DEFAULT_REFERENCES)
                board = refs.build_reference_board(graph, reference)

                result = GreedySolver(graph).solve()
                image = graph.assemble_image(result.board)

                pixels = refs.reference_match(image, reference)
                targets = quality.reference_orientations(graph, board)
                _, seams = quality.board_accuracy(graph, result.board, targets)

                print(name, label, round(pixels * 100, 2), round(seams * 100, 2))


if __name__ == "__main__":
    main()