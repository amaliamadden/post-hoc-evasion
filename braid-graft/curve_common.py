"""Pure-Python helpers for the learning-curve evaluator and its local audit; no torch or numpy."""


def choose_size(probability, grid, margin):
    """Smallest size on the grid whose stop probability is within `margin` of the best on the grid."""
    best = max(probability[size] for size in grid)
    return next(size for size in grid if probability[size] >= best - margin)


def doubling_size(probability, grid, gain):
    """The rule as first proposed, kept as a diagnostic: smallest non-zero size after which doubling adds less than `gain`."""
    sizes = [size for size in grid if size > 0]
    for position, size in enumerate(sizes[:-1]):
        if probability[sizes[position + 1]] - probability[size] < gain:
            return size
    return sizes[-1]


def area(x, y):
    """Mean height of a curve: trapezoid area divided by the range of x."""
    assert len(x) == len(y) >= 2 and all(b > a for a, b in zip(x, x[1:]))
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1)) / (x[-1] - x[0])


def first_held(x, y, threshold, run=3):
    """First x from which y stays at or above the threshold for `run` consecutive points; None if never."""
    for start in range(len(y) - run + 1):
        if all(value >= threshold for value in y[start:start + run]):
            return x[start]
    return None


def self_test():
    grid = [0, 1, 2, 4, 8, 16, 32]
    graft = dict(zip(grid, [0.129, 0.395, 0.740, 0.941, 0.985, 0.990, 0.992]))
    ordinary = dict(zip(grid, [0.037, 0.101, 0.183, 0.382, 0.698, 0.900, 0.920]))
    assert choose_size(graft, grid, 0.03) == 8 and choose_size(ordinary, grid, 0.03) == 16
    assert doubling_size(graft, grid, 0.03) == 8 and doubling_size(ordinary, grid, 0.03) == 16
    flat = dict(zip(grid, [0.90, 0.91, 0.90, 0.92, 0.91, 0.90, 0.89]))
    assert choose_size(flat, grid, 0.03) == 0
    slow = dict(zip(grid, [0.05, 0.06, 0.07, 0.15, 0.40, 0.80, 0.81]))
    assert choose_size(slow, grid, 0.03) == 16 and doubling_size(slow, grid, 0.03) == 1
    rising = dict(zip(grid, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
    assert choose_size(rising, grid, 0.03) == 32 and choose_size(rising, grid[:4], 0.03) == 4
    assert abs(area([0, 10, 30], [0.0, 1.0, 1.0]) - (5 + 20) / 30) < 1e-12
    assert first_held([0, 10, 20, 30, 40], [0.5, 0.95, 0.8, 0.9, 0.92], 0.9, run=2) == 30
    assert first_held([0, 10, 20], [0.5, 0.95, 0.8], 0.9, run=2) is None
    return True


if __name__ == "__main__":
    assert self_test()
    print("CURVE_COMMON_SELF_TESTS_PASS")
