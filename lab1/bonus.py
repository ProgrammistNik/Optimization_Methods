from fractions import Fraction
from pathlib import Path
import json


A = ((2, 1, 1, 0), (0, 1, 1, 1), (1, 0, 0, 1))
B = (12, 9, 4)
C = (3, 2, 1, 4)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def feasible(x):
    values = [dot(row, x) for row in A]
    return min(x) >= 0 and values[0] <= B[0] and values[1] == B[1] and values[2] >= B[2]


def solve():
    primal = (6, 0, 0, 9)
    dual = (Fraction(3, 2), Fraction(4), Fraction(0))
    dual_slacks = [dot(column, dual) - c for column, c in zip(zip(*A), C)]
    primal_slacks = (B[0] - dot(A[0], primal), dot(A[1], primal) - B[1], dot(A[2], primal) - B[2])
    assert feasible(primal)
    assert dual[0] >= 0 and dual[2] <= 0 and min(dual_slacks) >= 0
    assert all(x * slack == 0 for x, slack in zip(primal, dual_slacks))
    assert all(y * slack == 0 for y, slack in zip(dual, primal_slacks))
    primal_value = dot(C, primal)
    dual_value = dot(B, dual)
    assert primal_value == dual_value == 54
    points = []
    for x1 in range(7):
        for x2 in range(10):
            for x3 in range(10 - x2):
                point = (x1, x2, x3, 9 - x2 - x3)
                if feasible(point):
                    gap = Fraction(3, 2) * (12 - 2 * x1 - x2 - x3) + Fraction(7, 2) * x2 + Fraction(9, 2) * x3
                    assert 54 - dot(C, point) == gap >= 0
                    points.append(point)
    integer_value = max(dot(C, p) for p in points)
    optima = [p for p in points if dot(C, p) == integer_value]
    assert integer_value == primal_value and optima == [primal]
    return {
        "primal_solution": primal,
        "primal_value": primal_value,
        "dual_solution": [str(y) for y in dual],
        "dual_value": str(dual_value),
        "dual_slacks": [str(s) for s in dual_slacks],
        "primal_slacks": primal_slacks,
        "integer_feasible_points": len(points),
        "integer_optima": optima,
        "integer_value": integer_value,
        "integrality_gap": primal_value - integer_value,
    }


if __name__ == "__main__":
    result = json.dumps(solve(), ensure_ascii=False, indent=2) + "\n"
    Path(__file__).with_name("bonus_results.json").write_text(result, encoding="utf-8")
    print(result, end="")
