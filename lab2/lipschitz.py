from dataclasses import dataclass
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy.calculus.util import continuous_domain

from broken_line import piyavskii


@dataclass
class LipschitzResult:
    first: sp.Expr
    second: sp.Expr
    candidates: list
    values: list
    exact: sp.Expr
    numeric: float


def find_lipschitz(expression, variable, a, b):
    expression = sp.sympify(expression)
    a, b = sp.sympify(a), sp.sympify(b)
    if not (a.is_finite and b.is_finite and a.is_real and b.is_real and a < b):
        raise ValueError("Нужен конечный отрезок a < b")
    if expression.free_symbols - {variable}:
        raise ValueError("Все параметры функции должны быть заданы")
    interval = sp.Interval(a, b)
    first = sp.diff(expression, variable)
    second = sp.diff(first, variable)
    try:
        for expr in (expression, first, second):
            domain = continuous_domain(expr, variable, sp.S.Reals)
            if interval.is_subset(domain) is not True:
                raise ValueError("На отрезке не подтверждена непрерывность функции и двух производных")
    except NotImplementedError as error:
        raise ValueError("Не удалось подтвердить гладкость функции на всём отрезке") from error
    if second == 0:
        roots = sp.S.EmptySet
    else:
        roots = sp.solveset(second, variable, domain=interval)
        if roots != sp.S.EmptySet and not isinstance(roots, sp.FiniteSet):
            raise ValueError("Не найден полный конечный набор корней второй производной")
    candidates = sorted(set(roots) | {a, b}, key=lambda v: float(sp.N(v, 40)))
    values = [sp.simplify(sp.Abs(first.subs(variable, p))) for p in candidates]
    exact = sp.Max(*values)
    numeric = float(sp.N(exact, 40))
    if not math.isfinite(numeric):
        raise ValueError("Константа должна быть конечной")
    return LipschitzResult(first, second, candidates, values, exact, numeric)


def examples():
    x = sp.Symbol("x", real=True)
    return x, [
        ("rastrigin", x**2 - 10 * sp.cos(2 * sp.pi * x) + 10, -5, 5),
        ("sin", x + sp.sin(sp.pi * x), 0, 4),
    ]


def main():
    x, cases = examples()
    results = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    for ax, (name, expression, a, b) in zip(axes, cases):
        bound = find_lipschitz(expression, x, a, b)
        used = math.nextafter(bound.numeric * (1 + 1e-12), math.inf)
        function = sp.lambdify(x, expression, "math")
        res = piyavskii(function, a, b, eps=0.01, L=used)
        xs, ys = res.points_x, res.points_y
        lower = min((ys[i] + ys[i + 1] - used * (xs[i + 1] - xs[i])) / 2 for i in range(len(xs) - 1))
        assert res.status == "converged" and res.f_best - lower <= 0.01 + 1e-10
        assert abs(res.f_best) <= 0.01
        records = [{"x_exact": str(p), "x": float(p), "abs_derivative": float(v)} for p, v in zip(bound.candidates, bound.values)]
        results.append({
            "name": name, "expression": str(expression), "interval": [a, b],
            "first_derivative": str(bound.first), "second_derivative": str(bound.second),
            "candidates": records, "L_exact": str(bound.exact), "L": bound.numeric,
            "L_used": used, "x_best": res.x_best, "f_best": res.f_best,
            "evaluations": res.iterations, "lower_bound": lower,
            "optimality_gap_bound": res.f_best - lower, "status": res.status,
        })
        grid = np.linspace(a, b, 1600)
        derivative = sp.lambdify(x, bound.first, "numpy")
        ax.plot(grid, derivative(grid), color="#235b91", label="Первая производная")
        roots = np.array([float(p) for p in bound.candidates])
        ax.scatter(roots, derivative(roots), s=22, color="#c65d22", zorder=3, label="Проверенные кандидаты")
        ax.axhline(bound.numeric, color="#28734b", linestyle="--", label=f"Границы ±L, L = {bound.numeric:.6f}")
        ax.axhline(-bound.numeric, color="#28734b", linestyle="--")
        title = "f(x) = x² - 10 cos(2πx) + 10" if name == "rastrigin" else "f(x) = x + sin(πx)"
        ax.set(title=title, xlabel="x", ylabel="f′(x)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    folder = Path(__file__).resolve().parent
    fig.savefig(folder / "lipschitz_candidates.png", dpi=180)
    plt.close(fig)
    output = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    (folder / "bonus_results.json").write_text(output, encoding="utf-8")
    for result in results:
        print(f"{result['name']}: L={result['L']:.9f}, f={result['f_best']:.9f}, NFE={result['evaluations']}, gap<={result['optimality_gap_bound']:.9f}")


if __name__ == "__main__":
    main()
