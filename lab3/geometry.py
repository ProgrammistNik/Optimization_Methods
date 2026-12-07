from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from lagrange_v7 import build_problem, solve_lagrange, pick_extrema


def main():
    folder = Path(__file__).resolve().parent
    f, constraints, variables, multipliers = build_problem()
    _, equations, candidates = solve_lagrange(f, constraints, variables, multipliers)
    minimum, maximum = pick_extrema(candidates)
    assert minimum is not None and maximum is not None
    assert sp.simplify(minimum.f_value + 3 * sp.sqrt(3)) == 0
    assert sp.simplify(maximum.f_value - 3 * sp.sqrt(3)) == 0
    rows = []
    for point in (minimum, maximum):
        solution = {**point.point, **point.multipliers}
        assert all(sp.simplify(eq.subs(solution)) == 0 for eq in equations)
        rows.append({"point": [str(point.point[v]) for v in variables], "value": str(point.f_value), "lambda": str(point.multipliers[multipliers[0]]), "constraint_residual": str(point.residuals[0])})
    (folder / "bonus_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    phi = np.linspace(0, 2 * np.pi, 90)
    theta = np.linspace(0, np.pi, 60)
    sx = 3 * np.outer(np.cos(phi), np.sin(theta))
    sy = 3 * np.outer(np.sin(phi), np.sin(theta))
    sz = 3 * np.outer(np.ones_like(phi), np.cos(theta))
    fig = plt.figure(figsize=(9, 7), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(sx, sy, sz, color="#6299bd", alpha=0.20, linewidth=0, shade=False)
    normal = np.ones(3) / np.sqrt(3)
    e1 = np.array([1., -1., 0.]) / np.sqrt(2)
    e2 = np.cross(normal, e1)
    a, b = np.meshgrid(np.linspace(-1.6, 1.6, 10), np.linspace(-1.6, 1.6, 10))
    for point, color, label in ((minimum, "#235b91", "Минимум: f = −3√3"), (maximum, "#bf512d", "Максимум: f = 3√3")):
        center = np.array([float(point.point[v]) for v in variables])
        patch = center[:, None, None] + e1[:, None, None] * a + e2[:, None, None] * b
        ax.plot_surface(*patch, color=color, alpha=0.32, shade=False)
        ax.scatter(*center, color=color, s=65, depthshade=False, label=label)
    for c in (-3, 0, 3):
        center = c / 3 * np.ones(3)
        radius = np.sqrt(9 - c * c / 3)
        ring = center[:, None] + radius * (e1[:, None] * np.cos(phi) + e2[:, None] * np.sin(phi))
        ax.plot(*ring, linewidth=1.5, label=f"Сечение f = {c}")
    ax.set(xlabel="x", ylabel="y", zlabel="z", title="Сфера x² + y² + z² = 9 и плоскости уровня")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-20)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(folder / "lagrange_sphere.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.plot(3 * np.cos(phi), 3 * np.sin(phi), color="#235b91", linewidth=2, label="Допустимое сечение: u² + v² = 9")
    grid = np.linspace(-4.3, 4.3, 240)
    u, v = np.meshgrid(grid, grid)
    levels = [-3 * np.sqrt(3), -3, 0, 3, 3 * np.sqrt(3)]
    contours = ax.contour(u, v, np.sqrt(2) * u + v, levels=levels, colors="#8a8a8a", linewidths=1)
    ax.clabel(contours, fmt={levels[0]: "f = −3√3", -3: "f = −3", 0: "f = 0", 3: "f = 3", levels[-1]: "f = 3√3"}, fontsize=9, manual=[(-1.6, -2.93), (-0.2, -2.72), (-0.8, 1.13), (0.3, 2.57), (1.6, 2.93)])
    for sign, color, label in ((-1, "#235b91", "Минимум"), (1, "#bf512d", "Максимум")):
        px, py = sign * np.sqrt(6), sign * np.sqrt(3)
        ax.scatter(px, py, s=65, color=color, zorder=5)
        ax.annotate(label, (px, py), xytext=(12, -24 if sign > 0 else 15), textcoords="offset points", color=color)
    ax.quiver(0, 0, np.sqrt(2), 1, color="#28734b", angles="xy", scale_units="xy", scale=1, width=0.007)
    ax.text(0.1, 1.05, "∇f = (√2, 1)", color="#28734b")
    ax.set(xlabel="u = (x + y) / √2", ylabel="v = z", xlim=(-4.3, 4.3), ylim=(-4, 4), title="Сечение плоскостью x = y: касание в двух экстремумах")
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(folder / "lagrange_section.png", dpi=180)
    plt.close(fig)
    print("Проверены оба экстремума, созданы два геометрических графика")


if __name__ == "__main__":
    main()
