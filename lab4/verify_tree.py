from pathlib import Path
from fractions import Fraction
from itertools import product
import csv
import json
import math

from outcome_tree import build_outcome_tree, summarize, write_tree_txt
from portfolio_dp import BellmanSolver, default_problem


def verify(data, solver, result, leaves):
    sequences = {leaf.scenarios for leaf in leaves}
    expected = set(product(range(3), repeat=len(data.stages)))
    assert len(leaves) == len(sequences) == 27 and sequences == expected
    probability_sum = Fraction(0)
    expected_wealth = Fraction(0)
    loss_probability = Fraction(0)
    for leaf in leaves:
        probability = Fraction(1)
        state = list(data.initial.as_tuple())
        for stage_idx, scenario in enumerate(leaf.scenarios):
            stage = data.stages[stage_idx]
            probability *= Fraction(str(stage.probs[scenario]))
            action = leaf.actions[stage_idx]
            assert action == solver.policy_cache[(stage_idx, leaf.path_states[stage_idx])]
            fee = 0
            old_wealth = sum(state)
            for i, count in enumerate(action.as_tuple()):
                volume = count * data.packet[i]
                charge = round(abs(volume) * Fraction(str(data.commission[i])))
                fee += charge
                state[i] += volume
                state[3] -= volume + charge
                assert state[i] >= 0
                if count < 0:
                    assert state[i] >= data.mins[i]
            assert state[3] >= 0 and sum(state) == old_wealth - fee
            assert math.isclose(fee / 100, leaf.commissions[stage_idx], abs_tol=1e-10)
            for i, rates in enumerate((stage.r1, stage.r2, stage.r3)):
                state[i] = round(state[i] * Fraction(str(rates[scenario])))
            assert tuple(state) == leaf.path_states[stage_idx + 1].as_tuple()
        final_wealth = Fraction(sum(state), 100)
        income = final_wealth - Fraction(data.w0, 100)
        assert math.isclose(float(probability), leaf.probability, abs_tol=1e-12)
        assert math.isclose(float(final_wealth), leaf.final_wealth, abs_tol=1e-9)
        assert math.isclose(float(income), leaf.income, abs_tol=1e-9)
        assert math.isclose(float(income / Fraction(data.w0, 100)), leaf.return_rate, abs_tol=1e-12)
        probability_sum += probability
        expected_wealth += probability * final_wealth
        if income < 0:
            loss_probability += probability
    assert probability_sum == 1
    assert math.isclose(float(expected_wealth), result.expected_final_wealth, abs_tol=1e-7)
    assert math.isclose(float(expected_wealth - Fraction(data.w0, 100)), result.best_income, abs_tol=1e-7)
    return {"probability_sum_exact": str(probability_sum), "expected_wealth_exact": str(expected_wealth), "loss_probability_exact": str(loss_probability), "independent_replayed_paths": len(leaves)}


def write_table(data, leaves, folder):
    lines = [
        "# Все узлы и конечные исходы", "",
        "Сценарии: 1 - благоприятный, 2 - нейтральный, 3 - негативный. Последовательность обозначает уже наблюдавшиеся сценарии. Суммы указаны в денежных единицах.", "",
        "## Вероятности переходов", "",
        "| Этап | Сценарий 1 | Сценарий 2 | Сценарий 3 |",
        "| --- | --- | --- | --- |",
    ]
    for i, stage in enumerate(data.stages, 1):
        lines.append(f"| {i} | " + " | ".join(f"{p:.2f}" for p in stage.probs) + " |")
    lines += [
        "", "## Все 13 узлов принятия решений", "",
        "Вектор действия задаёт количество пакетов ЦБ1, ЦБ2 и депозита. Положительное число означает покупку, отрицательное означает продажу. Пакеты равны 25, 200 и 100 соответственно.", "",
        "| Наблюдавшиеся сценарии | ЦБ1 | ЦБ2 | Депозит | Свободные средства | Действие | Комиссия |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    nodes = {}
    for leaf in leaves:
        for i in range(len(data.stages)):
            nodes[leaf.scenarios[:i]] = (leaf.path_states[i], leaf.actions[i], leaf.commissions[i])
    assert len(nodes) == 13
    for history in sorted(nodes, key=lambda prefix: (len(prefix), prefix)):
        state, action, fee = nodes[history]
        label = "-".join(str(s + 1) for s in history) or "Начало"
        money = " | ".join(f"{v / 100:.2f}" for v in state.as_tuple())
        lines.append(f"| {label} | {money} | {action.as_tuple()} | {fee:.2f} |")
    lines += [
        "", "## Все 27 конечных исходов", "",
        "Операции каждого пути определяются строками Начало, первый сценарий и первые два сценария в таблице выше. CSV содержит эти операции и комиссии также в каждой строке исхода. Комиссии уже вычтены из капитала. Доходность приведена в процентах.", "",
        "| Путь | Вероятность | Всего комиссий | Капитал | Чистый доход | Доходность, % |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for leaf in leaves:
        path = "-".join(str(s + 1) for s in leaf.scenarios)
        lines.append(f"| {path} | {leaf.probability:.3f} | {sum(leaf.commissions):.2f} | {leaf.final_wealth:.2f} | {leaf.income:.2f} | {leaf.return_rate * 100:.4f} |")
    lines += ["", "[Объяснение и итоговые показатели](BONUS.md). [Дерево с переходами](outcome_tree.txt). [CSV с операциями каждого пути](outcome_leaves.csv).", ""]
    (folder / "outcome_table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    folder = Path(__file__).resolve().parent
    data = default_problem()
    solver = BellmanSolver(data, "expectation")
    print("Расчёт политики Беллмана...", flush=True)
    result = solver.solve()
    leaves = build_outcome_tree(data, solver)
    checks = verify(data, solver, result, leaves)
    write_tree_txt(data, solver, leaves, folder / "outcome_tree.txt")
    write_table(data, leaves, folder)
    rows = []
    for leaf in leaves:
        rows.append({
            "scenarios": "-".join(str(s + 1) for s in leaf.scenarios),
            "probability": round(leaf.probability, 12),
            "actions": "; ".join(str(a.as_tuple()) for a in leaf.actions),
            "commissions_by_stage": "; ".join(f"{fee:.2f}" for fee in leaf.commissions),
            "total_commissions": round(sum(leaf.commissions), 2),
            "final_wealth": round(leaf.final_wealth, 2),
            "net_income": round(leaf.income, 2),
            "return_percent": round(leaf.return_rate * 100, 8),
        })
    with (folder / "outcome_leaves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {**summarize(leaves), **checks}
    (folder / "bonus_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
