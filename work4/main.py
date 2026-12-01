
TOTAL_TONS = 10
COST_1 = {1: 8, 2: 7, 3: 6, 4: 6, 5: 5, 6: 5, 7: 5, 8: 5}
COST_2 = {1: 8, 2: 7, 3: 6, 4: 6, 5: 5, 6: 5, 7: 5, 8: 5}
COST_3 = {1: 6, 2: 5, 3: 4, 4: 3, 5: 2}


def best_for_warehouses_2_and_3(remaining_tons):
    candidates = []

    for tons_2, cost_2 in COST_2.items():
        tons_3 = remaining_tons - tons_2

        if tons_3 in COST_3:
            total_cost = cost_2 + COST_3[tons_3]
            candidates.append((total_cost, tons_2, tons_3))

    if not candidates:
        return None, [], []

    minimum_cost = min(candidate[0] for candidate in candidates)
    optimal_pairs = [
        (tons_2, tons_3)
        for cost, tons_2, tons_3 in candidates
        if cost == minimum_cost
    ]
    return minimum_cost, optimal_pairs, candidates


def solve():
    dp_2 = {}
    print("РАСЧЁТ ДЛЯ СКЛАДОВ 2 И 3")
    print("S | Допустимые варианты: (x2, x3), затраты | F2(S) | Оптимальные пары")

    for remaining_tons in range(2, 10):
        minimum, optimal_pairs, candidates = best_for_warehouses_2_and_3(
            remaining_tons
        )
        dp_2[remaining_tons] = (minimum, optimal_pairs)

        candidate_text = "; ".join(
            f"({tons_2}, {tons_3}): {COST_2[tons_2]} + "
            f"{COST_3[tons_3]} = {cost}"
            for cost, tons_2, tons_3 in candidates
        )
        optimal_text = ", ".join(map(str, optimal_pairs))
        print(
            f"{remaining_tons} | {candidate_text} | "
            f"{minimum} | {optimal_text}"
        )

    first_stage = []
    for tons_1, cost_1 in COST_1.items():
        remaining_tons = TOTAL_TONS - tons_1
        if remaining_tons in dp_2:
            cost_23, pairs_23 = dp_2[remaining_tons]
            first_stage.append(
                (cost_1 + cost_23, tons_1, cost_1, remaining_tons, cost_23, pairs_23)
            )

    minimum_total = min(row[0] for row in first_stage)
    optimal_plans = []
    for total_cost, tons_1, _, _, _, pairs_23 in first_stage:
        if total_cost == minimum_total:
            optimal_plans.extend(
                (tons_1, tons_2, tons_3) for tons_2, tons_3 in pairs_23
            )

    print("\nВЫБОР ДЛЯ СКЛАДА 1")
    print("x1 | c1(x1) | Остаток | F2(остаток) | Общие затраты")
    for total_cost, tons_1, cost_1, remaining_tons, cost_23, _ in first_stage:
        print(
            f"{tons_1} | {cost_1} | {remaining_tons} | "
            f"{cost_23} | {total_cost}"
        )

    print(f"\nМинимальные затраты: {minimum_total}")
    print("Все оптимальные планы (x1, x2, x3):")
    for tons_1, tons_2, tons_3 in optimal_plans:
        costs = (COST_1[tons_1], COST_2[tons_2], COST_3[tons_3])
        print(
            f"  ({tons_1}, {tons_2}, {tons_3}): "
            f"{costs[0]} + {costs[1]} + {costs[2]} = {sum(costs)}"
        )

    feasible = all(
        tons_1 + tons_2 + tons_3 == TOTAL_TONS
        and tons_1 >= 1
        and tons_2 >= 1
        and 1 <= tons_3 <= 5
        for tons_1, tons_2, tons_3 in optimal_plans
    )
    correct_written_answer = (
        minimum_total == 15
        and set(optimal_plans)
        == {(2, 3, 5), (3, 2, 5), (3, 3, 4)}
    )

    print("\nПРОВЕРКА")
    print(f"Все планы удовлетворяют ограничениям: {'да' if feasible else 'нет'}")
    print(
        "Письменный ответ совпадает с расчётом: "
        f"{'да' if correct_written_answer else 'нет'}"
    )


if __name__ == "__main__":
    solve()