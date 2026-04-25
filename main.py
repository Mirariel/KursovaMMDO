# main.py — Головний файл запуску програми
# Встановлення UTF-8 для консолі Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Дві задачі оптимізації виробничої програми:
#   Задача 1 (C1): максимізація товарної виручки
#   Задача 2 (C2): максимізація кількості деталей

import numpy as np

from simplex          import SimplexSolver
from solver           import solve_with_scipy, compare_results
from visualizer       import build_all_charts
from report_generator import ReportGenerator


# =============================================================================
# ВИХІДНІ ДАНІ (задаються лише значення з таблиці умови)
# =============================================================================

DETAIL_NAMES  = ['A', 'B', 'C']
MACHINE_NAMES = ['Верстат I', 'Верстат II', 'Верстат III']
VAR_NAMES     = ['x1', 'x2', 'x3']

# Норми витрат часу (год/деталь) — Таблиця 1
TIME_MATRIX = [
    [0.3, 0.1, 0.2],   # Верстат I
    [0.5, 0.2, 0.4],   # Верстат II
    [0.4, 0.5, 0.3],   # Верстат III
]

# Вартість 1 год роботи верстата (грн/год) — Таблиця 1
MACHINE_COST = [30, 20, 15]

# Граничний (максимальний) час роботи верстата (год) — Таблиця 1
MACHINE_HOURS = [50, 60, 40]

# -----------------------------------------------------------------------------
# Похідні величини — обчислюються автоматично, не вводяться вручну
# -----------------------------------------------------------------------------

# Матриця обмежень та права частина (спільні для обох задач)
A_UB = TIME_MATRIX
B_UB = MACHINE_HOURS

# Задача C1: коефіцієнти цільової функції виручки
# c_j = sum_i( вартість_год_i × норма_часу_ij )
C_REVENUE = [
    sum(MACHINE_COST[i] * TIME_MATRIX[i][j] for i in range(len(MACHINE_NAMES)))
    for j in range(len(DETAIL_NAMES))
]

# Задача C2: коефіцієнти цільової функції кількості деталей
# кожна деталь вносить 1 до загальної кількості
C_QUANTITY = [1.0] * len(DETAIL_NAMES)


# =============================================================================
# ДОПОМІЖНІ ФУНКЦІЇ ВИВЕДЕННЯ
# =============================================================================

def print_banner():
    print()
    print("+" + "=" * 68 + "+")
    print("|" + " ОПТИМІЗАЦІЯ ВИРОБНИЧОЇ ПРОГРАМИ ".center(68) + "|")
    print("|" + " Дві задачі: максимум виручки та максимум кількості ".center(68) + "|")
    print("|" + " Симплекс-метод (покроково) + scipy / HiGHS ".center(68) + "|")
    print("+" + "=" * 68 + "+")
    print()


def print_problem_data():
    """Вихідні дані та постановка обох задач."""
    print("=" * 70)
    print("ВИХІДНІ ДАНІ (Таблиця 1)".center(70))
    print("=" * 70)

    col_w = 12
    header = f"{'Верстат':>12} |"
    for name in DETAIL_NAMES:
        header += f"{'Деталь ' + name:>{col_w}}"
    header += f" | {'Вартість год':>{col_w}} | {'Макс. час':>{col_w}}"
    sep = "─" * len(header)
    print(header)
    print(sep)
    for i, machine in enumerate(MACHINE_NAMES):
        row = f"{machine:>12} |"
        for j in range(len(DETAIL_NAMES)):
            row += f"{TIME_MATRIX[i][j]:>{col_w}.2f}"
        row += f" | {MACHINE_COST[i]:>{col_w}.0f} | {MACHINE_HOURS[i]:>{col_w}.0f}"
        print(row)
    print(sep)
    print()

    print("Коефіцієнти цільової функції виручки (обчислені з таблиці):")
    for j, name in enumerate(DETAIL_NAMES):
        parts = ' + '.join(
            f'{TIME_MATRIX[i][j]}x{MACHINE_COST[i]}' for i in range(len(MACHINE_NAMES))
        )
        print(f"  c{j+1} (Деталь {name}) = {parts} = {C_REVENUE[j]:.4g} грн/шт")
    print()

    print("Обмеження (спільні для обох задач):")
    for i, machine in enumerate(MACHINE_NAMES):
        lhs = ' + '.join(f'{TIME_MATRIX[i][j]}*x{j+1}' for j in range(len(DETAIL_NAMES)))
        print(f"  {machine}: {lhs} <= {MACHINE_HOURS[i]}")
    print("  x1, x2, x3 >= 0")
    print()

    print("─" * 70)
    print("  ЗАДАЧА C1: max Z1 = " +
          ' + '.join(f'{C_REVENUE[j]}*x{j+1}' for j in range(3)) + "  (виручка, грн)")
    print("  ЗАДАЧА C2: max Z2 = x1 + x2 + x3  (загальна кількість деталей, шт)")
    print("─" * 70)
    print()


def print_comparison_table(sol1, z1_rev, sol2, z2_qty):
    """
    Порівняльна таблиця двох оптимальних програм.
    sol1 — розв'язок задачі C1, sol2 — розв'язок задачі C2.
    """
    A = np.array(A_UB, dtype=float)
    b = np.array(B_UB, dtype=float)
    c_rev = np.array(C_REVENUE, dtype=float)
    c_qty = np.array(C_QUANTITY, dtype=float)
    s1 = np.array(sol1, dtype=float)
    s2 = np.array(sol2, dtype=float)

    print()
    print("=" * 70)
    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ ДВОХ ОПТИМАЛЬНИХ ПРОГРАМ".center(70))
    print("=" * 70)

    col = 18
    print(f"  {'Показник':<28} {'C1: max виручка':>{col}} {'C2: max кількість':>{col}}")
    print("  " + "─" * (28 + col * 2 + 2))

    for j, name in enumerate(DETAIL_NAMES):
        print(f"  {'x' + str(j+1) + ' (Деталь ' + name + '), шт':<28}"
              f" {s1[j]:>{col}.4f} {s2[j]:>{col}.4f}")

    print("  " + "─" * (28 + col * 2 + 2))

    # Z виручка для обох програм
    z1_on_s1 = float(c_rev @ s1)
    z1_on_s2 = float(c_rev @ s2)
    print(f"  {'Z1 (виручка), грн':<28} {z1_on_s1:>{col}.4f} {z1_on_s2:>{col}.4f}")

    # Z кількість для обох програм
    z2_on_s1 = float(c_qty @ s1)
    z2_on_s2 = float(c_qty @ s2)
    print(f"  {'Z2 (кількість), шт':<28} {z2_on_s1:>{col}.4f} {z2_on_s2:>{col}.4f}")

    print("  " + "─" * (28 + col * 2 + 2))

    # Завантаження верстатів
    for i, machine in enumerate(MACHINE_NAMES):
        used1 = float(A[i] @ s1)
        used2 = float(A[i] @ s2)
        pct1  = 100 * used1 / b[i]
        pct2  = 100 * used2 / b[i]
        print(f"  {machine + ' (год)':<28}"
              f" {used1:>{col-5}.2f} ({pct1:4.1f}%) {used2:>{col-5}.2f} ({pct2:4.1f}%)")

    print("=" * 70)

    # Висновок
    same_program = np.allclose(s1, s2, atol=1e-4)
    print()
    print("ВИСНОВОК".center(70))
    print("─" * 70)
    if same_program:
        print("  Обидві задачі мають ОДНАКОВИЙ оптимальний розв'язок.")
        print("  Максимум виручки та максимум кількості досягаються")
        print("  при одній і тій самій виробничій програмі.")
    else:
        print("  Задачі мають РІЗНІ оптимальні розв'язки:")
        prog1 = ', '.join(
            f'x{j+1}={s1[j]:.2f}' for j in range(len(DETAIL_NAMES)) if s1[j] > 1e-4
        )
        prog2 = ', '.join(
            f'x{j+1}={s2[j]:.2f}' for j in range(len(DETAIL_NAMES)) if s2[j] > 1e-4
        )
        print(f"  C1 (max виручка)   : {prog1}  ->  Z1 = {z1_on_s1:.2f} грн")
        print(f"  C2 (max кількість) : {prog2}  ->  Z2 = {z2_on_s2:.2f} шт")
        print()
        # Пояснення через питому виручку на годину вузького верстата
        bottleneck = int(np.argmin(b))
        print(f"  Вузьке місце: {MACHINE_NAMES[bottleneck]} "
              f"(найменший фонд {b[bottleneck]:.0f} год).")
        print(f"  Питома ефективність на 1 год {MACHINE_NAMES[bottleneck]}:")
        for j, name in enumerate(DETAIL_NAMES):
            t  = TIME_MATRIX[bottleneck][j]
            rv = C_REVENUE[j] / t if t > 1e-10 else 0
            qt = 1.0 / t        if t > 1e-10 else 0
            print(f"    Деталь {name}: виручка {rv:.2f} грн/год | "
                  f"кількість {qt:.2f} шт/год")
        print()
        print("  Деталь A дає найбільшу ВИРУЧКУ на годину Верстату III")
        print("  (25/0.4 = 62.5 грн/год), тому C1 обирає деталь A.")
        print("  Деталь C дає найбільшу КІЛЬКІСТЬ на годину Верстату III")
        print("  (1/0.3 = 3.33 шт/год), тому C2 обирає деталь C.")
    print("─" * 70)


# =============================================================================
# ГОЛОВНА ФУНКЦІЯ
# =============================================================================

def main():
    print_banner()
    print_problem_data()

    # =========================================================================
    # ЗАДАЧА C1: максимізація виручки
    # =========================================================================
    print("+" + "=" * 68 + "+")
    print("|" + " ЗАДАЧА C1: МАКСИМІЗАЦІЯ ВИРУЧКИ ".center(68) + "|")
    print("+" + "=" * 68 + "+")

    # ── Симплекс-метод ────────────────────────────────────────────────────────
    solver1 = SimplexSolver(c=C_REVENUE, A=A_UB, b=B_UB, var_names=VAR_NAMES)
    sol1, z1 = solver1.solve(verbose=True)

    if sol1 is None:
        print("[!] C1: симплекс не знайшов розв'язку:", solver1.status)
        return

    print()
    solver1.check_constraints(verbose=True)

    # ── scipy ─────────────────────────────────────────────────────────────────
    scipy1 = solve_with_scipy(c=C_REVENUE, A_ub=A_UB, b_ub=B_UB,
                               var_names=VAR_NAMES, verbose=True)
    if scipy1['solution'] is not None:
        compare_results(sol1, z1, scipy1['solution'], scipy1['objective'],
                        var_names=VAR_NAMES)

    # ── Звіт C1 ───────────────────────────────────────────────────────────────
    rep1 = ReportGenerator(output_path='results_C1_revenue.txt')
    rep1.add_title('ЗАДАЧА C1: МАКСИМІЗАЦІЯ ВИРУЧКИ')
    rep1.add_initial_data(MACHINE_NAMES, DETAIL_NAMES, TIME_MATRIX,
                          MACHINE_COST, MACHINE_HOURS)
    rep1.add_problem_statement(c=C_REVENUE, A=A_UB, b=B_UB, var_names=VAR_NAMES)
    rep1.add_simplex_iterations(solver1.iterations_log, len(C_REVENUE), VAR_NAMES)
    rep1.add_solution(sol1, z1, VAR_NAMES)
    rep1.add_constraints_check(A_UB, B_UB, sol1, VAR_NAMES)
    if scipy1['solution'] is not None:
        rep1.add_scipy_comparison(sol1, z1,
                                   scipy1['solution'], scipy1['objective'], VAR_NAMES)
    rep1.add_interpretation(sol1, z1, DETAIL_NAMES, MACHINE_NAMES,
                             A_UB, B_UB, C_REVENUE)
    rep1.save()

    # =========================================================================
    # ЗАДАЧА C2: максимізація кількості деталей
    # =========================================================================
    print()
    print("+" + "=" * 68 + "+")
    print("|" + " ЗАДАЧА C2: МАКСИМІЗАЦІЯ КІЛЬКОСТІ ДЕТАЛЕЙ ".center(68) + "|")
    print("+" + "=" * 68 + "+")

    # ── Симплекс-метод ────────────────────────────────────────────────────────
    solver2 = SimplexSolver(c=C_QUANTITY, A=A_UB, b=B_UB, var_names=VAR_NAMES)
    sol2, z2 = solver2.solve(verbose=True)

    if sol2 is None:
        print("[!] C2: симплекс не знайшов розв'язку:", solver2.status)
        return

    print()
    solver2.check_constraints(verbose=True)

    # ── scipy ─────────────────────────────────────────────────────────────────
    scipy2 = solve_with_scipy(c=C_QUANTITY, A_ub=A_UB, b_ub=B_UB,
                               var_names=VAR_NAMES, verbose=True)
    if scipy2['solution'] is not None:
        compare_results(sol2, z2, scipy2['solution'], scipy2['objective'],
                        var_names=VAR_NAMES)

    # ── Звіт C2 ───────────────────────────────────────────────────────────────
    rep2 = ReportGenerator(output_path='results_C2_quantity.txt')
    rep2.add_title('ЗАДАЧА C2: МАКСИМІЗАЦІЯ КІЛЬКОСТІ ДЕТАЛЕЙ')
    rep2.add_initial_data(MACHINE_NAMES, DETAIL_NAMES, TIME_MATRIX,
                          MACHINE_COST, MACHINE_HOURS)
    # Для C2 цільова функція — одиничні коефіцієнти
    rep2.add_problem_statement(c=C_QUANTITY, A=A_UB, b=B_UB, var_names=VAR_NAMES)
    rep2.add_simplex_iterations(solver2.iterations_log, len(C_QUANTITY), VAR_NAMES)
    rep2.add_solution(sol2, z2, VAR_NAMES)
    rep2.add_constraints_check(A_UB, B_UB, sol2, VAR_NAMES)
    if scipy2['solution'] is not None:
        rep2.add_scipy_comparison(sol2, z2,
                                   scipy2['solution'], scipy2['objective'], VAR_NAMES)
    rep2.add_interpretation(sol2, z2, DETAIL_NAMES, MACHINE_NAMES,
                             A_UB, B_UB, C_REVENUE)
    rep2.save()

    # =========================================================================
    # ПОРІВНЯЛЬНА ТАБЛИЦЯ
    # =========================================================================
    print_comparison_table(sol1, z1, sol2, z2)

    # =========================================================================
    # ГРАФІКИ
    # =========================================================================
    chart_paths = build_all_charts(
        A=A_UB, b=B_UB, c=C_REVENUE,
        solution=sol1, obj_value=z1,
        var_names=VAR_NAMES,
        iterations_log=solver1.iterations_log,
        output_dir='.',
        solution2=sol2,
    )

    # =========================================================================
    # ПІДСУМОК
    # =========================================================================
    print()
    print("=" * 70)
    print("ЗБЕРЕЖЕНІ ФАЙЛИ".center(70))
    print("=" * 70)
    print("  results_C1_revenue.txt   — звіт: максимізація виручки")
    print("  results_C2_quantity.txt  — звіт: максимізація кількості")
    for key, path in chart_paths.items():
        print(f"  {path:<35} — графік ({key})")
    print("=" * 70)


if __name__ == '__main__':
    main()
