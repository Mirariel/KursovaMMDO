# solver.py — Автоматичний розв'язок задачі лінійного програмування через scipy
# Використовується для перевірки результатів ручного симплекс-методу

import numpy as np
from scipy.optimize import linprog


def solve_with_scipy(c, A_ub, b_ub, var_names=None, verbose=True):
    """
    Розв'язує задачу максимізації лінійного програмування через scipy.optimize.linprog.

    Увага: linprog виконує мінімізацію, тому цільова функція подається зі зміненим знаком:
        max Z = c^T x  ≡  min (-c)^T x

    Параметри:
        c        : коефіцієнти цільової функції (максимізація)
        A_ub     : матриця обмежень (≤)
        b_ub     : права частина обмежень
        var_names: назви змінних (необов'язково)
        verbose  : виводити результат у консоль

    Повертає:
        dict із ключами: 'solution', 'objective', 'status', 'message'
    """
    c_arr = np.array(c, dtype=float)
    A_arr = np.array(A_ub, dtype=float)
    b_arr = np.array(b_ub, dtype=float)
    n = len(c_arr)

    if var_names is None:
        var_names = [f'x{i + 1}' for i in range(n)]

    # linprog мінімізує, тому передаємо -c
    result = linprog(
        c=-c_arr,           # перетворення max → min
        A_ub=A_arr,
        b_ub=b_arr,
        bounds=[(0, None)] * n,   # x_i >= 0
        method='highs'            # сучасний солвер (рекомендований)
    )

    if result.success:
        solution = result.x
        obj_value = -result.fun   # повертаємо значення для максимізації

        output = {
            'solution': solution,
            'objective': obj_value,
            'status': 'optimal',
            'message': result.message,
        }

        if verbose:
            _print_scipy_result(var_names, solution, obj_value)

    else:
        output = {
            'solution': None,
            'objective': None,
            'status': 'failed',
            'message': result.message,
        }

        if verbose:
            print(f"\n[scipy] Задачу не розв'язано: {result.message}")

    return output


def compare_results(manual_sol, manual_val, scipy_sol, scipy_val, var_names=None, tol=1e-4):
    """
    Порівнює результати ручного симплекс-методу та scipy.

    Параметри:
        manual_sol : масив розв'язку ручного методу
        manual_val : значення Z ручного методу
        scipy_sol  : масив розв'язку scipy
        scipy_val  : значення Z scipy
        var_names  : назви змінних
        tol        : допустима похибка для порівняння

    Виводить таблицю порівняння та повідомлення про збіг результатів.
    """
    n = len(manual_sol)
    if var_names is None:
        var_names = [f'x{i + 1}' for i in range(n)]

    print()
    print("=" * 65)
    print(" " * 10 + "ПОРІВНЯННЯ РЕЗУЛЬТАТІВ: симплекс vs scipy")
    print("=" * 65)

    col_w = 16
    header = f"{'Змінна':>8} | {'Симплекс-метод':>{col_w}} | {'scipy (HiGHS)':>{col_w}} | {'Збіг':>6}"
    sep = "─" * len(header)
    print(header)
    print(sep)

    all_match = True
    for i in range(n):
        match = abs(manual_sol[i] - scipy_sol[i]) < tol
        if not match:
            all_match = False
        mark = "ТАК" if match else "НІ !"
        print(f"  {var_names[i]:>6} | {manual_sol[i]:>{col_w}.6f} | {scipy_sol[i]:>{col_w}.6f} | {mark:>6}")

    print(sep)

    z_match = abs(manual_val - scipy_val) < tol
    if not z_match:
        all_match = False
    mark = "ТАК" if z_match else "НІ !"
    print(f"  {'Z':>6} | {manual_val:>{col_w}.6f} | {scipy_val:>{col_w}.6f} | {mark:>6}")

    print(sep)

    if all_match:
        print("\n  Результати збігаються з точністю до", tol)
    else:
        print("\n  [!] Є розбіжності між методами — перевірте реалізацію.")

    print("=" * 65)

    return all_match


# ─────────────────────────────────────────────────────────────────────────────
# Допоміжна функція виведення
# ─────────────────────────────────────────────────────────────────────────────

def _print_scipy_result(var_names, solution, obj_value):
    """Форматований вивід результату scipy."""
    width = 65
    print()
    print("=" * width)
    print(" " * 12 + "АВТОМАТИЧНИЙ РОЗВ'ЯЗОК (scipy / HiGHS)")
    print("=" * width)
    for name, val in zip(var_names, solution):
        print(f"  {name} = {val:.6f}")
    print(f"\n  Максимальне значення цільової функції:")
    print(f"  Z = {obj_value:.6f}")
    print("=" * width)
