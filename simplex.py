# simplex.py — Реалізація симплекс-методу для задачі лінійного програмування
# Розв'язується задача максимізації з обмеженнями типу ≤

import numpy as np


class SimplexSolver:
    """
    Клас для покрокового розв'язання задачі лінійного програмування
    симплекс-методом (задача максимізації з обмеженнями ≤).

    Стандартна форма:
        max  Z = c^T x
        при  Ax ≤ b,  x ≥ 0
    """

    def __init__(self, c, A, b, var_names=None):
        """
        Параметри:
            c         : коефіцієнти цільової функції (1D список/масив)
            A         : матриця коефіцієнтів обмежень (2D список/масив)
            b         : права частина обмежень (1D список/масив)
            var_names : назви змінних рішення (необов'язково)
        """
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)

        self.m = len(b)   # кількість обмежень
        self.n = len(c)   # кількість змінних рішення

        # Назви змінних рішення
        if var_names is None:
            self.var_names = [f'x{i + 1}' for i in range(self.n)]
        else:
            self.var_names = list(var_names)

        # Назви всіх змінних (рішення + змінні запасу)
        self.slack_names = [f's{i + 1}' for i in range(self.m)]
        self.all_var_names = self.var_names + self.slack_names

        # Результати
        self.iterations_log = []   # журнал всіх таблиць
        self.status = None         # 'optimal' | 'unbounded' | 'infeasible' | 'max_iter'
        self.optimal_solution = None
        self.optimal_value = None

    # ─────────────────────────────────────────────────────────────────────────
    # Побудова початкової таблиці
    # ─────────────────────────────────────────────────────────────────────────

    def _build_tableau(self):
        """
        Будує початкову симплекс-таблицю.

        Структура таблиці (рядки × стовпці):
            (m+1) × (n + m + 1)
            └ m рядків обмежень + 1 рядок цільової функції (Z-рядок)
            └ n змінних рішення + m змінних запасу + 1 стовпець RHS

        Базисні змінні початково: s1, s2, ..., sm (змінні запасу).
        """
        n_total = self.n + self.m

        tableau = np.zeros((self.m + 1, n_total + 1))

        # Матриця обмежень
        tableau[:self.m, :self.n] = self.A
        # Одинична матриця для змінних запасу
        tableau[:self.m, self.n:n_total] = np.eye(self.m)
        # Права частина (RHS)
        tableau[:self.m, -1] = self.b

        # Z-рядок: зберігаємо (-c), щоб умова оптимальності — всі ≥ 0
        tableau[-1, :self.n] = -self.c

        # Початковий базис: індекси змінних запасу
        basis = list(range(self.n, self.n + self.m))

        return tableau, basis

    # ─────────────────────────────────────────────────────────────────────────
    # Правила вибору опорного елемента
    # ─────────────────────────────────────────────────────────────────────────

    def _find_pivot_col(self, tableau):
        """
        Правило Данцига: обираємо стовпець з найбільш від'ємним
        коефіцієнтом у Z-рядку (вхідна змінна).

        Повертає: індекс стовпця або -1 якщо оптимальний розв'язок знайдено.
        """
        z_row = tableau[-1, :-1]
        min_idx = int(np.argmin(z_row))

        if z_row[min_idx] >= -1e-10:
            return -1   # усі коефіцієнти невід'ємні — оптимум досягнуто

        return min_idx

    def _find_pivot_row(self, tableau, pivot_col):
        """
        Мінімальне відношення θ = RHS / a_ij (тільки для a_ij > 0).
        Визначає вихідну змінну (рядок, який залишає базис).

        Повертає: індекс рядка або -1 якщо задача необмежена.
        """
        ratios = np.full(self.m, np.inf)

        for i in range(self.m):
            if tableau[i, pivot_col] > 1e-10:
                ratios[i] = tableau[i, -1] / tableau[i, pivot_col]

        if np.all(np.isinf(ratios)):
            return -1   # задача необмежена

        return int(np.argmin(ratios))

    # ─────────────────────────────────────────────────────────────────────────
    # Крок симплекс-методу (pivot operation)
    # ─────────────────────────────────────────────────────────────────────────

    def _pivot(self, tableau, pivot_row, pivot_col):
        """
        Виконує одну ітерацію: елементарні рядкові перетворення,
        щоб у стовпці pivot_col усі елементи стали 0, крім рядка pivot_row = 1.
        """
        # Ділимо опорний рядок на опорний елемент
        pivot_val = tableau[pivot_row, pivot_col]
        tableau[pivot_row] = tableau[pivot_row] / pivot_val

        # Обнуляємо решту елементів у опорному стовпці
        n_rows = tableau.shape[0]
        for i in range(n_rows):
            if i != pivot_row and abs(tableau[i, pivot_col]) > 1e-15:
                factor = tableau[i, pivot_col]
                tableau[i] = tableau[i] - factor * tableau[pivot_row]

        return tableau

    # ─────────────────────────────────────────────────────────────────────────
    # Головна функція розв'язання
    # ─────────────────────────────────────────────────────────────────────────

    def solve(self, verbose=True):
        """
        Розв'язання задачі симплекс-методом.

        Параметри:
            verbose : True — виводити покрокові таблиці у консоль

        Повертає:
            (solution, optimal_value) або (None, None) якщо розв'язку немає
        """
        tableau, basis = self._build_tableau()

        if verbose:
            self._print_section_header("СИМПЛЕКС-МЕТОД: ПОКРОКОВИЙ РОЗВ'ЯЗОК")

        # Зберігаємо та виводимо початкову таблицю (ітерація 0)
        self._log(tableau, basis, iteration=0)
        if verbose:
            self._print_tableau(tableau, basis, iteration=0)

        iteration = 1
        MAX_ITER = 100

        while iteration <= MAX_ITER:
            # ── Крок 1: визначити вхідну змінну ────────────────────────────
            pivot_col = self._find_pivot_col(tableau)

            if pivot_col == -1:
                self.status = 'optimal'
                break

            # ── Крок 2: визначити вихідну змінну ───────────────────────────
            pivot_row = self._find_pivot_row(tableau, pivot_col)

            if pivot_row == -1:
                self.status = 'unbounded'
                if verbose:
                    print("\n[!] Задача необмежена — цільова функція не має скінченного максимуму.")
                return None, None

            entering = self.all_var_names[pivot_col]
            leaving  = self.all_var_names[basis[pivot_row]]
            pivot_val = tableau[pivot_row, pivot_col]

            if verbose:
                print(f"\n{'─' * 65}")
                print(f"  Ітерація {iteration}")
                print(f"  Вхідна змінна  : {entering}  (найбільш від'ємний у Z-рядку)")
                print(f"  Вихідна змінна : {leaving}   (мінімальне відношення θ)")
                print(f"  Опорний елемент: {pivot_val:.6f}  "
                      f"(рядок {pivot_row + 1}, стовпець {pivot_col + 1})")

            # ── Крок 3: виконати крок (pivot) ───────────────────────────────
            tableau = self._pivot(tableau, pivot_row, pivot_col)
            basis[pivot_row] = pivot_col

            # Зберігаємо та виводимо таблицю після ітерації
            self._log(tableau, basis, iteration=iteration,
                      entering_name=entering, leaving_name=leaving)
            if verbose:
                self._print_tableau(tableau, basis, iteration=iteration)

            iteration += 1

        else:
            self.status = 'max_iter'
            if verbose:
                print(f"\n[!] Досягнуто максимальну кількість ітерацій ({MAX_ITER}).")
            return None, None

        # ── Витягти оптимальний розв'язок ────────────────────────────────────
        solution = np.zeros(self.n)
        for i, var_idx in enumerate(basis):
            if var_idx < self.n:
                solution[var_idx] = max(0.0, tableau[i, -1])

        self.optimal_solution = solution
        self.optimal_value = float(tableau[-1, -1])

        if verbose:
            self._print_solution()

        return solution, self.optimal_value

    # ─────────────────────────────────────────────────────────────────────────
    # Перевірка обмежень
    # ─────────────────────────────────────────────────────────────────────────

    def check_constraints(self, verbose=True):
        """
        Перевіряє виконання всіх обмежень для знайденого розв'язку.
        Повертає список булевих значень (True = виконано).
        """
        if self.optimal_solution is None:
            raise RuntimeError("Спочатку виконайте solve().")

        results = []
        if verbose:
            print("\nПеревірка виконання обмежень:")

        for i in range(self.m):
            lhs = float(np.dot(self.A[i], self.optimal_solution))
            satisfied = lhs <= self.b[i] + 1e-8
            results.append(satisfied)
            if verbose:
                mark = "OK" if satisfied else "ПОРУШЕНО"
                print(f"  Обмеження {i + 1}: {lhs:.6f} <= {self.b[i]:.4f}  [{mark}]")

        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Допоміжні функції виведення
    # ─────────────────────────────────────────────────────────────────────────

    def _log(self, tableau, basis, iteration,
             entering_name=None, leaving_name=None):
        """Зберігає копію поточної таблиці у журнал.
        entering_name/leaving_name — змінні що увійшли/вийшли з базису
        (None для початкової таблиці ітерації 0).
        """
        self.iterations_log.append({
            'iteration'  : iteration,
            'tableau'    : tableau.copy(),
            'basis'      : basis.copy(),
            'entering'   : entering_name,
            'leaving'    : leaving_name,
        })

    def _print_section_header(self, title):
        width = 65
        print()
        print("=" * width)
        padding = (width - len(title)) // 2
        print(" " * padding + title)
        print("=" * width)

    def _print_tableau(self, tableau, basis, iteration):
        """Виводить симплекс-таблицю у форматованому вигляді."""
        n_total = self.n + self.m
        col_w = 10   # ширина числового стовпця

        label = ("Початкова симплекс-таблиця"
                 if iteration == 0
                 else f"Таблиця після ітерації {iteration}")
        print(f"\n{label}:")

        # ── Заголовок ────────────────────────────────────────────────────────
        header = f"{'Базис':>6} |"
        for name in self.all_var_names:
            header += f"{name:>{col_w}}"
        header += f" | {'RHS':>{col_w}}"
        sep = "─" * len(header)

        print(header)
        print(sep)

        # ── Рядки обмежень ───────────────────────────────────────────────────
        for i in range(self.m):
            row = f"{self.all_var_names[basis[i]]:>6} |"
            for j in range(n_total):
                row += f"{tableau[i, j]:>{col_w}.4f}"
            row += f" | {tableau[i, -1]:>{col_w}.4f}"
            print(row)

        print(sep)

        # ── Z-рядок ──────────────────────────────────────────────────────────
        z_line = f"{'Z':>6} |"
        for j in range(n_total):
            z_line += f"{tableau[-1, j]:>{col_w}.4f}"
        z_line += f" | {tableau[-1, -1]:>{col_w}.4f}"
        print(z_line)

    def _print_solution(self):
        """Виводить знайдений оптимальний розв'язок."""
        self._print_section_header("ОПТИМАЛЬНИЙ РОЗВ'ЯЗОК (симплекс-метод)")
        for name, val in zip(self.var_names, self.optimal_solution):
            print(f"  {name} = {val:.6f}")
        print(f"\n  Максимальне значення цільової функції:")
        print(f"  Z = {self.optimal_value:.6f}")
        print("=" * 65)
