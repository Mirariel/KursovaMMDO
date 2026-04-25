# report_generator.py — Генерація текстового звіту у файл results.txt

import numpy as np
from datetime import datetime


class ReportGenerator:
    """
    Клас для формування та збереження текстового звіту
    про розв'язання задачі лінійного програмування.
    """

    def __init__(self, output_path='results.txt'):
        self.output_path = output_path
        self._lines = []   # буфер рядків звіту

    # ─────────────────────────────────────────────────────────────────────────
    # Методи наповнення звіту
    # ─────────────────────────────────────────────────────────────────────────

    def add_title(self, title, level=1):
        """Додає заголовок відповідного рівня."""
        if level == 1:
            sep = '=' * 70
            self._lines += [sep, title.center(70), sep, '']
        elif level == 2:
            sep = '─' * 70
            self._lines += [sep, title, sep, '']
        else:
            self._lines += [f'  *** {title} ***', '']

    def add_line(self, text=''):
        """Додає один рядок."""
        self._lines.append(text)

    def add_lines(self, lines):
        """Додає список рядків."""
        self._lines.extend(lines)
        self._lines.append('')

    def add_problem_statement(self, c, A, b, var_names=None):
        """Секція: умова задачі."""
        n = len(c)
        m = len(b)
        if var_names is None:
            var_names = [f'x{i + 1}' for i in range(n)]

        self.add_title('УМОВА ЗАДАЧІ', level=2)

        # Цільова функція
        self.add_line('Цільова функція (максимізація):')
        terms = ' + '.join(f'{c[i]:.4g}·{var_names[i]}' for i in range(n))
        self.add_line(f'  Z = {terms}  →  max')
        self.add_line()

        # Обмеження
        self.add_line('Обмеження:')
        for i in range(m):
            lhs = ' + '.join(f'{A[i][j]:.4g}·{var_names[j]}' for j in range(n))
            self.add_line(f'  ({i + 1})  {lhs}  ≤  {b[i]:.4g}')
        self.add_line()

        # Умова невід'ємності
        non_neg = ', '.join(f'{name} ≥ 0' for name in var_names)
        self.add_line(f'  {non_neg}')
        self.add_line()

    def add_initial_data(self, machines, details, time_matrix, machine_cost, machine_hours):
        """Секція: таблиця вихідних даних виробничої задачі."""
        self.add_title('ВИХІДНІ ДАНІ', level=2)
        w = 12
        header = f"{'Верстат':>10} | " + ' '.join(f"{'Деталь ' + d:>{w}}" for d in details)
        header += f" | {'Вартість год':>{w}} | {'Макс. час':>{w}}"
        sep = '─' * len(header)
        self.add_line(header)
        self.add_line(sep)
        for i, machine in enumerate(machines):
            row = f"{machine:>10} | "
            row += ' '.join(f"{time_matrix[i][j]:>{w}.2f}" for j in range(len(details)))
            row += f" | {machine_cost[i]:>{w}.2f} | {machine_hours[i]:>{w}.2f}"
            self.add_line(row)
        self.add_line()

    def add_simplex_iterations(self, iterations_log, n_vars, var_names=None):
        """Секція: покрокові симплекс-таблиці."""
        self.add_title('ПОКРОКОВІ СИМПЛЕКС-ТАБЛИЦІ', level=2)

        m = len(iterations_log[0]['basis'])
        slack_names = [f's{i + 1}' for i in range(m)]
        if var_names is None:
            var_names = [f'x{i + 1}' for i in range(n_vars)]
        all_names = var_names + slack_names
        n_total = len(all_names)
        col_w = 11

        for entry in iterations_log:
            it_num = entry['iteration']
            tableau = entry['tableau']
            basis = entry['basis']

            label = ('Початкова таблиця' if it_num == 0
                     else f'Таблиця після ітерації {it_num}')
            self.add_line(label + ':')

            # Заголовок
            header = f"{'Базис':>7} |"
            for name in all_names:
                header += f"{name:>{col_w}}"
            header += f" | {'RHS':>{col_w}}"
            sep = '─' * len(header)
            self.add_line(header)
            self.add_line(sep)

            # Рядки обмежень
            for i in range(m):
                row = f"{all_names[basis[i]]:>7} |"
                for j in range(n_total):
                    row += f"{tableau[i, j]:>{col_w}.4f}"
                row += f" | {tableau[i, -1]:>{col_w}.4f}"
                self.add_line(row)

            self.add_line(sep)

            # Z-рядок
            z_line = f"{'Z':>7} |"
            for j in range(n_total):
                z_line += f"{tableau[-1, j]:>{col_w}.4f}"
            z_line += f" | {tableau[-1, -1]:>{col_w}.4f}"
            self.add_line(z_line)
            self.add_line()

    def add_solution(self, solution, obj_value, var_names=None):
        """Секція: оптимальний розв'язок."""
        self.add_title('ОПТИМАЛЬНИЙ РОЗВ\'ЯЗОК', level=2)
        n = len(solution)
        if var_names is None:
            var_names = [f'x{i + 1}' for i in range(n)]

        for name, val in zip(var_names, solution):
            self.add_line(f'  {name} = {val:.6f}')
        self.add_line()
        self.add_line(f'  Z (максимальна виручка) = {obj_value:.6f} грн')
        self.add_line()

    def add_constraints_check(self, A, b, solution, var_names=None):
        """Секція: перевірка виконання обмежень."""
        self.add_title('ПЕРЕВІРКА ВИКОНАННЯ ОБМЕЖЕНЬ', level=2)
        A_arr = np.array(A, dtype=float)
        b_arr = np.array(b, dtype=float)
        sol_arr = np.array(solution, dtype=float)

        all_ok = True
        for i in range(len(b)):
            lhs = float(np.dot(A_arr[i], sol_arr))
            slack = b_arr[i] - lhs
            satisfied = lhs <= b_arr[i] + 1e-8
            if not satisfied:
                all_ok = False
            mark = 'OK' if satisfied else 'ПОРУШЕНО!'
            self.add_line(
                f"  Обмеження {i + 1}: {lhs:>10.6f} ≤ {b_arr[i]:>6.2f}"
                f"  (залишок = {slack:.6f})  [{mark}]"
            )

        self.add_line()
        if all_ok:
            self.add_line('  Всі обмеження виконані.')
        else:
            self.add_line('  [!] Є порушені обмеження!')
        self.add_line()

    def add_scipy_comparison(self, manual_sol, manual_val,
                             scipy_sol, scipy_val, var_names=None):
        """Секція: порівняння ручного і автоматичного методів."""
        self.add_title('ПОРІВНЯННЯ: СИМПЛЕКС vs SCIPY', level=2)
        n = len(manual_sol)
        if var_names is None:
            var_names = [f'x{i + 1}' for i in range(n)]

        col_w = 16
        header = f"{'Змінна':>8} | {'Симплекс-метод':>{col_w}} | {'scipy (HiGHS)':>{col_w}} | {'Збіг':>6}"
        sep = '─' * len(header)
        self.add_line(header)
        self.add_line(sep)

        for i in range(n):
            match = abs(manual_sol[i] - scipy_sol[i]) < 1e-4
            mark = 'ТАК' if match else 'НІ!'
            self.add_line(
                f"  {var_names[i]:>6} | {manual_sol[i]:>{col_w}.6f}"
                f" | {scipy_sol[i]:>{col_w}.6f} | {mark:>6}"
            )

        self.add_line(sep)
        z_match = abs(manual_val - scipy_val) < 1e-4
        mark = 'ТАК' if z_match else 'НІ!'
        self.add_line(
            f"  {'Z':>6} | {manual_val:>{col_w}.6f}"
            f" | {scipy_val:>{col_w}.6f} | {mark:>6}"
        )
        self.add_line()

    def add_interpretation(self, solution, obj_value, detail_names, machine_names,
                           A, b, c_coeff):
        """Секція: економічна інтерпретація результатів."""
        self.add_title('ЕКОНОМІЧНА ІНТЕРПРЕТАЦІЯ', level=2)

        sol = np.array(solution)
        A_arr = np.array(A)
        b_arr = np.array(b)

        self.add_line('Оптимальна виробнича програма:')
        for name, val in zip(detail_names, solution):
            self.add_line(f'  Деталь {name}: {val:.2f} шт.')
        self.add_line()
        self.add_line(f'Максимальна виручка: {obj_value:.2f} грн')
        self.add_line()

        self.add_line('Завантаження верстатів:')
        for i, mname in enumerate(machine_names):
            used = float(np.dot(A_arr[i], sol))
            pct = 100 * used / b_arr[i] if b_arr[i] > 0 else 0
            self.add_line(
                f'  {mname}: використано {used:.2f} год з {b_arr[i]:.2f} год ({pct:.1f}%)'
            )
        self.add_line()

        self.add_line('Внесок кожної деталі у виручку:')
        for i, name in enumerate(detail_names):
            contrib = c_coeff[i] * solution[i]
            pct = 100 * contrib / obj_value if obj_value > 1e-6 else 0
            self.add_line(f'  Деталь {name}: {contrib:.2f} грн ({pct:.1f}%)')
        self.add_line()

    # ─────────────────────────────────────────────────────────────────────────
    # Запис у файл
    # ─────────────────────────────────────────────────────────────────────────

    def save(self):
        """Записує зібраний звіт у файл."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        with open(self.output_path, 'w', encoding='utf-8') as f:
            f.write('=' * 70 + '\n')
            f.write('  ЗВІТ: Оптимізація виробничої програми\n')
            f.write(f'  Дата формування: {timestamp}\n')
            f.write('=' * 70 + '\n\n')
            for line in self._lines:
                f.write(line + '\n')

        print(f"\n  Звіт збережено: {self.output_path}")
        return self.output_path

    def print_to_console(self):
        """Виводить звіт у консоль."""
        for line in self._lines:
            print(line)
