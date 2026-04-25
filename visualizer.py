cla# visualizer.py — Графічна частина: область допустимих розв'язків, діаграми

import numpy as np
import matplotlib
matplotlib.use('Agg')   # без відображення вікна (для CI/серверів); змініть на 'TkAgg' для GUI
import matplotlib.pyplot as plt
import os


# ─────────────────────────────────────────────────────────────────────────────
# 1. Графік допустимої області (2D проекція при x2 = 0)
# ─────────────────────────────────────────────────────────────────────────────

def plot_feasible_region_2d(A, b, c, solution, solution2=None,
                            save_path='feasible_region.png'):
    """
    2D проекція допустимої області (x1–x3, при x2=0).
    Якщо передано solution2 — відображає обидві оптимальні точки.

    Параметри:
        A         : матриця обмежень 3×3
        b         : права частина обмежень
        c         : коефіцієнти цільової функції C1 (виручка)
        solution  : оптимум C1 [x1, x2, x3]
        solution2 : оптимум C2 [x1, x2, x3] (необов'язково)
        save_path : шлях збереження
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)
    sol1 = np.array(solution, dtype=float)

    x1_max = 180
    x1_vals = np.linspace(0, x1_max, 500)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#FDFEFE')

    line_colors = ['#E74C3C', '#2980B9', '#27AE60']
    labels = ['Верстат I', 'Верстат II', 'Верстат III']

    # Межі допустимої області
    for i in range(3):
        a1, a3 = A[i, 0], A[i, 2]
        if abs(a3) > 1e-10:
            x3_bound = (b[i] - a1 * x1_vals) / a3
            ax.plot(x1_vals, x3_bound, color=line_colors[i], linewidth=2.2,
                    label=f'{labels[i]}: {a1}x₁+{a3}x₃≤{b[i]:.0f}')

    # Заштрихована допустима область
    x1_fill = np.linspace(0, x1_max, 400)
    x3_upper = np.full_like(x1_fill, np.inf)
    for i in range(3):
        a1, a3 = A[i, 0], A[i, 2]
        if a3 > 1e-10:
            x3_upper = np.minimum(x3_upper, (b[i] - a1 * x1_fill) / a3)
        elif a1 > 1e-10:
            x3_upper[x1_fill > b[i] / a1] = 0
    x3_upper = np.maximum(x3_upper, 0)
    ax.fill_between(x1_fill, 0, x3_upper, where=(x3_upper >= 0),
                    alpha=0.15, color='#3498DB', label='Допустима область (x₂=0)')

    # Контури цільової функції C1 (виручка)
    Z1 = c[0] * sol1[0] + c[2] * sol1[2]
    for z_level in [Z1 * 0.5, Z1 * 0.75, Z1]:
        if abs(c[2]) > 1e-10:
            x3_iso = (z_level - c[0] * x1_vals) / c[2]
            style = '--' if z_level < Z1 else '-.'
            alpha = 0.35 if z_level < Z1 else 0.75
            lbl = f'Z₁={z_level:.0f} грн' if z_level == Z1 else None
            ax.plot(x1_vals, x3_iso, linestyle=style, color='#8E44AD',
                    linewidth=1.3, alpha=alpha, label=lbl)

    # Оптимум C1
    ax.scatter([sol1[0]], [sol1[2]], color='#C0392B', s=140, zorder=11,
               label=f'C1 оптимум: x₁={sol1[0]:.2f}, x₃={sol1[2]:.2f}')
    ax.annotate(f'C1\nx₁={sol1[0]:.1f}\nx₃={sol1[2]:.1f}',
                xy=(sol1[0], sol1[2]),
                xytext=(sol1[0] + 6, sol1[2] + 12),
                fontsize=9, color='#C0392B', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.4))

    # Оптимум C2 (якщо переданий і відрізняється від C1)
    if solution2 is not None:
        sol2 = np.array(solution2, dtype=float)
        if not np.allclose(sol1, sol2, atol=1e-3):
            ax.scatter([sol2[0]], [sol2[2]], color='#27AE60', s=140, zorder=11,
                       marker='D',
                       label=f'C2 оптимум: x₁={sol2[0]:.2f}, x₃={sol2[2]:.2f}')
            ax.annotate(f'C2\nx₁={sol2[0]:.1f}\nx₃={sol2[2]:.1f}',
                        xy=(sol2[0], sol2[2]),
                        xytext=(sol2[0] + 6, sol2[2] - 20),
                        fontsize=9, color='#1A7A4A', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='#1A7A4A', lw=1.4))

    ax.set_xlim(-2, x1_max)
    ax.set_ylim(-2, 175)
    ax.set_xlabel('x₁ (Деталь A)', fontsize=12)
    ax.set_ylabel('x₃ (Деталь C)', fontsize=12)
    ax.set_title('Допустима область (проекція x₁–x₃, при x₂=0)\n'
                 'C1 = max виручки,  C2 = max кількості',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axvline(0, color='black', linewidth=0.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Графік допустимої області збережено: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Стовпчаста діаграма оптимального рішення
# ─────────────────────────────────────────────────────────────────────────────

def plot_solution_bars(solution, obj_value, c_obj, var_names=None, save_path='solution_bars.png'):
    """
    Стовпчаста діаграма: кількість деталей кожного типу та внесок у Z.

    Параметри:
        solution  : масив [x1, x2, x3]
        obj_value : значення цільової функції Z
        c_obj     : коефіцієнти цільової функції [c1, c2, c3]
        var_names : назви змінних
        save_path : шлях збереження
    """
    if var_names is None:
        var_names = [f'x{i + 1}' for i in range(len(solution))]

    detail_labels = ['Деталь A (x₁)', 'Деталь B (x₂)', 'Деталь C (x₃)']
    bar_colors    = ['#3498DB', '#E74C3C', '#2ECC71']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor('#F8F9FA')

    # ── Ліва діаграма: кількість деталей ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor('#FDFEFE')
    bars = ax1.bar(detail_labels, solution, color=bar_colors,
                   edgecolor='white', linewidth=1.5, width=0.5)

    for bar, val in zip(bars, solution):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(solution) * 0.02,
                 f'{val:.2f}', ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color='#2C3E50')

    ax1.set_title('Оптимальна виробнича програма', fontsize=13, fontweight='bold', pad=10)
    ax1.set_ylabel('Кількість деталей (шт)', fontsize=11)
    ax1.set_ylim(0, max(solution) * 1.2 + 5)
    ax1.grid(axis='y', alpha=0.35)
    ax1.spines[['top', 'right']].set_visible(False)

    # ── Права кругова діаграма: структура Z ──────────────────────────────────
    # Використовуємо передані коефіцієнти цільової функції
    contributions = [c_obj[i] * solution[i] for i in range(len(solution))]

    ax2 = axes[1]
    ax2.set_facecolor('#FDFEFE')

    # Якщо всі внески нульові — показати заглушку
    if sum(contributions) < 1e-6:
        ax2.text(0.5, 0.5, 'Z = 0', ha='center', va='center',
                 transform=ax2.transAxes, fontsize=14)
    else:
        non_zero = [(label, val, color)
                    for label, val, color in zip(detail_labels, contributions, bar_colors)
                    if val > 1e-6]
        if non_zero:
            labels_nz, vals_nz, colors_nz = zip(*non_zero)
            wedges, texts, autotexts = ax2.pie(
                vals_nz,
                labels=labels_nz,
                colors=colors_nz,
                autopct='%1.1f%%',
                startangle=140,
                textprops={'fontsize': 10},
                pctdistance=0.75,
                wedgeprops={'edgecolor': 'white', 'linewidth': 2}
            )
            for at in autotexts:
                at.set_fontweight('bold')
                at.set_color('white')

    ax2.set_title(f'Структура виручки Z = {obj_value:.2f} грн',
                  fontsize=13, fontweight='bold', pad=10)

    plt.suptitle('Результати оптимізації виробничої програми',
                 fontsize=14, fontweight='bold', color='#2C3E50', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Діаграму розв'язку збережено: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Динаміка Z по ітераціях симплекс-методу
# ─────────────────────────────────────────────────────────────────────────────

def plot_simplex_progress(iterations_log, save_path='simplex_progress.png'):
    """
    Графік зростання значення цільової функції Z по ітераціях.

    Параметри:
        iterations_log : список словників з журналу SimplexSolver
        save_path      : шлях збереження
    """
    iters = [entry['iteration'] for entry in iterations_log]
    z_vals = [entry['tableau'][-1, -1] for entry in iterations_log]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#FDFEFE')

    ax.plot(iters, z_vals, marker='o', color='#2980B9',
            linewidth=2.5, markersize=9, markerfacecolor='#E74C3C',
            markeredgecolor='white', markeredgewidth=1.5)

    for i, (x, y) in enumerate(zip(iters, z_vals)):
        ax.annotate(f'{y:.1f}', xy=(x, y),
                    xytext=(0, 10), textcoords='offset points',
                    ha='center', fontsize=10, fontweight='bold', color='#2C3E50')

    ax.set_xticks(iters)
    ax.set_xticklabels([f'Ітерація {k}' if k > 0 else 'Початок' for k in iters],
                       rotation=15, fontsize=9)
    ax.set_ylabel('Значення Z', fontsize=12)
    ax.set_title('Динаміка цільової функції по ітераціях симплекс-методу',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.35)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Графік прогресу Z збережено: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Публічна функція: побудувати всі графіки
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison_bars(sol1, z1_rev, sol2, z2_qty, c_revenue,
                         var_names=None, save_path='comparison.png'):
    """
    Групована діаграма: порівняння двох оптимальних програм (C1 і C2).

    Параметри:
        sol1      : розв'язок C1 (max виручка)
        z1_rev    : значення виручки C1
        sol2      : розв'язок C2 (max кількість)
        z2_qty    : значення кількості C2
        c_revenue : коефіцієнти виручки (для обчислення внеску)
        var_names : назви змінних
        save_path : шлях збереження
    """
    if var_names is None:
        var_names = [f'x{i+1}' for i in range(len(sol1))]

    n = len(sol1)
    detail_labels = [f'Деталь {v[-1].upper()} ({v})' for v in var_names]
    bar_colors_c1 = ['#2980B9', '#E74C3C', '#2ECC71']
    bar_colors_c2 = ['#5DADE2', '#F1948A', '#82E0AA']

    x = np.arange(n)
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor('#F8F9FA')

    # ── Ліва: кількість деталей по програмах ──────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor('#FDFEFE')
    bars1 = ax1.bar(x - width/2, sol1, width, label='C1: max виручка',
                    color=bar_colors_c1, edgecolor='white', linewidth=1.2)
    bars2 = ax1.bar(x + width/2, sol2, width, label='C2: max кількість',
                    color=bar_colors_c2, edgecolor='white', linewidth=1.2,
                    hatch='//')

    y_max = max(max(sol1), max(sol2))
    for bar, val in zip(list(bars1) + list(bars2), list(sol1) + list(sol2)):
        if val > 1e-4:
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + y_max * 0.02,
                     f'{val:.1f}', ha='center', va='bottom',
                     fontsize=10, fontweight='bold', color='#2C3E50')

    ax1.set_xticks(x)
    ax1.set_xticklabels(detail_labels, fontsize=10)
    ax1.set_ylabel('Кількість деталей (шт)', fontsize=11)
    ax1.set_title('Виробнича програма', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, y_max * 1.25 + 5)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.35)
    ax1.spines[['top', 'right']].set_visible(False)

    # ── Права: порівняння Z-показників ────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor('#FDFEFE')

    c_rev = np.array(c_revenue, dtype=float)
    # Виручка обох програм
    rev_c1 = float(c_rev @ np.array(sol1))
    rev_c2 = float(c_rev @ np.array(sol2))
    # Кількість обох програм
    qty_c1 = float(sum(sol1))
    qty_c2 = float(sum(sol2))

    metrics   = ['Виручка C1\n(грн)', 'Виручка C2\n(грн)',
                 'Кількість C1\n(шт)', 'Кількість C2\n(шт)']
    values    = [rev_c1, rev_c2, qty_c1, qty_c2]
    m_colors  = ['#2980B9', '#5DADE2', '#27AE60', '#82E0AA']

    bars_m = ax2.bar(metrics, values, color=m_colors, edgecolor='white',
                     linewidth=1.5, width=0.55)
    for bar, val in zip(bars_m, values):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(values) * 0.02,
                 f'{val:.1f}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#2C3E50')

    ax2.set_title('Значення цільових функцій', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, max(values) * 1.25)
    ax2.grid(axis='y', alpha=0.35)
    ax2.spines[['top', 'right']].set_visible(False)

    plt.suptitle('Порівняння: C1 (max виручка) vs C2 (max кількість)',
                 fontsize=13, fontweight='bold', color='#2C3E50', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Порівняльну діаграму збережено: {save_path}")


def build_all_charts(A, b, c, solution, obj_value, var_names, iterations_log,
                     output_dir='.', solution2=None):
    """
    Будує і зберігає всі графіки.
    solution2 — оптимум C2 (max кількість); якщо передано, додається на графіки.

    Повертає словник {назва: шлях_файлу}.
    """
    paths = {
        'feasible'   : os.path.join(output_dir, 'feasible_region.png'),
        'bars_c1'    : os.path.join(output_dir, 'solution_bars.png'),
        'progress'   : os.path.join(output_dir, 'simplex_progress.png'),
    }
    if solution2 is not None:
        paths['comparison'] = os.path.join(output_dir, 'comparison.png')

    print("\nПобудова графіків...")
    plot_feasible_region_2d(A, b, c, solution, solution2=solution2,
                            save_path=paths['feasible'])
    plot_solution_bars(solution, obj_value, c_obj=c, var_names=var_names,
                       save_path=paths['bars_c1'])
    if iterations_log:
        plot_simplex_progress(iterations_log, save_path=paths['progress'])
    if solution2 is not None:
        plot_comparison_bars(solution, obj_value, solution2,
                             float(sum(solution2)),
                             c_revenue=c, var_names=var_names,
                             save_path=paths['comparison'])

    return paths
