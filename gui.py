# gui.py — Графічний інтерфейс для симплекс-методу (tkinter)
# Запуск: python gui.py

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import numpy as np
import sys
import io
import re
from datetime import datetime

from simplex import SimplexSolver

# ─────────────────────────────────────────────────────────────────────────────
# Константи за замовчуванням (дані з умови задачі)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_TIME = [
    [0.3, 0.1, 0.2],
    [0.5, 0.2, 0.4],
    [0.4, 0.5, 0.3],
]
DEFAULT_COST  = [30, 20, 15]
DEFAULT_HOURS = [50, 60, 40]

DETAIL_NAMES  = ['A', 'B', 'C']
MACHINE_NAMES = ['I', 'II', 'III']
VAR_NAMES     = ['x1', 'x2', 'x3']

# Кольорова схема
CLR_BG        = '#F0F4F8'
CLR_PANEL     = '#FFFFFF'
CLR_ACCENT    = '#2C3E50'
CLR_BTN       = '#1565C0'          # req 7
CLR_BTN_HOVER = '#0D47A1'
CLR_OK        = '#1A7A4A'
CLR_ERR       = '#C0392B'
CLR_MONO      = '#1B2631'
CLR_SEP       = '#CFD8DC'          # req 7 — тонкий розподільник
FONT_MAIN     = ('Segoe UI', 10)
FONT_BOLD     = ('Segoe UI', 10, 'bold')
FONT_TITLE    = ('Segoe UI', 13, 'bold')
FONT_MONO     = ('Courier New', 9)
FONT_RES      = ('Segoe UI', 13, 'bold')   # req 7 — великий шрифт результатів
FONT_RES_LBL  = ('Segoe UI', 11)


# =============================================================================
class SimplexApp(tk.Tk):
    """Головне вікно програми."""

    def __init__(self):
        super().__init__()
        self.title("Симплекс-метод — Оптимізація виробничої програми")
        self.configure(bg=CLR_BG)
        self.minsize(1050, 680)
        self._configure_style()

        # Стан порівняльної таблиці (req 6)
        self._cmp = {'C1': None, 'C2': None}   # {task: (solution, z, n_iter)}

        self._build_ui()
        self.update_idletasks()
        w, h = 1200, 750
        x = (self.winfo_screenwidth()  - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f'{w}x{h}+{x}+{y}')

    # ─────────────────────────────────────────────────────────────────────────
    # Стилі ttk
    # ─────────────────────────────────────────────────────────────────────────

    def _configure_style(self):
        s = ttk.Style(self)
        s.theme_use('clam')
        s.configure('TFrame',       background=CLR_BG)
        s.configure('TLabelframe',  background=CLR_PANEL, relief='groove')
        s.configure('TLabelframe.Label', background=CLR_PANEL,
                    font=FONT_BOLD, foreground=CLR_ACCENT)
        s.configure('TLabel',       background=CLR_PANEL, font=FONT_MAIN)
        s.configure('TEntry',       font=FONT_MAIN, padding=3)
        s.configure('TRadiobutton', background=CLR_PANEL, font=FONT_MAIN)
        s.configure('TSeparator',   background=CLR_SEP)
        s.configure('Accent.TButton',
                    font=('Segoe UI', 11, 'bold'),
                    foreground='white',
                    background=CLR_BTN,
                    padding=(16, 8))
        s.map('Accent.TButton',
              background=[('active', CLR_BTN_HOVER), ('pressed', '#0A3880')])
        s.configure('Reset.TButton',
                    font=FONT_MAIN, foreground=CLR_ACCENT,
                    background='#ECF0F1', padding=(8, 4))
        s.configure('Save.TButton',
                    font=FONT_MAIN, foreground='white',
                    background='#546E7A', padding=(8, 4))
        s.map('Save.TButton',
              background=[('active', '#37474F'), ('pressed', '#263238')])
        # Treeview для порівняльної таблиці
        s.configure('Cmp.Treeview',
                    font=FONT_MAIN, rowheight=22,
                    background=CLR_PANEL, fieldbackground=CLR_PANEL)
        s.configure('Cmp.Treeview.Heading',
                    font=FONT_BOLD, background='#E3F2FD')

    # ─────────────────────────────────────────────────────────────────────────
    # Побудова інтерфейсу
    # ─────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Заголовок
        hdr = tk.Frame(self, bg=CLR_ACCENT)
        hdr.pack(fill='x', side='top')
        tk.Label(hdr,
                 text="  Оптимізація виробничої програми — Симплекс-метод",
                 bg=CLR_ACCENT, fg='white',
                 font=FONT_TITLE, pady=10).pack(side='left')

        # Статус-бар (внизу) — ліворуч статус, праворуч відповідь
        statusbar = tk.Frame(self, bg='#D5D8DC')
        statusbar.pack(fill='x', side='bottom', pady=(2, 0))

        self._status_var = tk.StringVar(value="Введіть дані та натисніть «Розв'язати»")
        self._status_lbl = tk.Label(
            statusbar, textvariable=self._status_var,
            bg='#D5D8DC', fg=CLR_ACCENT,
            font=('Segoe UI', 9), anchor='w', padx=8)
        self._status_lbl.pack(side='left', fill='x', expand=True)

        self._answer_var = tk.StringVar(value="")
        self._answer_lbl = tk.Label(
            statusbar, textvariable=self._answer_var,
            bg='#D5D8DC', fg='#1A5276',
            font=('Segoe UI', 9, 'bold'), anchor='e', padx=12)
        self._answer_lbl.pack(side='right')

        # Основна область
        body = ttk.Frame(self, padding=(10, 8))
        body.pack(fill='both', expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # Ліва панель (вхідні дані) — з прокруткою
        left_outer = ttk.LabelFrame(body, text=" Вхідні дані ", padding=(4, 4))
        left_outer.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        left_outer.rowconfigure(0, weight=1)
        left_outer.columnconfigure(0, weight=1)

        self._left_canvas = tk.Canvas(
            left_outer, bg=CLR_PANEL, highlightthickness=0, bd=0)
        left_vsb = ttk.Scrollbar(
            left_outer, orient='vertical', command=self._left_canvas.yview)
        self._left_canvas.configure(yscrollcommand=left_vsb.set)
        self._left_canvas.grid(row=0, column=0, sticky='nsew')
        left_vsb.grid(row=0, column=1, sticky='ns')

        left_inner = tk.Frame(self._left_canvas, bg=CLR_PANEL, padx=8, pady=4)
        self._left_win = self._left_canvas.create_window(
            (0, 0), window=left_inner, anchor='nw')

        left_inner.bind('<Configure>', self._on_left_inner_configure)
        self._left_canvas.bind('<Configure>', self._on_left_canvas_configure)
        # Прокрутка колесом миші над лівою панеллю
        self._left_canvas.bind('<Enter>',
            lambda e: self.bind_all('<MouseWheel>', self._on_left_scroll))
        self._left_canvas.bind('<Leave>',
            lambda e: self.unbind_all('<MouseWheel>'))

        self._build_inputs(left_inner)

        # Права панель (результати)
        right = ttk.LabelFrame(body, text=" Результати ", padding=(12, 8))
        right.grid(row=0, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)
        self._build_outputs(right)

    # ── Прокрутка лівої панелі ───────────────────────────────────────────────

    def _on_left_inner_configure(self, event):
        self._left_canvas.configure(
            scrollregion=self._left_canvas.bbox('all'))

    def _on_left_canvas_configure(self, event):
        self._left_canvas.itemconfig(self._left_win, width=event.width)

    def _on_left_scroll(self, event):
        self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

    # ── Ліва панель ───────────────────────────────────────────────────────────

    def _build_inputs(self, parent):
        # ── Матриця норм часу ─────────────────────────────────────────────────
        tk.Label(parent,
                 text="Норми витрат часу, год (рядки=верстати, стовпці=деталі):",
                 bg=CLR_PANEL, font=FONT_BOLD, fg=CLR_ACCENT).grid(
            row=0, column=0, columnspan=4, sticky='w', pady=(0, 4))

        for j, name in enumerate(DETAIL_NAMES):
            tk.Label(parent, text=f"Деталь {name}", bg=CLR_PANEL,
                     font=('Segoe UI', 9, 'bold'), fg='#5D6D7E',
                     width=9, anchor='center').grid(
                row=1, column=j + 1, padx=3, pady=2)

        self.time_entries = []
        for i, mname in enumerate(MACHINE_NAMES):
            tk.Label(parent, text=f"Верстат {mname}", bg=CLR_PANEL,
                     font=FONT_MAIN, width=10, anchor='w').grid(
                row=i + 2, column=0, sticky='w', padx=(0, 4))
            row_ent = []
            for j in range(3):
                e = ttk.Entry(parent, width=9, justify='center', font=FONT_MAIN)
                e.insert(0, str(DEFAULT_TIME[i][j]))
                e.grid(row=i + 2, column=j + 1, padx=3, pady=3)
                row_ent.append(e)
            self.time_entries.append(row_ent)

        ttk.Separator(parent, orient='horizontal').grid(
            row=5, column=0, columnspan=4, sticky='ew', pady=10)

        # ── Вартість і час верстатів ──────────────────────────────────────────
        tk.Label(parent, text="Вартість 1 год (грн):",
                 bg=CLR_PANEL, font=FONT_BOLD, fg=CLR_ACCENT).grid(
            row=6, column=0, columnspan=2, sticky='w')
        tk.Label(parent, text="Макс. час (год):",
                 bg=CLR_PANEL, font=FONT_BOLD, fg=CLR_ACCENT).grid(
            row=6, column=2, columnspan=2, sticky='w', padx=(8, 0))

        self.cost_entries  = []
        self.hours_entries = []
        for i, mname in enumerate(MACHINE_NAMES):
            tk.Label(parent, text=f"Верстат {mname}", bg=CLR_PANEL,
                     font=FONT_MAIN, width=10, anchor='w').grid(
                row=i + 7, column=0, sticky='w')
            e_c = ttk.Entry(parent, width=8, justify='center', font=FONT_MAIN)
            e_c.insert(0, str(DEFAULT_COST[i]))
            e_c.grid(row=i + 7, column=1, padx=3, pady=3)
            self.cost_entries.append(e_c)

            tk.Label(parent, text=f"Верстат {mname}", bg=CLR_PANEL,
                     font=FONT_MAIN, width=10, anchor='w').grid(
                row=i + 7, column=2, sticky='w', padx=(8, 0))
            e_h = ttk.Entry(parent, width=8, justify='center', font=FONT_MAIN)
            e_h.insert(0, str(DEFAULT_HOURS[i]))
            e_h.grid(row=i + 7, column=3, padx=3, pady=3)
            self.hours_entries.append(e_h)

        ttk.Separator(parent, orient='horizontal').grid(
            row=10, column=0, columnspan=4, sticky='ew', pady=10)

        # ── Вибір задачі ──────────────────────────────────────────────────────
        tk.Label(parent, text="Задача оптимізації:",
                 bg=CLR_PANEL, font=FONT_BOLD, fg=CLR_ACCENT).grid(
            row=11, column=0, columnspan=4, sticky='w')

        self.task_var = tk.StringVar(value='C1')
        ttk.Radiobutton(parent, text="C1 — максимум вартості машинного часу  (Z = c·x)",
                        variable=self.task_var, value='C1').grid(
            row=12, column=0, columnspan=4, sticky='w', pady=2)
        ttk.Radiobutton(parent, text="C2 — максимум кількості  (Z = x1+x2+x3)",
                        variable=self.task_var, value='C2').grid(
            row=13, column=0, columnspan=4, sticky='w', pady=2)

        ttk.Separator(parent, orient='horizontal').grid(
            row=14, column=0, columnspan=4, sticky='ew', pady=10)

        # ── Розкривний блок «Позначення та терміни» ───────────────────────────
        self._legend_open = False
        self._legend_btn = tk.Button(
            parent,
            text="▶  Показати позначення",
            bg=CLR_PANEL, fg='#37474F',
            font=('Segoe UI', 9, 'bold'),
            relief='flat', cursor='hand2', anchor='w',
            activebackground='#E3F2FD', activeforeground=CLR_ACCENT,
            bd=0, padx=4, pady=2,
            command=self._toggle_legend)
        self._legend_btn.grid(row=15, column=0, columnspan=4,
                              sticky='w', pady=(0, 2))

        LEGEND_TEXT = (
            "Змінні рішення:\n"
            "  x1, x2, x3 — кількість деталей A, B, C (шт)\n"
            "\n"
            "Цільова функція:\n"
            "  Z (режим C1) — загальна виручка від продажу (грн)\n"
            "  Z (режим C2) — загальна кількість деталей (шт)\n"
            "\n"
            "Змінні запасу (slack variables):\n"
            "  s1 — невикористаний час Верстату I (год)\n"
            "  s2 — невикористаний час Верстату II (год)\n"
            "  s3 — невикористаний час Верстату III (год)\n"
            "  si = 0 означає що верстат завантажений повністю\n"
            "\n"
            "Симплекс-таблиця:\n"
            "  Базис       — змінні що зараз мають ненульове значення\n"
            "  RHS         — права частина обмежень\n"
            "  Z-рядок     — оцінки змінних (від'ємне = є куди покращувати)\n"
            "  Pivot       — елемент на перетині вхідного стовпця і вихідного рядка\n"
            "\n"
            "Критерій оптимальності:\n"
            "  Розв'язок оптимальний коли всі коефіцієнти Z-рядку >= 0"
        )

        self._legend_text = tk.Text(
            parent,
            font=('Segoe UI', 9), bg='#F1F8FF', fg='#263238',
            relief='flat', bd=0,
            width=44, height=18,
            wrap='word',
            state='disabled',
            padx=8, pady=6)
        self._legend_text.configure(state='normal')
        self._legend_text.insert('1.0', LEGEND_TEXT)
        self._legend_text.configure(state='disabled')
        # За замовчуванням — сховано (не розміщуємо в grid)

        ttk.Separator(parent, orient='horizontal').grid(
            row=17, column=0, columnspan=4, sticky='ew', pady=8)

        # ── Кнопки ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(parent, bg=CLR_PANEL)
        btn_frame.grid(row=18, column=0, columnspan=4)

        ttk.Button(btn_frame, text="  РОЗВ'ЯЗАТИ  ",
                   style='Accent.TButton',
                   command=self._solve).pack(side='left', padx=(0, 6))
        ttk.Button(btn_frame, text="Скинути",
                   style='Reset.TButton',
                   command=self._reset).pack(side='left', padx=(0, 6))
        ttk.Button(btn_frame, text="Зберегти звіт",     # req 8
                   style='Save.TButton',
                   command=self._save_report).pack(side='left')

    # ── Права панель ──────────────────────────────────────────────────────────

    def _build_outputs(self, parent):
        # ── Оптимальний розв'язок (одна колонка, req 2 & 3) ──────────────────
        res_outer = ttk.LabelFrame(parent, text=" Оптимальний розв'язок ",
                                   padding=(10, 6))
        res_outer.grid(row=0, column=0, sticky='ew', pady=(0, 6))
        # ліва колонка — числа, права — розгорнута відповідь
        res_outer.columnconfigure(0, weight=0)
        res_outer.columnconfigure(2, weight=1)   # col 2 = розширюється

        self.result_vars  = {}
        self._z_label_var = tk.StringVar(value="Z  (ціл. функція) =")

        # ── Ліва частина: числові результати ─────────────────────────────────
        fields = [
            ('x1', 'x1  —  Деталь A'),
            ('x2', 'x2  —  Деталь B'),
            ('x3', 'x3  —  Деталь C'),
            ('Z',  None),
        ]
        for row_i, (key, lbl_text) in enumerate(fields):
            if lbl_text is None:
                lbl_widget = tk.Label(res_outer, textvariable=self._z_label_var,
                                      bg=CLR_PANEL, font=FONT_RES_LBL,
                                      anchor='e', fg=CLR_ACCENT)
            else:
                lbl_widget = tk.Label(res_outer, text=f"{lbl_text} =",
                                      bg=CLR_PANEL, font=FONT_RES_LBL,
                                      anchor='e', fg=CLR_ACCENT)
            lbl_widget.grid(row=row_i, column=0, sticky='e', padx=(4, 2), pady=3)

            var = tk.StringVar(value="—")
            tk.Label(res_outer, textvariable=var, bg=CLR_PANEL,
                     font=FONT_RES, fg=CLR_OK, width=16, anchor='w').grid(
                row=row_i, column=1, sticky='w', padx=(0, 6))
            self.result_vars[key] = var

        # ── Вертикальний розділювач ───────────────────────────────────────────
        ttk.Separator(res_outer, orient='vertical').grid(
            row=0, column=2, rowspan=4, sticky='ns', padx=(0, 8))

        # ── Права частина: розгорнута відповідь зі скролом ───────────────────
        answer_frame = tk.Frame(res_outer, bg=CLR_PANEL)
        answer_frame.grid(row=0, column=3, rowspan=4, sticky='nsew',
                          padx=(0, 4), pady=2)
        res_outer.columnconfigure(3, weight=1)
        answer_frame.rowconfigure(0, weight=1)
        answer_frame.columnconfigure(0, weight=1)

        self._answer_text = tk.Text(
            answer_frame,
            font=('Segoe UI', 10), bg='#F0F7FF', fg='#1A3A5C',
            relief='flat', bd=0,
            wrap='word', state='disabled',
            padx=8, pady=6,
            height=4)
        answer_vsb = ttk.Scrollbar(
            answer_frame, orient='vertical', command=self._answer_text.yview)
        self._answer_text.configure(yscrollcommand=answer_vsb.set)
        self._answer_text.grid(row=0, column=0, sticky='nsew')
        answer_vsb.grid(row=0, column=1, sticky='ns')

        # ── Перевірка обмежень (req 5 — ховається у C2) ───────────────────────
        self._constr_frame = ttk.LabelFrame(parent, text=" Перевірка обмежень ",
                                            padding=(10, 4))
        self._constr_frame.grid(row=1, column=0, sticky='ew', pady=(0, 6))

        self.constr_vars = []
        for i in range(3):
            var = tk.StringVar(value=f"  Обмеження {i+1}: —")
            lbl = tk.Label(self._constr_frame, textvariable=var,
                           bg=CLR_PANEL, font=FONT_MONO, anchor='w')
            lbl.grid(row=i, column=0, sticky='w')
            self.constr_vars.append((var, lbl))

        # ── Порівняльна таблиця (req 6) ───────────────────────────────────────
        cmp_outer = ttk.LabelFrame(parent, text=" Порівняння задач C1 / C2 ",
                                   padding=(6, 4))
        cmp_outer.grid(row=2, column=0, sticky='ew', pady=(0, 6))

        cols = ('param', 'c1', 'c2')
        self._cmp_tree = ttk.Treeview(
            cmp_outer, columns=cols, show='headings',
            height=5, style='Cmp.Treeview')
        self._cmp_tree.heading('param', text='Показник')
        self._cmp_tree.heading('c1',    text='C1 (вартість маш.часу, грн)')
        self._cmp_tree.heading('c2',    text='C2 (кількість, шт)')
        self._cmp_tree.column('param', width=130, anchor='w')
        self._cmp_tree.column('c1',    width=140, anchor='center')
        self._cmp_tree.column('c2',    width=140, anchor='center')
        self._cmp_tree.pack(fill='x')
        self._cmp_row_ids = []
        self._init_cmp_table()

        # ── Симплекс-таблиці ──────────────────────────────────────────────────
        tk.Label(parent, text="Покрокові симплекс-таблиці:",
                 bg=CLR_PANEL, font=FONT_BOLD, fg=CLR_ACCENT).grid(
            row=3, column=0, sticky='w', pady=(0, 3))

        self.output_text = scrolledtext.ScrolledText(
            parent, font=FONT_MONO, bg='#FDFEFE', fg=CLR_MONO,
            state='disabled', relief='sunken', borderwidth=1,
            wrap='none')
        self.output_text.grid(row=4, column=0, sticky='nsew')
        parent.rowconfigure(4, weight=1)

    # ─────────────────────────────────────────────────────────────────────────
    # Розкривний блок легенди (req 9)
    # ─────────────────────────────────────────────────────────────────────────

    def _toggle_legend(self):
        self._legend_open = not self._legend_open
        if self._legend_open:
            self._legend_btn.configure(text="▼  Сховати позначення")
            self._legend_text.grid(row=16, column=0, columnspan=4,
                                   sticky='ew', padx=4, pady=(0, 4))
        else:
            self._legend_btn.configure(text="▶  Показати позначення")
            self._legend_text.grid_remove()

    # ─────────────────────────────────────────────────────────────────────────
    # Порівняльна таблиця (req 6)
    # ─────────────────────────────────────────────────────────────────────────

    def _init_cmp_table(self):
        rows = ['x1 (Деталь A)', 'x2 (Деталь B)', 'x3 (Деталь C)',
                'Z (цільова)', 'Ітерацій']
        for r in rows:
            iid = self._cmp_tree.insert('', 'end', values=(r, '—', '—'))
            self._cmp_row_ids.append(iid)

    def _update_cmp_table(self):
        """Оновлює порівняльну таблицю — заповнює лише відомі колонки."""
        for col_idx, task in enumerate(('C1', 'C2'), start=1):
            data = self._cmp['C1'] if task == 'C1' else self._cmp['C2']
            if data is None:
                continue
            sol, z, n_iter = data
            values_list = [
                f"{sol[0]:.4f}", f"{sol[1]:.4f}", f"{sol[2]:.4f}",
                f"{z:.4f}", str(n_iter)
            ]
            for row_iid, val in zip(self._cmp_row_ids, values_list):
                current = list(self._cmp_tree.item(row_iid, 'values'))
                current[col_idx] = val
                self._cmp_tree.item(row_iid, values=current)

    # ─────────────────────────────────────────────────────────────────────────
    # Зчитування та валідація вхідних даних
    # ─────────────────────────────────────────────────────────────────────────

    def _read_inputs(self):
        time_matrix = []
        for i in range(3):
            row = []
            for j in range(3):
                raw = self.time_entries[i][j].get().strip().replace(',', '.')
                if raw == '':
                    raise ValueError(
                        f"Порожнє поле: норма часу Верстат {MACHINE_NAMES[i]}, "
                        f"Деталь {DETAIL_NAMES[j]}")
                v = float(raw)
                if v < 0:
                    raise ValueError(
                        f"Норма часу [{MACHINE_NAMES[i]},{DETAIL_NAMES[j]}] "
                        f"не може бути від'ємною")
                row.append(v)
            time_matrix.append(row)

        machine_cost = []
        for i in range(3):
            raw = self.cost_entries[i].get().strip().replace(',', '.')
            if raw == '':
                raise ValueError(f"Порожнє поле: вартість Верстат {MACHINE_NAMES[i]}")
            v = float(raw)
            if v <= 0:
                raise ValueError(
                    f"Вартість Верстат {MACHINE_NAMES[i]} має бути > 0")
            machine_cost.append(v)

        machine_hours = []
        for i in range(3):
            raw = self.hours_entries[i].get().strip().replace(',', '.')
            if raw == '':
                raise ValueError(f"Порожнє поле: час Верстат {MACHINE_NAMES[i]}")
            v = float(raw)
            if v <= 0:
                raise ValueError(
                    f"Час роботи Верстат {MACHINE_NAMES[i]} має бути > 0")
            machine_hours.append(v)

        return time_matrix, machine_cost, machine_hours

    # ─────────────────────────────────────────────────────────────────────────
    # Кнопка «Розв'язати»
    # ─────────────────────────────────────────────────────────────────────────

    def _solve(self):
        task = self.task_var.get()

        # req 2 — динамічний підпис Z
        if task == 'C1':
            self._z_label_var.set("Z  (вартість маш. часу, грн) =")
        else:
            self._z_label_var.set("Z  (кількість, шт) =")

        # req 5 — показати/сховати блок перевірки обмежень
        if task == 'C1':
            self._constr_frame.grid()
        else:
            self._constr_frame.grid_remove()

        for var in self.result_vars.values():
            var.set("...")
        self._answer_var.set("")
        self._answer_text.configure(state='normal')
        self._answer_text.delete('1.0', 'end')
        self._answer_text.configure(state='disabled')
        for var, lbl in self.constr_vars:
            var.set("—")
            lbl.configure(fg=CLR_MONO)
        self._set_output("")
        self._set_status("Розв'язування...", CLR_ACCENT)

        try:
            time_matrix, machine_cost, machine_hours = self._read_inputs()
        except ValueError as e:
            messagebox.showerror("Помилка вхідних даних", str(e))
            for var in self.result_vars.values():
                var.set("—")
            self._set_status(f"Помилка вводу: {e}", CLR_ERR)
            return

        # req 1 — c_j обчислюється з полів вводу
        if task == 'C1':
            c_obj = [
                sum(machine_cost[i] * time_matrix[i][j] for i in range(3))
                for j in range(3)
            ]
            task_label = "C1: максимізація вартості машинного часу"
            z_unit = "грн"
        else:
            c_obj = [1.0, 1.0, 1.0]
            task_label = "C2: максимізація кількості деталей"
            z_unit = "шт"

        try:
            solver = SimplexSolver(
                c=c_obj, A=time_matrix, b=machine_hours, var_names=VAR_NAMES
            )
            solution, z = solver.solve(verbose=False)
        except Exception as e:
            messagebox.showerror("Помилка розв'язання", str(e))
            self._set_status(f"Помилка: {e}", CLR_ERR)
            return

        if solution is None:
            msg = f"Задача не має скінченного розв'язку.\nСтатус: {solver.status}"
            messagebox.showwarning("Результат", msg)
            self._set_status(msg.replace('\n', ' '), CLR_ERR)
            return

        # ── Числові результати ────────────────────────────────────────────────
        def _fmt(v):
            return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.4f}"

        for j, key in enumerate(VAR_NAMES):
            val = solution[j]
            if abs(val - round(val)) < 1e-6:
                self.result_vars[key].set(f"{int(round(val))} шт")
            else:
                self.result_vars[key].set(f"{val:.4f} шт")
        z_disp = _fmt(z)
        self.result_vars['Z'].set(f"{z_disp} {z_unit}")

        # ── Розгорнута відповідь ──────────────────────────────────────────────
        A_np = np.array(time_matrix, dtype=float)
        b_np = np.array(machine_hours, dtype=float)
        x_np = np.array(solution, dtype=float)

        if task == 'C1':
            # Формули c_j динамічно
            c_formulas = []
            for j in range(3):
                terms = " + ".join(
                    f"{time_matrix[i][j]}×{machine_cost[i]}"
                    for i in range(3))
                c_formulas.append(f"  c{j+1} = {terms} = {c_obj[j]:.1f} грн/шт")

            # Внески кожної деталі
            contrib_lines = []
            for j in range(3):
                contrib = solution[j] * c_obj[j]
                contrib_lines.append(
                    f"  • Деталь {DETAIL_NAMES[j]}: {_fmt(solution[j])} шт "
                    f"× {c_obj[j]:.1f} грн = {contrib:.2f} грн")

            # Вузьке місце (завантажений на 100%)
            bottlenecks = []
            for i in range(3):
                lhs = float(A_np[i] @ x_np)
                if abs(lhs - b_np[i]) < 1e-6:
                    bottlenecks.append(f"Верстат {MACHINE_NAMES[i]}")
            bn_str = (", ".join(bottlenecks) + " завантажений на 100%"
                      if bottlenecks else "жоден верстат не завантажений повністю")

            answer_text = (
                "Оптимальна виробнича програма визначає асортимент деталей\n"
                "з найбільшою сумарною вартістю витраченого машинного часу.\n\n"
                "Коефіцієнти цільової функції:\n"
                + "\n".join(c_formulas) + "\n\n"
                f"Загальна вартість машинного часу: Z = {z_disp} грн\n"
                + "\n".join(contrib_lines) + "\n\n"
                f"Вузьке місце: {bn_str}."
            )
        else:
            d_parts = ", ".join(
                f"деталь {DETAIL_NAMES[j]} = {_fmt(solution[j])} шт"
                for j in range(3))
            answer_text = (
                "Оптимальна виробнича програма максимізує загальну\n"
                "кількість виготовлених деталей усіх типів.\n\n"
                f"Максимальна кількість: Z = {z_disp} шт\n"
                f"з яких: {d_parts}."
            )

        self._answer_text.configure(state='normal')
        self._answer_text.delete('1.0', 'end')
        self._answer_text.insert('1.0', answer_text)
        self._answer_text.configure(state='disabled')

        # ── Перевірка обмежень (тільки C1) ───────────────────────────────────
        if task == 'C1':
            for i, (var, lbl) in enumerate(self.constr_vars):
                lhs   = float(A_np[i] @ x_np)
                slack = b_np[i] - lhs
                ok    = lhs <= b_np[i] + 1e-8
                mark  = "OK" if ok else "ПОРУШЕНО!"
                var.set(f"  Верстат {MACHINE_NAMES[i]}: {lhs:.4f} <= {b_np[i]:.1f}"
                        f"  (залишок {slack:.4f})  [{mark}]")
                lbl.configure(fg=CLR_OK if ok else CLR_ERR)

        # ── Покроковий розв'язок ──────────────────────────────────────────────
        display_text = self._generate_step_by_step(
            solver, time_matrix, machine_hours, task, c_obj)
        self._set_output(display_text)

        # ── Порівняльна таблиця ───────────────────────────────────────────────
        n_iter = len(solver.iterations_log) - 1
        self._cmp[task] = (solution, z, n_iter)
        self._update_cmp_table()

        # ── Статус-бар ────────────────────────────────────────────────────────
        self._set_status(
            f"Режим: {task} | Ітерацій: {n_iter} | Z = {z_disp} {z_unit}",
            CLR_OK
        )

        # Зберігаємо для кнопки «Зберегти звіт»
        self._last_report = {
            'task'         : task,
            'task_label'   : task_label,
            'time_matrix'  : time_matrix,
            'machine_cost' : machine_cost,
            'machine_hours': machine_hours,
            'c_obj'        : c_obj,
            'solution'     : solution,
            'z'            : z,
            'z_unit'       : z_unit,
            'n_iter'       : n_iter,
            'tables_text'  : display_text,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Покроковий розв'язок (генерується з iterations_log)
    # ─────────────────────────────────────────────────────────────────────────

    def _format_tableau_lines(self, tableau, basis, all_names, n_total):
        """Повертає список рядків відформатованої симплекс-таблиці."""
        COL = 9
        lines = []
        header = f"  {'Базис':>6} |"
        for name in all_names:
            header += f"{name:>{COL}}"
        header += f"  | {'RHS':>{COL}}"
        sep = "  " + "─" * (len(header) - 2)
        lines.append(header)
        lines.append(sep)
        for i in range(len(basis)):
            row_str = f"  {all_names[basis[i]]:>6} |"
            for j in range(n_total):
                row_str += f"{tableau[i, j]:>{COL}.4f}"
            row_str += f"  | {tableau[i, -1]:>{COL}.4f}"
            lines.append(row_str)
        lines.append(sep)
        z_str = f"  {'Z':>6} |"
        for j in range(n_total):
            z_str += f"{tableau[-1, j]:>{COL}.4f}"
        z_str += f"  | {tableau[-1, -1]:>{COL}.4f}"
        lines.append(z_str)
        return lines

    def _generate_step_by_step(self, solver, time_matrix, machine_hours,
                                task, c_obj):
        """Генерує детальний покроковий розв'язок з iterations_log."""
        log        = solver.iterations_log
        all_names  = solver.all_var_names   # ['x1','x2','x3','s1','s2','s3']
        n          = solver.n               # 3
        m          = solver.m               # 3
        n_total    = n + m

        SEP = "─" * 56
        out = []

        def fv(v):
            """Форматує число компактно."""
            return f"{v:.4f}"

        # ── ПОЧАТКОВИЙ СТАН ───────────────────────────────────────────────────
        out.append(SEP)
        out.append("ПОЧАТКОВИЙ СТАН")
        out.append(SEP)
        out.append("Додаємо змінні запасу s1, s2, s3:")
        for i in range(m):
            out.append(f"  s{i+1} = вільний час Верстату {MACHINE_NAMES[i]:<4}"
                       f"= {machine_hours[i]:.1f} год")
        init_basis = log[0]['basis']
        basis_names = "{" + ", ".join(all_names[j] for j in init_basis) + "}"
        out.append(f"Початковий базис: {basis_names}")
        out.append("x1=0, x2=0, x3=0  →  Z = 0")
        out.append("")
        out.extend(self._format_tableau_lines(
            log[0]['tableau'], log[0]['basis'], all_names, n_total))
        out.append("")

        # ── ІТЕРАЦІЇ ──────────────────────────────────────────────────────────
        for it in range(1, len(log)):
            prev_t  = log[it - 1]['tableau']
            prev_b  = log[it - 1]['basis']
            curr_t  = log[it]['tableau']
            curr_b  = log[it]['basis']
            ent_name = log[it]['entering']
            lev_name = log[it]['leaving']

            pivot_col = all_names.index(ent_name)
            pivot_row = prev_b.index(all_names.index(lev_name))
            pivot_val = prev_t[pivot_row, pivot_col]

            out.append(SEP)
            out.append(f"ІТЕРАЦІЯ {it}")
            out.append(SEP)

            # Крок 1 — вхідна змінна
            out.append("Крок 1. Вхідна змінна:")
            z_parts = ", ".join(
                f"{all_names[j]}={prev_t[-1,j]:+.4f}" for j in range(n))
            out.append(f"  Z-рядок (змінні рішення): {z_parts}")
            min_val = min(prev_t[-1, j] for j in range(n))
            out.append(f"  Найбільший від'ємний: {ent_name}={min_val:+.4f}"
                       f"  →  {ent_name} входить у базис")
            out.append("")

            # Крок 2 — вихідна змінна (тест θ)
            out.append(f"Крок 2. Вихідна змінна  (θ = RHS ÷ стовпець {ent_name}):")
            for i in range(m):
                b_name = all_names[prev_b[i]]
                col_v  = prev_t[i, pivot_col]
                rhs_v  = prev_t[i, -1]
                if col_v > 1e-10:
                    theta = rhs_v / col_v
                    mark  = "  ← мінімум" if i == pivot_row else ""
                    out.append(f"  {b_name}: {rhs_v:.4f} / {col_v:.4f}"
                               f" = {theta:.4f}{mark}")
                else:
                    out.append(f"  {b_name}: {rhs_v:.4f} / {col_v:.4f}"
                               f" = ∞  (пропускаємо)")
            out.append(f"  → {lev_name} виходить з базису,"
                       f"  pivot = {pivot_val:.4f}")
            out.append("")

            # Крок 3 — новий рядок pivot
            old_pr = prev_t[pivot_row, :]
            new_pr = old_pr / pivot_val
            cols_fmt = lambda row: "  ".join(f"{v:8.4f}" for v in row[:n_total])
            out.append(f"Крок 3. Новий рядок {ent_name}"
                       f" = рядок {lev_name} ÷ {pivot_val:.4f}:")
            out.append(f"  Старий: [{cols_fmt(old_pr)}  | {old_pr[-1]:8.4f}]")
            out.append(f"  ÷ {pivot_val:.4f}")
            out.append(f"  Новий:  [{cols_fmt(new_pr)}  | {new_pr[-1]:8.4f}]")
            out.append("")

            # Кроки 4+ — оновлення рядків
            step = 4
            rows_to_update = list(range(m)) + [-1]   # рядки обмежень + Z
            for i in rows_to_update:
                if i == pivot_row:
                    continue
                coef = prev_t[i, pivot_col]
                if abs(coef) < 1e-15:
                    continue
                row_label = (all_names[prev_b[i]] if i >= 0 else "Z")
                old_r = prev_t[i, :]
                new_r = old_r - coef * new_pr
                if i == -1:
                    out.append(f"Крок {step}. Z = Z − ({coef:.4f}) × new_{ent_name}:")
                else:
                    out.append(f"Крок {step}. Рядок {row_label}"
                               f" = {row_label} − ({coef:.4f}) × new_{ent_name}:")
                out.append(f"  Старий: [{cols_fmt(old_r)}  | {old_r[-1]:8.4f}]")
                out.append(f"  −({coef:.4f})×"
                           f"[{cols_fmt(new_pr)}  | {new_pr[-1]:8.4f}]")
                out.append(f"  =       [{cols_fmt(new_r)}  | {new_r[-1]:8.4f}]")
                if i == -1:
                    out.append(f"  → Z = {new_r[-1]:.4f} (проміжний результат)")
                out.append("")
                step += 1

            # Перевірка наявності від'ємних у Z-рядку
            neg = [(all_names[j], curr_t[-1, j])
                   for j in range(n_total) if curr_t[-1, j] < -1e-10]
            if neg:
                neg_str = ", ".join(f"{nm}={vl:.4f}" for nm, vl in neg)
                out.append(f"Перевірка: є від'ємний {neg_str}  → продовжуємо")
            else:
                out.append("Перевірка: всі коефіцієнти Z-рядку ≥ 0  → оптимум!")
            out.append("")

            out.extend(self._format_tableau_lines(
                curr_t, curr_b, all_names, n_total))
            out.append("")

        # ── ВІДПОВІДЬ ─────────────────────────────────────────────────────────
        final_t = log[-1]['tableau']
        final_b = log[-1]['basis']
        out.append(SEP)
        out.append("ВІДПОВІДЬ")
        out.append(SEP)
        out.append("Всі коефіцієнти Z-рядку ≥ 0  →  оптимум досягнуто!")
        out.append("")
        out.append("Базис фінальної таблиці (значення = колонка RHS):")
        basis_set = set(final_b)
        for j in range(n):
            name = all_names[j]
            if j in basis_set:
                ri  = final_b.index(j)
                val = max(0.0, final_t[ri, -1])
                out.append(f"  {name} = {val:.4f}    (в базисі)")
            else:
                out.append(f"  {name} = 0              (не в базисі)")
        out.append(f"  Z  = {final_t[-1, -1]:.4f}")
        out.append("")

        out.append("Перевірка підстановкою в обмеження:")
        A  = solver.A
        bv = solver.b
        x  = np.zeros(n)
        for ri, vi in enumerate(final_b):
            if vi < n:
                x[vi] = max(0.0, final_t[ri, -1])
        for i in range(m):
            terms = " + ".join(
                f"{A[i,j]:.2f}×{all_names[j]}" for j in range(n))
            lhs = float(np.dot(A[i], x))
            ok  = lhs <= bv[i] + 1e-8
            mark = "✓" if ok else "✗"
            out.append(f"  Верстат {MACHINE_NAMES[i]}: "
                       f"{terms} = {lhs:.4f} ≤ {bv[i]:.1f} {mark}")
        out.append(SEP)

        return "\n".join(out)

    # ─────────────────────────────────────────────────────────────────────────
    # req 8 — Зберегти звіт
    # ─────────────────────────────────────────────────────────────────────────

    def _save_report(self):
        if not hasattr(self, '_last_report') or self._last_report is None:
            messagebox.showinfo("Збереження звіту",
                                "Спочатку виконайте розв'язання задачі.")
            return

        r = self._last_report
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        lines = []

        lines.append("=" * 65)
        lines.append(f"  ЗВІТ: {r['task_label']}")
        lines.append(f"  Дата: {now}")
        lines.append("=" * 65)

        lines.append("\nВхідні дані:")
        lines.append("  Норми часу (верстат x деталь):")
        for i, row in enumerate(r['time_matrix']):
            lines.append(f"    Верстат {MACHINE_NAMES[i]}: "
                         + "  ".join(f"{v:.2f}" for v in row))
        lines.append("  Вартість 1 год (грн): "
                     + "  ".join(f"Верстат {MACHINE_NAMES[i]}: {r['machine_cost'][i]}"
                                 for i in range(3)))
        lines.append("  Макс. час (год):      "
                     + "  ".join(f"Верстат {MACHINE_NAMES[i]}: {r['machine_hours'][i]}"
                                 for i in range(3)))

        lines.append(f"\nКоефіцієнти цільової функції c_j:")
        for j, name in enumerate(VAR_NAMES):
            lines.append(f"  c_{name} = {r['c_obj'][j]:.4f}")

        lines.append(f"\nОптимальний розв'язок ({r['task_label']}):")
        for j, name in enumerate(VAR_NAMES):
            lines.append(f"  {name} = {r['solution'][j]:.6f}")
        lines.append(f"  Z  = {r['z']:.6f} {r['z_unit']}")
        lines.append(f"  Кількість ітерацій: {r['n_iter']}")

        # Додаємо дані порівняльної таблиці якщо обидва розв'язані
        c1 = self._cmp.get('C1')
        c2 = self._cmp.get('C2')
        if c1 and c2:
            lines.append("\nПорівняльна таблиця C1 / C2:")
            lines.append(f"  {'Показник':<18} {'C1 (грн)':>14} {'C2 (шт)':>14}")
            lines.append("  " + "-" * 48)
            sol1, z1, ni1 = c1
            sol2, z2, ni2 = c2
            for j, name in enumerate(VAR_NAMES):
                lines.append(f"  {name:<18} {sol1[j]:>14.4f} {sol2[j]:>14.4f}")
            lines.append(f"  {'Z':<18} {z1:>14.4f} {z2:>14.4f}")
            lines.append(f"  {'Ітерацій':<18} {ni1:>14} {ni2:>14}")

        lines.append("\n" + "=" * 65)
        lines.append("Покрокові симплекс-таблиці:")
        lines.append("=" * 65)
        lines.append(r['tables_text'])

        report_text = "\n".join(lines)

        # Визначаємо ім'я файлу залежно від задачі
        fname = f"results_{r['task']}.txt"
        try:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(report_text)
            messagebox.showinfo("Звіт збережено", f"Файл збережено:\n{fname}")
            self._set_status(f"Звіт збережено: {fname}", CLR_OK)
        except OSError as e:
            messagebox.showerror("Помилка збереження", str(e))

    # ─────────────────────────────────────────────────────────────────────────
    # Кнопка «Скинути»
    # ─────────────────────────────────────────────────────────────────────────

    def _reset(self):
        for i in range(3):
            for j in range(3):
                self.time_entries[i][j].delete(0, 'end')
                self.time_entries[i][j].insert(0, str(DEFAULT_TIME[i][j]))
            self.cost_entries[i].delete(0, 'end')
            self.cost_entries[i].insert(0, str(DEFAULT_COST[i]))
            self.hours_entries[i].delete(0, 'end')
            self.hours_entries[i].insert(0, str(DEFAULT_HOURS[i]))

        self.task_var.set('C1')
        self._z_label_var.set("Z  (ціл. функція) =")
        self._constr_frame.grid()
        self._answer_var.set("")
        self._answer_text.configure(state='normal')
        self._answer_text.delete('1.0', 'end')
        self._answer_text.configure(state='disabled')

        for var in self.result_vars.values():
            var.set("—")
        for var, lbl in self.constr_vars:
            var.set("—")
            lbl.configure(fg=CLR_MONO)

        # Скинути порівняльну таблицю
        self._cmp = {'C1': None, 'C2': None}
        for iid in self._cmp_row_ids:
            current = list(self._cmp_tree.item(iid, 'values'))
            current[1] = '—'
            current[2] = '—'
            self._cmp_tree.item(iid, values=current)

        self._set_output("")
        self._last_report = None
        self._set_status("Дані скинуто до значень за замовчуванням", CLR_ACCENT)

    # ─────────────────────────────────────────────────────────────────────────
    # Допоміжні
    # ─────────────────────────────────────────────────────────────────────────

    def _set_output(self, text):
        self.output_text.configure(state='normal')
        self.output_text.delete('1.0', 'end')
        self.output_text.insert('end', text)
        self.output_text.configure(state='disabled')
        self.output_text.see('1.0')

    def _set_status(self, msg, color=CLR_ACCENT):
        self._status_var.set(f"  {msg}")
        self._status_lbl.configure(fg=color)


# =============================================================================
if __name__ == '__main__':
    app = SimplexApp()
    app.mainloop()
