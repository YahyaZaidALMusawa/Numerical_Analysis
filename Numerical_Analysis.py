"""Numerical Analysis Calculator (حاسبة التحليل العددي)

Run with:  python Numerical_Analysis.py

The file has three parts:
  1. The numerical methods (plain functions, no GUI code)
  2. A table that describes each method's input fields and how to run it
  3. A small tkinter app that builds every screen from that table
"""
import math
import tkinter as tk
from tkinter import ttk, messagebox


# =======================  1. METHODS   ======================================== 
def bisection(f, a, b, tol=1e-4, max_iter=50):
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs (no root guaranteed in this interval)")
    rows = []
    for k in range(1, max_iter + 1):
        p = (a + b) / 2
        error = (b - a) / 2
        rows.append((k, a, b, p, f(a), f(p), error))
        if f(p) == 0 or error < tol:
            break
        if f(a) * f(p) < 0:
            b = p
        else:
            a = p
    return p, rows


def secant(f, x0, x1, tol=1e-4, max_iter=50):
    rows = []
    for k in range(1, max_iter + 1):
        f0, f1 = f(x0), f(x1)
        if f1 == f0:
            raise ZeroDivisionError("f(x0) == f(x1): choose different starting points")
        p = x1 - f1 * (x1 - x0) / (f1 - f0)
        error = abs(p - x1)
        rows.append((k, x0, x1, f0, f1, p, f(p), error))
        if f(p) == 0 or error < tol:
            break
        x0, x1 = x1, p
    return p, rows


def newton(f, df, x0, tol=1e-4, max_iter=50):
    rows = []
    for k in range(1, max_iter + 1):
        if df(x0) == 0:
            raise ZeroDivisionError("f'(x0) = 0: choose a different starting point")
        p = x0 - f(x0) / df(x0)
        error = abs(p - x0)
        rows.append((k, x0, f(x0), df(x0), p, f(p), error))
        if f(p) == 0 or error < tol:
            break
        x0 = p
    return p, rows


def forward(f, x, h):
    return (f(x + h) - f(x)) / h


def backward(f, x, h):
    return (f(x) - f(x - h)) / h


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def derivative_table(f, a, b, h):
    if h <= 0:
        raise ValueError("h must be positive")
    rows = []
    for i in range(round((b - a) / h) + 1):
        t = a + i * h
        rows.append((i, t, f(t), forward(f, t, h), backward(f, t, h), central(f, t, h)))
    return rows


def check_system(A, b, x0=None):
    n = len(A)
    if n == 0:
        raise ValueError("Please enter the matrix A")
    if any(len(row) != n for row in A) or len(b) != n or (x0 is not None and len(x0) != n):
        raise ValueError("A must be square, and b (and the starting values) must have the same size")


def gauss(A, b):
    check_system(A, b)
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]
    for k in range(n - 1):
        best = max(range(k, n), key=lambda i: abs(A[i][k]))      # largest pivot
        if A[best][k] == 0:
            raise ValueError("The matrix is singular (no unique solution)")
        A[k], A[best] = A[best], A[k]
        b[k], b[best] = b[best], b[k]
        for i in range(k + 1, n):
            m = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] -= m * A[k][j]
            b[i] -= m * b[k]
    if A[n - 1][n - 1] == 0:
        raise ValueError("The matrix is singular (no unique solution)")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
    return A, b, x


def jacobi(A, b, x0, n_iter=20):
    check_system(A, b, x0)
    n = len(A)
    if any(A[i][i] == 0 for i in range(n)):
        raise ValueError("A has a zero on its diagonal")
    x = x0[:]
    rows = [(0, *x)]
    for k in range(1, n_iter + 1):
        x_new = []
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new.append((b[i] - s) / A[i][i])
        x = x_new
        rows.append((k, *x))
    return x, rows


def gauss_seidel(A, b, x0, n_iter=20):
    check_system(A, b, x0)
    n = len(A)
    if any(A[i][i] == 0 for i in range(n)):
        raise ValueError("A has a zero on its diagonal")
    x = x0[:]
    rows = [(0, *x)]
    for k in range(1, n_iter + 1):
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i][i]                          # updated in place
        rows.append((k, *x))
    return x, rows


def lagrange(X, Y, x):
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same number of values")
    if len(set(X)) != len(X):
        raise ValueError("The X values must all be different")
    n = len(X)
    rows = []
    total = 0.0
    for i in range(n):
        L = 1.0
        for j in range(n):
            if i != j:
                L *= (x - X[j]) / (X[i] - X[j])
        rows.append((i + 1, X[i], Y[i], L, L * Y[i]))
        total += L * Y[i]
    return total, rows


def trapezoid(f, a, b, n):
    if n < 1:
        raise ValueError("n must be at least 1")
    h = (b - a) / n
    rows = []
    total = 0.0
    for i in range(n + 1):
        x = a + i * h
        weight = 1 if i in (0, n) else 2                         # end points count once
        rows.append((i, x, f(x), weight, weight * f(x)))
        total += weight * f(x)
    return h / 2 * total, h, rows


# ====================================================== 2. INPUT PARSING
def make_function(text):
    """Turn a formula typed by the user (like '4*x**2 - sin(x)') into a Python function."""
    text = text.strip().replace("^", "**")
    if not text:
        raise ValueError("Please enter the formula")
    try:
        code = compile(text, "<formula>", "eval")
    except SyntaxError:
        raise ValueError("Invalid formula. Write * for multiplication (4*x, not 4x).")
    names = {k: v for k, v in vars(math).items() if not k.startswith("__")}
    names["abs"] = abs
    return lambda x: eval(code, {"__builtins__": {}}, {**names, "x": x})


def num(text):
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"'{text}' is not a valid number")


def whole(text):
    return int(num(text))


def parse_vector(text):
    """'8, -11, -3'  ->  [8.0, -11.0, -3.0]"""
    return [num(t) for t in text.split(",") if t.strip()]


def parse_matrix(text):
    """'4,1,-1 ; 1,5,1'  ->  [[4.0, 1.0, -1.0], [1.0, 5.0, 1.0]]"""
    return [parse_vector(row) for row in text.split(";") if row.strip()]


# ============================================== 3. WHAT EACH METHOD NEEDS
# Every run_* function receives the texts typed in the form (a dict) and returns
#   (table columns, table rows, sentence shown under the table)
def run_bisection(v):
    f = make_function(v["f"])
    root, rows = bisection(f, num(v["a"]), num(v["b"]), num(v["tol"]), whole(v["n"]))
    return ["k", "a", "b", "p", "f(a)", "f(p)", "error"], rows, f"✨ الجذر التقريبي = {root:.6f}"


def run_secant(v):
    f = make_function(v["f"])
    root, rows = secant(f, num(v["a"]), num(v["b"]), num(v["tol"]), whole(v["n"]))
    columns = ["k", "x0", "x1", "f(x0)", "f(x1)", "p", "f(p)", "error"]
    return columns, rows, f"✨ الجذر التقريبي = {root:.6f}"


def run_newton(v):
    f, df = make_function(v["f"]), make_function(v["df"])
    root, rows = newton(f, df, num(v["x0"]), num(v["tol"]), whole(v["n"]))
    columns = ["k", "x0", "f(x0)", "f'(x0)", "p", "f(p)", "error"]
    return columns, rows, f"✨ الجذر التقريبي = {root:.6f}"


DIFF_FORMULAS = {"Central (مركزية)": central, "Forward (أمامية)": forward, "Backward (خلفية)": backward}


def run_diff(v):
    f, h, x0 = make_function(v["f"]), num(v["h"]), num(v["x0"])
    rows = derivative_table(f, num(v["a"]), num(v["b"]), h)
    value = DIFF_FORMULAS[v["formula"]](f, x0, h)
    columns = ["i", "t", "f(t)", "forward", "backward", "central"]
    return columns, rows, f"✨ f'({x0:g}) [{v['formula']}] = {value:.6f}"


def run_gauss(v):
    A_tri, b_tri, x = gauss(parse_matrix(v["A"]), parse_vector(v["b"]))
    n = len(x)
    columns = ["i"] + [f"a{j + 1}" for j in range(n)] + ["b", "x"]
    rows = [(i + 1, *A_tri[i], b_tri[i], x[i]) for i in range(n)]
    return columns, rows, "✨ " + "    ".join(f"x{i + 1} = {val:.6f}" for i, val in enumerate(x))


def make_iterative_runner(method):
    def run(v):
        x, rows = method(parse_matrix(v["A"]), parse_vector(v["b"]), parse_vector(v["y"]), whole(v["n"]))
        columns = ["k"] + [f"x{i + 1}" for i in range(len(x))]
        return columns, rows, "✨ " + "    ".join(f"x{i + 1} = {val:.6f}" for i, val in enumerate(x))
    return run


def run_lagrange(v):
    x = num(v["x"])
    p, rows = lagrange(parse_vector(v["X"]), parse_vector(v["Y"]), x)
    columns = ["i", "X[i]", "Y[i]", "L_i", "L_i * Y[i]"]
    return columns, rows, f"✨ P({x:g}) = {p:.6f}"


def run_trapezoid(v):
    area, h, rows = trapezoid(make_function(v["f"]), num(v["a"]), num(v["b"]), whole(v["n"]))
    columns = ["i", "x_i", "f(x_i)", "weight", "weight * f(x_i)"]
    return columns, rows, f"h = {h:g}      ✨ I ≈ {area:.6f}"


FORMULA_HELP = ("💡 اكتب علامة الضرب صراحة (مثال: 4*x بدلاً من 4x)\n"
                "العمليات: +  -  *  /  ** (للأس) ، والدوال مثل sin(x) و sqrt(x) و exp(x)")
MATRIX_HELP = "💡 افصل بين الأرقام بفاصلة (,) وبين الصفوف بفاصلة منقوطة (;)"
LAGRANGE_HELP = "💡 افصل بين الأرقام بفاصلة (مثال: 1, 2, 4)"

F = "الدالة الرياضية f(x) :"
TOL = "نسبة الخطأ (e) :"
MAX_N = "أقصى عدد للتكرارات (n) :"
A_FIELD = ("A", "مصفوفة المعاملات (A) :", "4,1,-1 ; 1,5,1 ; -1,1,6")
B_FIELD = ("b", "متجه الثوابت (b) :", "8,-11,-3")
Y_FIELD = ("y", "القيم الابتدائية (y) :", "0,0,0")
N_FIELD = ("n", "عدد التكرارات (n) :", "20")

# Each field is (key, label, initial example value [, list of choices]).
# The initial values are the ready-made example for each method.
METHODS = {
    "Bisection": dict(
        button="1. طريقة تنصيف الفترات (Bisection)", color="#27AE60", help=FORMULA_HELP, run=run_bisection,
        fields=[("f", F, "x**3 - x - 2"), ("a", "الفترة الأولى (a) :", "1"), ("b", "الفترة الثانية (b) :", "2"),
                ("tol", TOL, "0.0001"), ("n", MAX_N, "50")]),
    "Secant": dict(
        button="2. طريقة القاطع (Secant Method)", color="#2980B9", help=FORMULA_HELP, run=run_secant,
        fields=[("f", F, "x**3 - x - 2"), ("a", "النقطة الأولى (x0) :", "1"), ("b", "النقطة الثانية (x1) :", "2"),
                ("tol", TOL, "0.0001"), ("n", MAX_N, "50")]),
    "Newton": dict(
        button="3. طريقة نيوتن-رافسون (Newton-Raphson)", color="#8E44AD", help=FORMULA_HELP, run=run_newton,
        fields=[("f", F, "x**3 - x - 2"), ("df", "مشتقة الدالة df(x) :", "3*x**2 - 1"),
                ("x0", "التخمين الابتدائي (x0) :", "1"), ("tol", TOL, "0.0001"), ("n", MAX_N, "50")]),
    "Diff": dict(
        button="4. الاشتقاق العددي (Numerical Diff)", color="#C0392B", help=FORMULA_HELP, run=run_diff,
        fields=[("f", F, "sin(x)"), ("a", "بداية الفترة (a) :", "0"), ("b", "نهاية الفترة (b) :", "0.5"),
                ("h", "قيمة الخطوة (h) :", "0.1"), ("x0", "النقطة المراد اشتقاقها (x0) :", "1"),
                ("formula", "صيغة الاشتقاق :", "Central (مركزية)", list(DIFF_FORMULAS))]),
    "Gauss": dict(
        button="5. الحذف لغاوس (Gaussian Elimination)", color="#D35400", help=MATRIX_HELP, run=run_gauss,
        fields=[A_FIELD, B_FIELD]),
    "Jacobi": dict(
        button="6. طريقة جاكوبي (Jacobi Method)", color="#16A085", help=MATRIX_HELP,
        run=make_iterative_runner(jacobi), fields=[A_FIELD, B_FIELD, Y_FIELD, N_FIELD]),
    "GaussSeidel": dict(
        button="7. طريقة غاوس-سيدل (Gauss-Seidel)", color="#E67E22", help=MATRIX_HELP,
        run=make_iterative_runner(gauss_seidel), fields=[A_FIELD, B_FIELD, Y_FIELD, N_FIELD]),
    "Lagrange": dict(
        button="8. استيفاء لاغرانج (Lagrange Interpolation)", color="#2C3E50", help=LAGRANGE_HELP, run=run_lagrange,
        fields=[("X", "قيم المتغير (X) :", "1, 2, 4"), ("Y", "قيم الدالة (Y) :", "1, 4, 16"),
                ("x", "قيمة x المراد حسابها :", "3")]),
    "Trapezoid": dict(
        button="9. التكامل العددي - شبه المنحرف (Trapezoidal)", color="#E91E63", help=FORMULA_HELP, run=run_trapezoid,
        fields=[("f", F, "x**2"), ("a", "الحد الأدنى للتكامل (a) :", "0"), ("b", "الحد الأعلى للتكامل (b) :", "1"),
                ("n", "عدد الفترات الجزئية (n) :", "4")]),
}


# ================================================================= 4. THE APP
BG, WHITE, TEXT = "#F4F6F9", "#FFFFFF", "#2C3E50"


def rtl(text):
    """Add a right-to-left mark so Arabic text is laid out correctly."""
    return f"{text} \u200F"


class NumericalMethodsApp:
    def __init__(self, root):
        self.root = root
        root.title(rtl("حاسبة التحليل العددي الشاملة | Numerical Analysis Calculator"))
        root.geometry("650x850")
        root.configure(bg=BG)
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Treeview", font=("Segoe UI", 11), rowheight=28)
        style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"), background="#34495E", foreground="white")
        self.method = None
        self.entries = {}
        self.show_menu()

    def clear(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    # ---------------------------------------------------------- main menu
    def show_menu(self):
        self.clear()
        tk.Label(self.root, text=rtl("حاسبة التحليل العددي الشاملة"), font=("Segoe UI", 20, "bold"),
                 bg=BG, fg=TEXT).pack(pady=(25, 0))
        tk.Label(self.root, text=rtl("يرجى اختيار الطريقة الرياضية للبدء"), font=("Segoe UI", 12),
                 bg=BG, fg="#7F8C8D").pack(pady=(5, 15))
        for name, m in METHODS.items():
            tk.Button(self.root, text=rtl(m["button"]), font=("Segoe UI", 12, "bold"), bg=m["color"], fg="white",
                      activebackground="#34495E", activeforeground="white", relief="flat", pady=8,
                      cursor="hand2", command=lambda n=name: self.show_form(n)).pack(fill=tk.X, padx=40, pady=5)

    # --------------------------------------------------------- input form
    def show_form(self, name):
        self.clear()
        self.method = name
        m = METHODS[name]

        tk.Label(self.root, text=rtl(m["button"][3:]), font=("Segoe UI", 18, "bold"),
                 bg=BG, fg=m["color"]).pack(pady=(25, 5))

        box = tk.LabelFrame(self.root, text=rtl(" إدخال المعطيات "), font=("Segoe UI", 12, "bold"),
                            bg=WHITE, fg=TEXT, padx=10, pady=10)
        box.pack(fill=tk.X, padx=30, pady=10)
        tk.Label(box, text=rtl(m["help"]), font=("Segoe UI", 10), justify="right", bg="#FFF9C4", fg="#7D6608",
                 padx=10, pady=8).pack(fill=tk.X, pady=(0, 10))

        form = tk.Frame(box, bg=WHITE)
        form.pack(fill=tk.X)
        form.columnconfigure(0, weight=1)          # the entry column takes the free space
        self.entries = {}
        for row, (key, label, default, *choices) in enumerate(m["fields"]):
            tk.Label(form, text=rtl(label), font=("Segoe UI", 11, "bold"), bg=WHITE).grid(
                row=row, column=1, sticky="e", padx=10, pady=8)
            if choices:
                entry = ttk.Combobox(form, values=choices[0], state="readonly", width=10, font=("Arial", 12))
            else:
                entry = tk.Entry(form, width=10, font=("Arial", 13), justify="center")
            entry.grid(row=row, column=0, sticky="we", padx=10, pady=8)
            if choices:
                entry.set(default)
            else:
                entry.insert(0, default)
            self.entries[key] = entry

        buttons = tk.Frame(self.root, bg=BG)
        buttons.pack(pady=20)
        tk.Button(buttons, text=rtl("رجوع للقائمة"), font=("Segoe UI", 12), bg="#95A5A6", fg="white",
                  relief="flat", width=12, pady=8, cursor="hand2", command=self.show_menu).grid(row=0, column=0, padx=8)
        tk.Button(buttons, text=rtl("🧹 مسح القيم"), font=("Segoe UI", 12), bg="#E74C3C", fg="white",
                  relief="flat", width=12, pady=8, cursor="hand2", command=self.clear_values).grid(row=0, column=1, padx=8)
        tk.Button(buttons, text=rtl("🚀 ابدأ الحساب"), font=("Segoe UI", 14, "bold"), bg="#27AE60", fg="white",
                  relief="flat", width=16, pady=8, cursor="hand2", command=self.calculate).grid(row=0, column=2, padx=8)

    def clear_values(self):
        """Empty every input field (the drop-down goes back to its first choice)."""
        for entry in self.entries.values():
            if isinstance(entry, ttk.Combobox):
                entry.current(0)
            else:
                entry.delete(0, tk.END)
        first = next(iter(self.entries.values()))
        first.focus_set()

    # -------------------------------------------------------- calculation
    def calculate(self):
        values = {key: entry.get() for key, entry in self.entries.items()}
        try:
            columns, rows, summary = METHODS[self.method]["run"](values)
        except Exception as error:
            messagebox.showerror("خطأ", str(error))
            return
        self.show_results(columns, rows, summary)

    # ------------------------------------------------------------ results
    def show_results(self, columns, rows, summary):
        m = METHODS[self.method]
        win = tk.Toplevel(self.root)
        win.title(rtl("تقرير النتائج | " + m["button"][3:]))
        win.geometry("900x520")
        win.configure(bg=BG)

        tk.Label(win, text=rtl("📋 " + m["button"][3:]), font=("Segoe UI", 16, "bold"),
                 bg=BG, fg="#34495E").pack(pady=12)

        # Columns and values are reversed so the table reads right-to-left.
        columns = columns[::-1]
        frame = tk.Frame(win, bg=BG)
        frame.pack(fill=tk.BOTH, expand=True, padx=20)
        tree = ttk.Treeview(frame, columns=columns, show="headings")
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=90, anchor="center")
        for row in rows:
            row = [round(v, 6) if isinstance(v, float) else v for v in row]
            tree.insert("", tk.END, values=row[::-1])
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        result = tk.Frame(win, bg=WHITE, highlightbackground=m["color"], highlightthickness=2, padx=10, pady=10)
        result.pack(fill=tk.X, padx=40, pady=15)
        tk.Label(result, text=rtl(summary), font=("Segoe UI", 15, "bold"), bg=WHITE, fg=m["color"]).pack()


if __name__ == "__main__":
    root = tk.Tk()
    NumericalMethodsApp(root)
    root.mainloop()