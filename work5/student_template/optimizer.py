"""
Гибридный метод оптимизации: генетический алгоритм + метод ломаных (Пиявского), вариант № 3.
Автор: <Фамилия И. О.>, группа <...>.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=150,
    elite=2,
    tournament=2,
    p_cross=0.9,
    eta_c=15.0,
    p_mut=0.2,
    sigma0=0.10,
    sigma_end=0.005,
    local_share=0.25,
    pl_cycles=6,
    pl_radius=0.1,
    pl_shrink=0.3,
    pl_r=1.5,
    pl_tol=1e-10,
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.path = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.path.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots,
                "path": self.path}


# ------------------------------------------------------------- компоненты гибрида
def _reflect(X, lo, hi):
    w = hi - lo
    Y = (X - lo) % (2 * w)
    Y = np.where(Y > w, 2 * w - Y, Y)
    return lo + Y


def _tournament(fit, rng, k, n):
    cand = rng.integers(0, len(fit), size=(n, k))
    return cand[np.arange(n), np.argmin(fit[cand], axis=1)]


def _sbx(p1, p2, rng, eta):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return c1, c2


def global_stage(B: Budget, rng, budget, pop_size, elite, tournament, p_cross, eta_c,
                 p_mut, sigma0, sigma_end, **_):
    B.stage("ГА")
    if budget <= 0:
        return
    lo, hi = B.lo, B.hi
    width = hi - lo
    stop = B.nfe + budget

    n0 = min(pop_size, budget)
    pop = rng.uniform(lo, hi, size=(n0, 2))
    fit = np.array([B.eval(x) for x in pop])
    B.snap("ГА: старт", pop)

    mid_done = False
    while B.nfe < stop:
        t = 1 - (stop - B.nfe) / budget
        sigma = width * sigma0 * (sigma_end / sigma0) ** t

        order = np.argsort(fit)
        n_elite = min(elite, len(pop))
        n_child = pop_size - n_elite

        idx = _tournament(fit, rng, tournament, n_child + n_child % 2)
        parents = pop[idx]
        children = parents.copy()
        for j in range(0, len(parents), 2):
            if rng.random() < p_cross:
                children[j], children[j + 1] = _sbx(parents[j], parents[j + 1], rng, eta_c)
        children = children[:n_child]

        mask = rng.random(children.shape) < p_mut
        children = children + mask * rng.normal(0.0, 1.0, children.shape) * sigma
        children = _reflect(children, lo, hi)

        n_eval = min(n_child, stop - B.nfe)
        children = children[:n_eval]
        child_fit = np.array([B.eval(x) for x in children])

        pop = np.vstack([pop[order[:n_elite]], children])
        fit = np.concatenate([fit[order[:n_elite]], child_fit])

        if not mid_done and B.nfe >= stop - budget // 2:
            B.snap("ГА: середина", pop)
            mid_done = True

    B.snap("ГА: конец", pop)


def piyavskii(phi, a, b, n_evals, r=1.5, tol=1e-10, known=()):
    X = [a, b] + [t for t, _ in known if a < t < b]
    F = [None, None] + [v for t, v in known if a < t < b]
    used = 0
    for i in (0, 1):
        if used >= n_evals:
            break
        F[i] = phi(X[i])
        used += 1
    pts = [(x, v) for x, v in zip(X, F) if v is not None and np.isfinite(v)]
    if len(pts) < 2:
        return pts
    pts.sort()
    X = np.array([p[0] for p in pts])
    F = np.array([p[1] for p in pts])

    while used < n_evals:
        dX = np.diff(X)
        dF = np.diff(F)
        slope = np.max(np.abs(dF) / np.maximum(dX, 1e-300))
        L = r * max(slope, 1e-8)
        R = 0.5 * (F[:-1] + F[1:]) - 0.5 * L * dX
        i = int(np.argmin(R))
        if R[i] >= F.min() - tol or dX[i] < 1e-12 * (b - a):
            break
        x_new = 0.5 * (X[i] + X[i + 1]) - dF[i] / (2 * L)
        x_new = min(max(x_new, X[i]), X[i + 1])
        f_new = phi(x_new)
        used += 1
        if not np.isfinite(f_new):
            break
        X = np.insert(X, i + 1, x_new)
        F = np.insert(F, i + 1, f_new)
    return list(zip(X, F))


def local_stage(B: Budget, rng, budget, pl_cycles, pl_radius, pl_shrink, pl_r, pl_tol, **_):
    B.stage("метод ломаных")
    stop = B.nfe + budget
    if budget <= 0:
        return
    if B.best_x is None:
        B.eval(rng.uniform(B.lo, B.hi))
    width = B.hi - B.lo
    radius = pl_radius * width
    trial = []

    for c in range(pl_cycles):
        for k in (0, 1):
            left = stop - B.nfe
            calls_left = 2 * (pl_cycles - c) - k
            n = left // calls_left
            if n < 3:
                continue
            x0 = B.best_x.copy()
            a = max(B.lo[k], x0[k] - radius[k])
            b = min(B.hi[k], x0[k] + radius[k])

            def phi(t, x0=x0, k=k):
                x = x0.copy()
                x[k] = t
                trial.append(x)
                return B.eval(x)

            piyavskii(phi, a, b, n, pl_r, pl_tol, known=[(x0[k], B.best_f)])
        radius = radius * pl_shrink

    if trial:
        B.snap("метод ломаных: точки", trial)


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    n_local = int(max_nfe * p["local_share"])
    global_stage(B, rng, max_nfe - n_local, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()
