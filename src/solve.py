import time
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import linprog
from .model import LP

STATUS_NAME = {0: "optimal", 1: "iteration/time limit", 2: "infeasible",
               3: "unbounded", 4: "numerical difficulties"}

STATUS_TEXT = {
    0: "Найден оптимум: допустимая область непуста, цель ограничена, план оптимален.",
    1: "Достигнут лимит итераций/времени: решение не гарантированно оптимально.",
    2: "Задача несовместна: требования противоречат друг другу (см. эластичный фильтр).",
    3: "Цель неограниченна: в модели не хватает ограничения (ошибка постановки).",
    4: "Численные трудности: проверить масштаб данных.",
}


@dataclass
class Solution:
    status: int
    status_name: str
    message: str
    nit: Optional[int]
    time: float
    x: Optional[np.ndarray] = None
    obj: float = float("nan")
    shadow: Optional[np.ndarray] = None       # d(цель)/d(правая часть) для исходных строк
    slack: Optional[np.ndarray] = None        # запас (>=0)
    reduced_cost: Optional[np.ndarray] = None  # c - A^T y


def _row_sign(lp: LP) -> np.ndarray:
    return np.array([1.0 if s == "<=" else -1.0 for s in lp.senses])


def solve_lp(lp: LP, method: str = "highs-ds", presolve: bool = True,
             time_limit: float = 60.0, verbose: bool = False) -> Solution:
    sr = _row_sign(lp)
    A_ub, b_ub = lp.A * sr[:, None], lp.b * sr          # '>=' -> '<=' умножением на -1
    s_obj = 1.0 if lp.sense == "min" else -1.0
    c = s_obj * lp.c                                    # linprog всегда минимизирует
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method=method,
                  options={"presolve": presolve, "time_limit": time_limit, "disp": verbose})
    elapsed = time.perf_counter() - t0
    sol = Solution(res.status, STATUS_NAME.get(res.status, "other"), res.message,
                   getattr(res, "nit", None), elapsed)
    if res.status == 0:
        sol.x = res.x
        sol.obj = float(s_obj * res.fun)
        sol.shadow = res.ineqlin.marginals * s_obj * sr   # пересчёт знаков к исходной постановке
        sol.slack = sr * (lp.b - lp.A @ res.x)
        sol.reduced_cost = lp.c - lp.A.T @ sol.shadow
    return sol


def elastic_filter(lp: LP) -> list:
    """Минимальное суммарное нарушение ограничений для восстановления допустимости.
    Возвращает [(название строки, величина нарушения), ...]."""
    m, n = lp.A.shape
    sr = _row_sign(lp)
    A_ub = np.hstack([lp.A * sr[:, None], -np.eye(m)])
    b_ub = lp.b * sr
    c = np.concatenate([np.zeros(n), np.ones(m)])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    if res.status != 0:
        return []
    s = res.x[n:]
    return [(lp.row_names[i], float(s[i])) for i in range(m) if s[i] > 1e-7]