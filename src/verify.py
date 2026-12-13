import numpy as np
import pandas as pd
from .model import LP


def verify(lp: LP, x, obj_solver: float, shadow=None, tol: float = 1e-7) -> pd.DataFrame:
    """Независимая проверка на NumPy, без обращения к объекту солвера."""
    x = np.asarray(x, float)
    ax = lp.A @ x
    le = np.array([s == "<=" for s in lp.senses])
    viol = np.where(le, ax - lp.b, lp.b - ax)           # >0 — нарушение
    obj = float(lp.c @ x)
    rows = []

    def add(name, value, tolerance):
        rows.append({"проверка": name, "значение": float(value),
                     "допуск": float(tolerance), "выполнено": bool(value <= tolerance)})

    add("макс. нарушение ограничений Ax<=b / Ax>=b", max(viol.max(), 0.0), tol)
    add("макс. нарушение x >= 0", max(-x.min(), 0.0), tol)
    add("|цель пересчитанная - цель солвера|", abs(obj - obj_solver), 1e-7 * (1 + abs(obj)))
    if shadow is not None:
        sgn = 1.0 if lp.sense == "max" else -1.0
        sr = np.where(le, 1.0, -1.0)
        rc = lp.c - lp.A.T @ shadow
        slack = np.maximum(-viol, 0.0)
        add("двойств. допустимость: знак теневых цен", max((-(sgn * sr * shadow)).max(), 0.0), 1e-6)
        add("двойств. допустимость: reduced costs", max((sgn * rc).max(), 0.0), 1e-6)
        add("компл. нежёсткость (x_j * rc_j)", np.abs(x * rc).max(), 1e-6)
        add("компл. нежёсткость (y_i * запас_i)", np.abs(shadow * slack).max(), 1e-6)
        add("сильная двойственность |b^T y - c^T x|", abs(lp.b @ shadow - obj), 1e-6 * (1 + abs(obj)))
    return pd.DataFrame(rows)