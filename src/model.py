from dataclasses import dataclass, field
import numpy as np


@dataclass
class LP:
    """max/min c^T x  при  A x (<= или >=) b,  x >= 0."""
    c: np.ndarray
    A: np.ndarray
    b: np.ndarray
    senses: list
    var_names: list
    row_names: list
    sense: str
    meta: dict = field(default_factory=dict)

    def copy(self) -> "LP":
        return LP(self.c.copy(), self.A.copy(), self.b.copy(), list(self.senses),
                  list(self.var_names), list(self.row_names), self.sense, dict(self.meta))


def build_lp(data: dict) -> LP:
    """Переменные x_ij >= 0 — выпуск изделия j в печи i (шт./смена), только допустимые пары.
    Цель: max sum m_j x_ij, m_j = цена - перем. себестоимость (руб./шт.).
    Ограничения: время печей (мин), мука (кг), спрос (шт.)."""
    prods, ovens = data["products"], data["ovens"]
    P, O = len(prods), len(ovens)
    margin = np.array(data["price"]) - np.array(data["var_cost"])
    pairs = [(i, j) for i in range(O) for j in range(P) if data["time"][i][j] is not None]
    n, m = len(pairs), O + 1 + P

    A = np.zeros((m, n))
    for k, (i, j) in enumerate(pairs):
        A[i, k] = data["time"][i][j]          # печь i: мин/шт.
        A[O, k] = data["flour"][j]            # мука: кг/шт.
        A[O + 1 + j, k] = 1.0                 # спрос изделия j: шт.
    b = np.concatenate([data["oven_capacity"], [data["flour_cap"]], data["demand"]]).astype(float)

    row_names = ([f"Мощность: {o}" for o in ovens] + ["Мука"] + [f"Спрос: {p}" for p in prods])
    row_units = ["мин"] * O + ["кг"] + ["шт."] * P
    return LP(
        c=np.array([margin[j] for _, j in pairs], float), A=A, b=b,
        senses=["<="] * m,
        var_names=[f"{prods[j]} | {ovens[i]}" for i, j in pairs],
        row_names=row_names, sense=data["sense"],
        meta={"pairs": pairs, "var_groups": [prods[j] for _, j in pairs],
              "resource_rows": list(range(O + 1)),
              "demand_rows": list(range(O + 1, m)), "row_units": row_units})