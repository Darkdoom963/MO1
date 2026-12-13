import numpy as np
import pandas as pd
from .model import LP
from .solve import solve_lp, elastic_filter
from .verify import verify


def _add_rows(lp, A_new, b_new, senses, names):
    l = lp.copy()
    l.A = np.vstack([l.A, A_new])
    l.b = np.concatenate([l.b, b_new])
    l.senses += senses
    l.row_names += names
    return l


def build_scenarios(lp: LP, base) -> dict:
    """Дефицит и стресс строятся от теневых цен: режем самые «ценные» ресурсы."""
    cand = lp.meta.get("resource_rows", list(range(len(lp.b))))
    order = [int(i) for i in np.argsort(-base.shadow) if i in cand and base.shadow[i] > 1e-9]
    order += [i for i in cand if i not in order]
    i1, i2 = order[0], order[1]

    deficit = lp.copy()
    deficit.b[i1] *= 0.8

    stress = lp.copy()
    stress.b[i1] *= 0.7
    stress.b[i2] *= 0.7

    sc = {
        "baseline": ("Базовый", lp),
        "deficit": (f"Дефицитный: «{lp.row_names[i1]}» -20%", deficit),
    }
    if "demand_rows" in lp.meta:
        up = lp.copy()
        up.b[lp.meta["demand_rows"]] *= 1.2
        sc["demand_up"] = ("Спрос на все изделия +20%", up)
    sc["stress"] = (f"Стрессовый: «{lp.row_names[i1]}» -30% и «{lp.row_names[i2]}» -30%", stress)

    # стресс + контрактные минимумы (80% базового плана) -> несовместность для диагностики
    idx = [j for j in range(len(lp.c)) if base.x[j] > 1e-9]
    A_new = np.zeros((len(idx), len(lp.c)))
    for k, j in enumerate(idx):
        A_new[k, j] = 1.0
    sc["stress_contract"] = (
        "Стресс + контрактные минимумы (диагностика несовместности)",
        _add_rows(stress, A_new, 0.8 * base.x[idx], [">="] * len(idx),
                  [f"Контракт: {lp.var_names[j]} >= 80% базового плана" for j in idx]))
    return sc


def run_scenarios(lp: LP, base, method="highs-ds", presolve=True):
    rows, sols = [], {}
    m0 = len(lp.b)
    for key, (desc, l) in build_scenarios(lp, base).items():
        sol = solve_lp(l, method, presolve)
        sols[key] = sol
        rec = {"scenario": key, "description": desc, "status": sol.status_name,
               "objective": sol.obj if sol.status == 0 else np.nan}
        if sol.status == 0:
            ver = verify(l, sol.x, sol.obj, sol.shadow)
            rec["verified"] = bool(ver["выполнено"].all())
            rec["delta_actual"] = sol.obj - base.obj
            rec["delta_forecast_by_shadow"] = float(base.shadow @ (l.b[:m0] - lp.b))
            groups = l.meta.get("var_groups", l.var_names)
            agg = {}
            for g, v in zip(groups, sol.x):
                agg[g] = agg.get(g, 0.0) + float(v)
            rec.update(agg)
            rec["conflict"] = ""
        elif sol.status == 2:
            conf = elastic_filter(l)
            rec["conflict"] = "; ".join(f"{n} (нарушение {v:.2f})" for n, v in conf)
        rows.append(rec)
    return pd.DataFrame(rows), sols


def shadow_price_range(lp: LP, base, row: int, factors=None):
    """Численная оценка интервала правой части, где теневая цена строки остаётся верной
    (сетка 2% от b). Возвращает (b_min, b_max)."""
    factors = np.linspace(0.5, 1.5, 51) if factors is None else factors
    k0 = int(np.argmin(np.abs(factors - 1.0)))
    ok = []
    for f in factors:
        l = lp.copy()
        l.b[row] = lp.b[row] * f
        s = solve_lp(l)
        pred = base.obj + base.shadow[row] * (f - 1.0) * lp.b[row]
        ok.append(s.status == 0 and abs(s.obj - pred) <= 1e-6 * (1 + abs(s.obj)))
    lo = hi = k0
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    while hi + 1 < len(factors) and ok[hi + 1]:
        hi += 1
    return lp.b[row] * factors[lo], lp.b[row] * factors[hi]