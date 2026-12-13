import json
from pathlib import Path
import numpy as np


def variant_number(N: int, Q: int, Y: int = 26) -> int:
    return 1 + ((17 * N + 7 * Q + Y) % 20)


def make_seed(N: int, Q: int) -> int:
    return 10000 + 100 * Q + N


def generate_variant17(seed: int, n_products: int = 8, n_ovens: int = 3) -> dict:
    """Вариант 17: пекарня, 8 изделий, 3 печи, max прибыли.
    Единицы: цена/себестоимость — руб./шт., время — печь-мин/шт., ёмкость — мин/смена,
    мука — кг/шт. и кг/смена, спрос — шт./смена."""
    rng = np.random.default_rng(seed)
    names = ["Хлеб пшеничный", "Батон нарезной", "Багет", "Круассан",
             "Булочка с маком", "Пирожок с капустой", "Ватрушка", "Кекс"]
    assert n_products == len(names)

    price = rng.integers(30, 151, size=n_products).astype(float)
    var_cost = np.round(price * (1 - rng.uniform(0.25, 0.45, size=n_products)), 2)
    flour = np.round(rng.uniform(0.04, 0.45, size=n_products), 3)

    base_time = rng.uniform(0.5, 4.0, size=n_products)
    oven_factor = rng.uniform(0.8, 1.3, size=n_ovens)
    t = np.round(base_time[None, :] * oven_factor[:, None]
                 * rng.uniform(0.9, 1.1, size=(n_ovens, n_products)), 2)

    # часть пар «печь–изделие» технологически запрещена, но у каждого изделия есть хотя бы одна печь
    forbidden = rng.random((n_ovens, n_products)) < 0.2
    for j in range(n_products):
        if forbidden[:, j].all():
            forbidden[rng.integers(n_ovens), j] = False

    demand = rng.integers(30, 151, size=n_products).astype(float)

    # ёмкость печей = 50% от нагрузки, нужной для покрытия всего спроса в самых быстрых печах
    best = np.where(forbidden, np.inf, t).min(axis=0)
    load = float(best @ demand)
    share = rng.uniform(0.8, 1.2, size=n_ovens)
    share /= share.sum()
    capacity = np.round(0.5 * load * share)
    flour_cap = round(0.8 * float(flour @ demand), 1)

    return {
        "variant": 17, "seed": seed, "sense": "max",
        "products": names,
        "ovens": [f"Печь {i + 1}" for i in range(n_ovens)],
        "units": {"price": "руб./шт.", "time": "печь-мин/шт.", "capacity": "мин/смена",
                  "flour": "кг/шт.", "flour_cap": "кг/смена", "demand": "шт./смена"},
        "price": price.tolist(),
        "var_cost": var_cost.tolist(),
        "flour": flour.tolist(),
        "time": [[None if forbidden[i, j] else float(t[i, j]) for j in range(n_products)]
                 for i in range(n_ovens)],
        "oven_capacity": capacity.tolist(),
        "flour_cap": flour_cap,
        "demand": demand.tolist(),
    }


def save_json(data: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)