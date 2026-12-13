import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_gen import variant_number, make_seed, generate_variant17, save_json, load_json
from src.model import build_lp
from src.solve import solve_lp, STATUS_TEXT
from src.verify import verify
from src.scenarios import run_scenarios, shadow_price_range
from src.report import bar

log = logging.getLogger("lab1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True, help="номер в группе")
    ap.add_argument("--Q", type=int, required=True, choices=[0, 1, 2], help="0=507, 1=517, 2=527")
    ap.add_argument("--Y", type=int, default=26)
    ap.add_argument("--method", default="highs-ds", choices=["highs-ds", "highs-ipm"])
    ap.add_argument("--no-presolve", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(out / "solver_log.txt", "w", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    V = variant_number(args.N, args.Q, args.Y)
    seed = make_seed(args.N, args.Q)
    presolve = not args.no_presolve
    log.info(f"N={args.N} Q={args.Q} Y={args.Y} -> вариант V={V}, seed={seed}")
    if V != 17:
        log.warning("Код реализован для варианта 17 (пекарня).")

    # 1. данные отдельно от модели
    data_path = Path("data") / "variant_data.json"
    save_json(generate_variant17(seed), data_path)
    data = load_json(data_path)

    # 2. модель и решение
    lp = build_lp(data)
    log.info(f"Модель: {len(lp.c)} переменных, {len(lp.b)} ограничений")
    base = solve_lp(lp, args.method, presolve)
    log.info(f"Метод: {args.method}, presolve={presolve}")
    log.info(f"Статус: {base.status} ({base.status_name}); итераций: {base.nit}; время: {base.time:.4f} с")
    log.info(f"Сообщение солвера: {base.message}")
    log.info(f"Интерпретация: {STATUS_TEXT[base.status]}")
    if base.status != 0:
        return

    # 3. решение в предметных терминах
    x = base.x
    pairs = lp.meta["pairs"]
    detail = pd.DataFrame({
        "Изделие": [data["products"][j] for _, j in pairs],
        "Печь": [data["ovens"][i] for i, _ in pairs],
        "Выпуск, шт./смена": x,
        "Маржа, руб./шт.": lp.c,
        "Время печи, мин/шт.": [data["time"][i][j] for i, j in pairs],
        "Вклад в прибыль, руб.": x * lp.c,
        "Reduced cost, руб./шт.": base.reduced_cost})
    by_prod = (detail.groupby("Изделие")[["Выпуск, шт./смена", "Вклад в прибыль, руб."]]
               .sum().reindex(data["products"]))
    by_prod["Спрос, шт./смена"] = data["demand"]
    by_prod["Покрытие спроса, %"] = 100 * by_prod["Выпуск, шт./смена"] / by_prod["Спрос, шт./смена"]
    by_prod = by_prod.reset_index()

    used = lp.A @ x
    res = pd.DataFrame({
        "Ограничение": lp.row_names, "Ед.": lp.meta["row_units"], "Правая часть": lp.b,
        "Использовано": used, "Загрузка, %": 100 * used / lp.b, "Запас": base.slack,
        "Теневая цена, руб. за ед.": base.shadow, "Активно": base.slack <= 1e-7})

    log.info(f"\nМаксимальная прибыль: {base.obj:.2f} руб./смена")
    log.info(f"\nПлан по изделиям:\n{by_prod.round(3).to_string(index=False)}")
    log.info(f"\nПлан по парам изделие–печь:\n{detail.round(3).to_string(index=False)}")
    log.info(f"\nРесурсы и теневые цены:\n{res.round(4).to_string(index=False)}")
    by_prod.to_csv(out / "solution_by_product.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(out / "solution_plan.csv", index=False, encoding="utf-8-sig")
    res.to_csv(out / "solution_resources_shadow_prices.csv", index=False, encoding="utf-8-sig")

    # 4. нулевые переменные
    zeros = detail[detail["Выпуск, шт./смена"] < 1e-9]
    log.info("\nНулевые переменные (почему не производим):")
    for _, r in zeros.iterrows():
        log.info(f"  {r['Изделие']} в {r['Печь']}: reduced cost = {r['Reduced cost, руб./шт.']:.3f} руб./шт. "
                 f"(маржа ниже оценки потреблённых ресурсов на эту величину)")

    # 5. независимая проверка
    ver = verify(lp, x, base.obj, base.shadow)
    log.info(f"\nНезависимая проверка:\n{ver.to_string(index=False)}")
    ver.to_csv(out / "verification.csv", index=False, encoding="utf-8-sig")

    # 6. диапазоны действия теневых цен
    ranges = []
    for i in range(len(lp.b)):
        if base.shadow[i] > 1e-9:
            lo, hi = shadow_price_range(lp, base, i)
            ranges.append({"Ограничение": lp.row_names[i], "Теневая цена": base.shadow[i],
                           "b": lp.b[i], "b_min": lo, "b_max": hi})
    rng_df = pd.DataFrame(ranges)
    log.info(f"\nДиапазоны действия теневых цен (шаг 2%):\n{rng_df.round(3).to_string(index=False)}")
    rng_df.to_csv(out / "shadow_price_ranges.csv", index=False, encoding="utf-8-sig")

    # 7. сценарии
    sc, _ = run_scenarios(lp, base, args.method, presolve)
    log.info(f"\nСценарии:\n{sc.round(3).to_string(index=False)}")
    sc.to_csv(out / "scenarios.csv", index=False, encoding="utf-8-sig")

    # 8. графики
    bar(by_prod["Изделие"], by_prod["Выпуск, шт./смена"], "Оптимальный план выпуска", "шт./смена", out / "plan.png")
    bar(res["Ограничение"], res["Теневая цена, руб. за ед."], "Теневые цены", "руб. на ед. ресурса", out / "shadow_prices.png")
    ok = sc[sc["status"] == "optimal"]
    bar(ok["scenario"], ok["objective"], "Прибыль по сценариям", "руб./смена", out / "scenarios.png")
    log.info(f"\nГотово. Результаты в папке {out.resolve()}")


if __name__ == "__main__":
    main()