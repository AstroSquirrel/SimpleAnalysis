# Учебная (ознакомительная) практика
# Индивидуальное задание «SimpleAnalysis»
# Выполнил: Куксгаузен В.В.

import math
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = "data"
LOW, HIGH, COUNT = -10000, 10000, 1000


# ---------- 1. Получение данных ----------


def generate_dataset(seed=2024):
    """Генерирует 1000 целых чисел в диапазоне [-10000; 10000]
    и сохраняет их в CSV-файл."""
    rng = np.random.default_rng(seed)
    numbers = rng.integers(LOW, HIGH + 1, size=COUNT)
    df = pd.DataFrame({"value": numbers})
    df.to_csv(f"{DATA_DIR}/dataset.csv", index=False, encoding="utf-8")
    return df


def load_series(path):
    """Читает CSV-файл и возвращает объект Series."""
    df = pd.read_csv(path)
    return pd.Series(df["value"], name="Значения")


def make_raw_file(path, seed=7):
    """Формирует второй набор данных в текстовом файле.
    Чтобы приблизить его к реальным данным, в файл намеренно
    добавлены ошибки ввода: пустые строки, текст, пробелы,
    дробные числа с запятой и значения вне допустимого диапазона."""
    random.seed(seed)
    lines = [str(random.randint(LOW, HIGH)) for _ in range(COUNT)]
    garbage = ["", "н/д", "NaN", "abc", "  ", "15000", "-25000", "99999", "?"]
    for _ in range(60):
        pos = random.randint(0, len(lines))
        lines.insert(pos, random.choice(garbage))
    for i in random.sample(range(len(lines)), 20):
        if lines[i].lstrip("-").isdigit():
            lines[i] = f"  {lines[i]},5 "
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def check_value(text):
    """Проверяет одно значение из файла.
    Возвращает пару (число, None), если значение корректное,
    или (None, причина), если значение относится к «мусору»."""
    text = str(text).strip()
    if text == "":
        return None, "пустая строка"
    text = text.replace(",", ".")
    try:
        number = float(text)
    except ValueError:
        return None, "не число"
    if math.isnan(number):
        return None, "не число"
    if number != int(number):
        return None, "дробное число"
    number = int(number)
    if number < LOW or number > HIGH:
        return None, "вне диапазона"
    return number, None


def clean_series(raw):
    """Очищает набор от «цифрового мусора».
    Возвращает очищенный Series и количество удалённых
    значений по причинам."""
    good = []
    removed = {}
    for value in raw:
        number, reason = check_value(value)
        if reason is None:
            good.append(number)
        else:
            removed[reason] = removed.get(reason, 0) + 1
    return pd.Series(good, dtype="int64"), removed


# ---------- 2. Числовые характеристики ----------


def std_manual(values):
    """Среднеквадратическое отклонение (выборочное) по формуле."""
    n = len(values)
    mean = sum(values) / n
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))


def describe(series):
    counts = series.value_counts()
    repeated = counts[counts > 1]
    return {
        "Количество значений": len(series),
        "Минимальное значение": series.min(),
        "Максимальное значение": series.max(),
        "Сумма чисел": series.sum(),
        "Среднее значение": round(series.mean(), 2),
        "Среднеквадратическое отклонение (pandas)": round(series.std(), 2),
        "Среднеквадратическое отклонение (по формуле)": round(
            std_manual(list(series)), 2
        ),
        "Число значений, встречающихся более одного раза": len(repeated),
        "Всего элементов среди повторяющихся": int(repeated.sum()),
        "Лишних (повторных) элементов": int(repeated.sum() - len(repeated)),
    }, repeated


def print_and_save(stats, repeated, path):
    lines = [
        "Стандартные числовые характеристики набора данных Series",
        "-" * 60,
    ]
    for name, value in stats.items():
        lines.append(f"{name}: {value}")
    lines.append("Повторяющиеся значения (значение: количество):")
    for value, cnt in repeated.items():
        lines.append(f"   {value}: {cnt}")
    text = "\n".join(lines)
    print(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---------- 3. Разделение и суммирование ----------


def split_by_sign(series):
    return {
        "Отрицательные": series[series < 0],
        "Нулевые": series[series == 0],
        "Положительные": series[series > 0],
    }


def sums_by_ranges(series, step=2000):
    bins = list(range(LOW, HIGH + step, step))
    labels = [f"{a}…{b}" for a, b in zip(bins[:-1], bins[1:])]
    groups = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    table = series.groupby(groups, observed=False).agg(["count", "sum"])
    table.columns = ["Количество", "Сумма"]
    return table


def round_to_hundreds(x):
    """Округление до сотен по математическому правилу (0,5 - от нуля)."""
    sign = -1 if x < 0 else 1
    return sign * math.floor(abs(x) / 100 + 0.5) * 100


# ---------- 4. Визуализация ----------


def save_plot(name):
    plt.tight_layout()
    plt.savefig(f"{DATA_DIR}/{name}.png", dpi=150)
    plt.show()


def line_plot(series):
    plt.figure(figsize=(10, 5))
    plt.plot(series.index, series.values, linewidth=0.8, color="tab:blue")
    plt.title("Линейный график исходного набора данных")
    plt.xlabel("Порядковый номер элемента")
    plt.ylabel("Значение")
    plt.grid(alpha=0.3)
    save_plot("1_line")


def histogram(rounded):
    plt.figure(figsize=(10, 5))
    edges = np.arange(LOW - 50, HIGH + 51, 100)
    plt.hist(
        rounded,
        bins=edges,
        color="tab:orange",
        edgecolor="black",
        linewidth=0.3,
    )
    plt.title("Гистограмма значений, округлённых до сотен")
    plt.xlabel("Значение (округлено до сотен)")
    plt.ylabel("Частота")
    plt.grid(axis="y", alpha=0.3)
    save_plot("2_hist")


def sorted_plot(df):
    plt.figure(figsize=(10, 5))
    plt.plot(
        df.index,
        df["По возрастанию"],
        label="По возрастанию",
        color="tab:green",
    )
    plt.plot(df.index, df["По убыванию"], label="По убыванию", color="tab:red")
    plt.title("Отсортированные значения набора данных")
    plt.xlabel("Порядковый номер элемента")
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("3_sorted")


def ranges_plot(table):
    plt.figure(figsize=(10, 5))
    plt.bar(
        table.index.astype(str),
        table["Сумма"],
        color=["tab:red" if v < 0 else "tab:blue" for v in table["Сумма"]],
    )
    plt.title("Сумма значений по диапазонам")
    plt.xlabel("Диапазон значений")
    plt.ylabel("Сумма")
    plt.ticklabel_format(axis="y", style="plain")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    save_plot("4_ranges")


def merged_plots(merged):
    plt.figure(figsize=(10, 5))
    plt.plot(
        merged.index,
        merged["Набор 1"],
        linewidth=0.7,
        label="Набор 1 (dataset.csv)",
    )
    plt.plot(
        merged.index,
        merged["Набор 2"],
        linewidth=0.7,
        label="Набор 2 (raw_data.txt)",
        alpha=0.7,
    )
    plt.title("Объединённый набор данных")
    plt.xlabel("Порядковый номер элемента")
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(alpha=0.3)
    save_plot("5_merged_lines")

    plt.figure(figsize=(6, 6))
    plt.scatter(merged["Набор 1"], merged["Набор 2"], s=8, alpha=0.6)
    plt.title("Диаграмма рассеяния: Набор 1 и Набор 2")
    plt.xlabel("Набор 1")
    plt.ylabel("Набор 2")
    plt.grid(alpha=0.3)
    save_plot("6_scatter")


# ---------- Основная программа ----------


def main():
    import os

    os.makedirs(DATA_DIR, exist_ok=True)

    # получение данных
    generate_dataset()
    series = load_series(f"{DATA_DIR}/dataset.csv")
    print("Первые 10 значений Series:")
    print(series.head(10).to_string())
    print("\nСводная информация:")
    print(f"Тип объекта: {type(series).__name__}, тип данных: {series.dtype}")
    print(
        f"Количество элементов: {series.size}, "
        f"объём в памяти: {series.memory_usage(deep=True)} байт"
    )
    print(
        f"Пропусков: {series.isna().sum()}, вне диапазона: "
        f"{((series < LOW) | (series > HIGH)).sum()}\n"
    )

    # числовые характеристики
    stats, repeated = describe(series)
    print_and_save(stats, repeated, f"{DATA_DIR}/stats.txt")

    # разделение по знаку и суммы по диапазонам
    print("\nРазделение данных по знаку:")
    for name, part in split_by_sign(series).items():
        print(f"{name}: количество = {len(part)}, сумма = {part.sum()}")
    table = sums_by_ranges(series)
    print("\nСуммы по диапазонам:")
    print(table.to_string())
    with open(f"{DATA_DIR}/stats.txt", "a", encoding="utf-8") as f:
        f.write("\n\nСуммы по диапазонам:\n" + table.to_string())

    # визуализация исходных данных
    rounded = series.apply(round_to_hundreds)
    print("\nПримеры округления до сотен:")
    for x, r in list(zip(series, rounded))[:5]:
        print(f"{x} -> {r}")
    print(
        "Проверка граничных случаев:",
        ", ".join(
            f"{x} -> {round_to_hundreds(x)}"
            for x in (150, 250, -150, 1249, 1250)
        ),
    )
    line_plot(series)
    histogram(rounded)

    # DataFrame с отсортированными столбцами
    df = pd.DataFrame({"Исходные": series})
    df["По возрастанию"] = series.sort_values().reset_index(drop=True)
    df["По убыванию"] = series.sort_values(ascending=False).reset_index(
        drop=True
    )
    print("\nDataFrame (первые 10 строк):")
    print(df.head(10).to_string())
    df.to_csv(
        f"{DATA_DIR}/dataframe.csv", index=False, encoding="utf-8-sig", sep=";"
    )
    sorted_plot(df)
    ranges_plot(table)

    # второй источник: очистка и объединение
    make_raw_file(f"{DATA_DIR}/raw_data.txt")
    with open(f"{DATA_DIR}/raw_data.txt", encoding="utf-8") as f:
        raw = pd.Series(f.read().split("\n"))
    print(f"\nВторой набор: строк в файле = {len(raw)}")
    clean, removed = clean_series(raw)
    print(
        f"После очистки осталось значений: {len(clean)} "
        f"(удалено {len(raw) - len(clean)})"
    )
    print("Удалено по причинам:")
    for reason, cnt in removed.items():
        print(f"   {reason}: {cnt}")
    merged = pd.concat(
        [series.rename("Набор 1"), clean.rename("Набор 2")], axis=1
    ).dropna()
    merged = merged.astype(int)
    print("\nОбъединённый набор (первые 5 строк):")
    print(merged.head().to_string())
    summary = merged.describe().round(2)
    summary.index = [
        "Количество",
        "Среднее",
        "Ст. отклонение",
        "Минимум",
        "25%",
        "Медиана",
        "75%",
        "Максимум",
    ]
    print(summary.to_string())
    corr = merged["Набор 1"].corr(merged["Набор 2"])
    print(f"\nКоэффициент корреляции Пирсона: {corr:.4f}")
    merged.to_csv(
        f"{DATA_DIR}/merged.csv", index=False, encoding="utf-8-sig", sep=";"
    )
    merged_plots(merged)


if __name__ == "__main__":
    main()
