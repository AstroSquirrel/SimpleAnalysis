# Тестирование программных модулей проекта SimpleAnalysis
# Запуск: python -m unittest -v test_main.py

import contextlib
import io
import os
import shutil
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")  # графики не выводятся на экран во время тестов

import pandas as pd

import main


class TestCheckValue(unittest.TestCase):
    """Модуль проверки одного значения (очистка данных)."""

    def test_correct_number(self):
        self.assertEqual(main.check_value("1234"), (1234, None))

    def test_negative_with_spaces(self):
        self.assertEqual(main.check_value("  -500 "), (-500, None))

    def test_borders(self):
        self.assertEqual(main.check_value("-10000"), (-10000, None))
        self.assertEqual(main.check_value("10000"), (10000, None))

    def test_empty(self):
        self.assertEqual(main.check_value("   "), (None, "пустая строка"))

    def test_text(self):
        self.assertEqual(main.check_value("н/д"), (None, "не число"))
        self.assertEqual(main.check_value("NaN"), (None, "не число"))

    def test_fraction(self):
        self.assertEqual(main.check_value("15,5"), (None, "дробное число"))

    def test_out_of_range(self):
        self.assertEqual(main.check_value("10001"), (None, "вне диапазона"))
        self.assertEqual(main.check_value("-25000"), (None, "вне диапазона"))


class TestCleanSeries(unittest.TestCase):
    """Модуль очистки набора данных."""

    def test_clean(self):
        raw = pd.Series(["10", "", "abc", "2,5", "99999", "-7"])
        clean, removed = main.clean_series(raw)
        self.assertEqual(list(clean), [10, -7])
        self.assertEqual(sum(removed.values()), 4)


class TestStatistics(unittest.TestCase):
    """Модули расчёта характеристик."""

    def setUp(self):
        self.s = pd.Series([5, -3, 5, 10, -3, 5, 0])

    def test_describe(self):
        stats, repeated = main.describe(self.s)
        self.assertEqual(stats["Минимальное значение"], -3)
        self.assertEqual(stats["Максимальное значение"], 10)
        self.assertEqual(stats["Сумма чисел"], 19)
        self.assertEqual(
            stats["Число значений, встречающихся более одного раза"], 2
        )

    def test_std_manual(self):
        self.assertAlmostEqual(
            main.std_manual(list(self.s)), self.s.std(), places=6
        )

    def test_split_by_sign(self):
        parts = main.split_by_sign(self.s)
        self.assertEqual(len(parts["Отрицательные"]), 2)
        self.assertEqual(len(parts["Нулевые"]), 1)
        self.assertEqual(len(parts["Положительные"]), 4)

    def test_sums_by_ranges(self):
        s = pd.Series([-10000, -9000, 0, 1500, 10000])
        table = main.sums_by_ranges(s)
        self.assertEqual(table["Количество"].sum(), 5)
        self.assertEqual(table["Сумма"].sum(), s.sum())


class TestRounding(unittest.TestCase):
    """Модуль округления до сотен."""

    def test_rounding(self):
        cases = {
            149: 100,
            150: 200,
            250: 300,
            -150: -200,
            1249: 1200,
            0: 0,
            -49: 0,
        }
        for x, expected in cases.items():
            with self.subTest(x=x):
                self.assertEqual(main.round_to_hundreds(x), expected)


class TestProject(unittest.TestCase):
    """Тестирование проекта целиком: запуск основной программы."""

    def test_main_run(self):
        folder = tempfile.mkdtemp()
        old = os.getcwd()
        try:
            os.chdir(folder)
            main.plt.show = lambda: None
            with contextlib.redirect_stdout(io.StringIO()):
                main.main()
            for name in [
                "dataset.csv",
                "stats.txt",
                "dataframe.csv",
                "raw_data.txt",
                "merged.csv",
                "1_line.png",
                "2_hist.png",
                "3_sorted.png",
                "4_ranges.png",
                "5_merged_lines.png",
                "6_scatter.png",
            ]:
                self.assertTrue(
                    os.path.exists(os.path.join("data", name)), name
                )
            data = pd.read_csv("data/dataset.csv")["value"]
            self.assertEqual(len(data), 1000)
            self.assertTrue(data.between(-10000, 10000).all())
        finally:
            os.chdir(old)
            shutil.rmtree(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
