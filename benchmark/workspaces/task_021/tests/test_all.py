"""全部模块的单元测试。

源码位于 src/，测试位于 tests/，因此先把 src/ 加入模块搜索路径。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calculator import add, divide  # noqa: E402
from text_utils import normalize  # noqa: E402


class TestAll(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(add(2, 3), 5)

    def test_divide(self) -> None:
        self.assertEqual(divide(10, 4), 2.5)

    def test_divide_by_zero(self) -> None:
        with self.assertRaises(ValueError):
            divide(1, 0)

    def test_normalize(self) -> None:
        self.assertEqual(normalize("  a   b  "), "a b")


if __name__ == "__main__":
    unittest.main()
