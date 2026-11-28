"""命令行入口：打印一组固定输入的计算结果。"""

from __future__ import annotations

from calculator import add, divide
from text_utils import normalize


def main() -> None:
    """打印演示结果。"""
    print("add:", add(2, 3))
    print("divide:", divide(10, 4))
    print("normalize:", normalize("  a   b  "))


if __name__ == "__main__":
    main()
