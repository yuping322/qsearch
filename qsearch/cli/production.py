"""qsearch.cli.production — qsearch prod CLI 子命令入口。

注册方式: 在 qsearch.cli.__main__ 的 SUBCOMMANDS 中添加:
    "prod": ("qsearch.cli.production", "main")
"""
import sys
from qsearch.production.cli import main as prod_main


def main():
    sys.argv[0] = f"{sys.argv[0]} prod"
    prod_main()
