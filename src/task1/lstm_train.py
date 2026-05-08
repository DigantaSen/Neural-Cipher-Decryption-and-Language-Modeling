from __future__ import annotations

from .pipeline import run_task1


def main(config_path: str, mode: str = "evaluate") -> None:
    run_task1("lstm", config_path, mode)
