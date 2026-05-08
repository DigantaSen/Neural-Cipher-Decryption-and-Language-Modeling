from __future__ import annotations

from .pipeline import run_task2


def main(config_path: str, mode: str = "evaluate") -> None:
    run_task2("bilstm", config_path, mode)
