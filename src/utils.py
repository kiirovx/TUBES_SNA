"""Utilitas bersama: logging, timing, serialisasi, dan format angka."""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import LOGS


def setup_logger(name: str = "sna", level: int = logging.INFO) -> logging.Logger:
    """Logger dengan handler console dan file (UTF-8). Idempoten."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s",
        datefmt="%H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(LOGS / "pipeline.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


log = setup_logger()


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Catat durasi suatu tahap dan simpan ke dictionary temporal."""
    active = logger or log
    start = time.perf_counter()
    active.info("MULAI  %s", label)
    try:
        yield
    finally:
        active.info("SELESAI %s (%.1f detik)", label, time.perf_counter() - start)


def dump_json(path: Path, payload: Any) -> None:
    """Tulis JSON yang human-readable; Path/NumPy dikonversi ke tipe standar."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(obj: Any) -> Any:
        if hasattr(obj, "item"):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)):
            return list(obj)
        raise TypeError(f"Tidak dapat serialisasi {type(obj)!r}")

    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=default),
        encoding="utf-8",
    )
    log.debug("JSON tersimpan: %s (%d byte)", path.name, path.stat().st_size)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def human_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")
