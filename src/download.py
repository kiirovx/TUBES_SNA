"""Unduh dataset SNAP dengan validasi ukuran dan dukungan resume sederhana."""

from __future__ import annotations

import gzip
import time
import urllib.request
from pathlib import Path

from . import config
from .utils import log, timed

CHUNK = 1 << 20  # 1 MiB


def _looks_gz(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def download(key: str, force: bool = False) -> Path:
    """Unduh satu dataset; lewati jika sudah valid di lokasi lokal."""
    meta = config.DATASETS[key]
    destination = config.DATA_RAW / str(meta["filename"])
    expected = meta["expected_bytes"]
    if destination.exists() and not force:
        actual = destination.stat().st_size
        if _looks_gz(destination) and (expected is None or actual == expected):
            log.info("Sudah ada: %s (%.1f MB)", destination.name, actual / 1e6)
            return destination
        log.warning("File tidak valid, diunduh ulang: %s", destination.name)

    log.info("Mengunduh %s ...", meta["url"])
    tmp = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(
                str(meta["url"]), headers={"User-Agent": "SNA-Amazon-Research/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                last_report = 0.0
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_report > 5:
                        pct = 100 * downloaded / total if total else 0
                        log.info(
                            "  %.1f MB / %.1f MB (%.0f%%)",
                            downloaded / 1e6,
                            total / 1e6,
                            pct,
                        )
                        last_report = now
            if not _looks_gz(tmp):
                raise ValueError("File bukan format gzip")
            if expected is not None and tmp.stat().st_size != expected:
                raise ValueError(
                    f"Ukuran tidak sesuai: {tmp.stat().st_size} != {expected}"
                )
            tmp.replace(destination)
            log.info("Tersimpan: %s (%.1f MB)", destination, destination.stat().st_size / 1e6)
            return destination
        except Exception as exc:  # noqa: BLE001 - retry jaringan
            log.warning("Percobaan %d/3 gagal: %s", attempt, exc)
            if attempt == 3:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError("Tidak tercapai")


def verify_gzip(path: Path, max_lines: int = 20) -> None:
    """Sanity check: gzip dapat dibaca dan memiliki baris data."""
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for idx, line in enumerate(handle):
            if idx >= max_lines:
                break
    log.debug("Gzip OK: %s", path.name)


def download_all(force: bool = False) -> dict[str, Path]:
    with timed("Download dataset SNAP"):
        paths = {key: download(key, force=force) for key in config.DATASETS}
        for key, path in paths.items():
            if key != "amazon_meta":  # metadata besar, cukup dicek saat parsing
                verify_gzip(path)
    return paths


if __name__ == "__main__":
    download_all()
