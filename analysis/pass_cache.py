"""Record-level simulation passes on disk, stamped with the build they came from.

A pass read back for a different model or data build would give a results file
new provenance and old numbers, so ``load`` refuses a pass whose stamp is
missing or differs from the installed build.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from uk_trade_shock_study import microcosm


def save(passes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"pins": microcosm.release_pins(), "passes": passes}, f)


def load(path: Path):
    with open(path, "rb") as f:
        stored = pickle.load(f)
    pins = stored.get("pins") if isinstance(stored, dict) else None
    if pins != microcosm.release_pins():
        raise RuntimeError(
            f"{path} was not written by the installed model and data build "
            f"({pins}); delete it and rerun"
        )
    return stored["passes"]


def load_or_build(path: Path | None, build):
    if path is not None and path.exists():
        print(f"[passes] read from {path}")
        return load(path)
    passes = build()
    if path is not None:
        save(passes, path)
    return passes
