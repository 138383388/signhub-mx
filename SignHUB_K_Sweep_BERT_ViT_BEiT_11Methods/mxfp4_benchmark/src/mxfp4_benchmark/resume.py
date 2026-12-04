"""Write each completed method to a resumable CSV without mixing configurations."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .method_catalog import method_info


def evaluation_signature(**kwargs: Any) -> str:
    """Return a stable signature for the scheme-independent eval settings."""
    payload = json.dumps(kwargs, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def existing_rows(path: Path, *, signature: str, resume: bool) -> list[dict]:
    if not resume or not path.exists():
        return []
    frame = pd.read_csv(path)
    if "eval_signature" not in frame.columns or not frame["eval_signature"].eq(signature).all():
        raise ValueError(
            f"Cannot resume {path}: saved evaluations use different parameters or an older format. "
            "Choose a fresh --output-dir, or remove/rename the previous result file."
        )
    return frame.to_dict("records")


def append_and_save(rows: list[dict], items: list[dict], *,
                    signature: str, target: Path) -> None:
    for item in items:
        item.update(method_info(
            str(item["scheme"]), subgroup_size=int(item.get("subgroup_size", 8))
        ))
        item["eval_signature"] = signature
        rows.append(item)
    frame = pd.DataFrame(rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, target)
