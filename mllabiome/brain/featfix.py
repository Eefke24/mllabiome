from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class FeatFixRun:
    """One participant's FIX-cleaned FEAT BOLD run, described by a manifest."""

    subject_id: str
    bold: Path
    repetition_time: float
    design_fsf: Path
    prefix: str
    confounds: None = None
    bold_json: None = None
    input_type: str = "feat_fix"


def _resolve_path(value: str, manifest: Path, column: str) -> Path:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"FEAT+FIX manifest has an empty {column!r} path.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = manifest.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"FEAT+FIX {column} file does not exist: {path}")
    return path


def _read_tr(design_fsf: Path) -> float:
    text = design_fsf.read_text(encoding="utf-8", errors="replace")
    values = re.findall(
        r"(?m)^\s*set\s+fmri\(tr\)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:#.*)?$",
        text,
    )
    if len(values) != 1:
        raise ValueError(
            f"Expected exactly one 'set fmri(tr) ...' value in {design_fsf}; found {len(values)}."
        )
    tr = float(values[0])
    if not math.isfinite(tr) or tr <= 0:
        raise ValueError(f"FEAT TR must be positive in {design_fsf}.")
    return tr


def discover_featfix_runs(manifest_path: str | Path) -> list[FeatFixRun]:
    """Read sample IDs, cleaned NIfTIs and FEAT design files from a TSV/CSV."""

    manifest = Path(manifest_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"FEAT+FIX manifest does not exist: {manifest}")
    frame = pd.read_csv(manifest, sep=None, engine="python", dtype=str)
    required = {"sample_id", "clean_bold_path", "design_fsf_path"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"FEAT+FIX manifest is missing required columns: {missing!r}."
        )
    if frame.empty:
        raise ValueError("FEAT+FIX manifest contains no rows.")
    ids = frame["sample_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("FEAT+FIX sample_id values must be nonempty and unique.")

    runs = []
    for _, row in frame.iterrows():
        sid = str(row["sample_id"]).strip()
        bold = _resolve_path(row["clean_bold_path"], manifest, "clean_bold_path")
        design = _resolve_path(row["design_fsf_path"], manifest, "design_fsf_path")
        if not (bold.name.endswith(".nii.gz") or bold.suffix.lower() == ".nii"):
            raise ValueError(f"Clean FEAT+FIX BOLD must be a NIfTI file: {bold}")
        if "filtered_func_data_clean" not in bold.name:
            raise ValueError(
                "FEAT+FIX input must point to a FIX-cleaned filtered_func_data_clean NIfTI, "
                f"got {bold.name!r}."
            )
        runs.append(
            FeatFixRun(
                subject_id=sid,
                bold=bold,
                repetition_time=_read_tr(design),
                design_fsf=design,
                prefix=bold.name.removesuffix(".nii.gz").removesuffix(".nii"),
            )
        )
    return runs
