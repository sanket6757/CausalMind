"""Dataset storage and parsing. Files are validated, size-capped, parsed once, and stored as Parquet."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.config import get_settings
from ..core.errors import AppError, NotFound

XLSX_MAGIC = b"PK\x03\x04"
MAX_COLUMNS = 500


def safe_filename(name: str) -> str:
    base = Path(name or "upload").name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120]
    return base or "upload"


def validate_upload(filename: str, raw: bytes) -> str:
    s = get_settings()
    ext = Path(filename).suffix.lower()
    if ext not in (".csv", ".xlsx"):
        raise AppError("Only .csv and .xlsx files are supported", status=415, code="unsupported_type")
    if len(raw) == 0:
        raise AppError("The file is empty", code="empty_file")
    if len(raw) > s.max_upload_mb * 1024 * 1024:
        raise AppError(f"File exceeds the {s.max_upload_mb} MB limit", status=413, code="file_too_large")
    if ext == ".xlsx" and not raw.startswith(XLSX_MAGIC):
        raise AppError("File content does not match the .xlsx format", status=415, code="bad_content")
    if ext == ".csv" and (b"\x00" in raw[:4096] or raw.startswith(XLSX_MAGIC)):
        raise AppError("File content does not look like CSV text", status=415, code="bad_content")
    return ext


def parse_upload(filename: str, raw: bytes, max_rows: int) -> pd.DataFrame:
    ext = validate_upload(filename, raw)
    try:
        if ext == ".csv":
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python", nrows=max_rows + 1)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise AppError("Could not decode CSV (try UTF-8)", code="bad_encoding")
        else:
            df = pd.read_excel(io.BytesIO(raw), engine="openpyxl", nrows=max_rows + 1)
    except AppError:
        raise
    except Exception as e:
        raise AppError(f"Could not parse file: {str(e)[:200]}", code="parse_error")
    if df.shape[1] == 0 or len(df) == 0:
        raise AppError("The file has no rows or no columns", code="empty_file")
    if df.shape[1] > MAX_COLUMNS:
        raise AppError(f"Too many columns (max {MAX_COLUMNS})", code="too_many_columns")
    if len(df) > max_rows:
        raise AppError(f"Dataset exceeds your plan's {max_rows:,}-row limit", status=413, code="too_many_rows")
    df.columns = [re.sub(r"\s+", "_", str(c).strip()) or f"col_{i}" for i, c in enumerate(df.columns)]
    if df.columns.duplicated().any():
        seen, cols = {}, []
        for c in df.columns:
            seen[c] = seen.get(c, 0) + 1
            cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
        df.columns = cols
    return coerce_types(df)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Turn object columns that are really numbers / dates / booleans into proper dtypes."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):     # pandas 3 uses a dedicated 'str' dtype
            continue
        nn = s.dropna().astype(str).str.strip()
        nn = nn[nn != ""]
        if len(nn) == 0:
            continue
        low = nn.str.lower()
        if set(low.unique()) <= {"true", "false", "yes", "no", "y", "n", "0", "1", "t", "f"} and low.nunique() <= 2:
            m = {"true": 1, "yes": 1, "y": 1, "1": 1, "t": 1, "false": 0, "no": 0, "n": 0, "0": 0, "f": 0}
            out[c] = s.astype(str).str.strip().str.lower().map(m).astype("Int64")
            continue
        num = pd.to_numeric(nn.str.replace(",", "", regex=False), errors="coerce")
        if num.notna().mean() >= 0.95:
            out[c] = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
            continue
        if nn.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() >= 0.9:
            dt = pd.to_datetime(nn, errors="coerce", format="mixed")
            if dt.notna().mean() >= 0.95:
                out[c] = pd.to_datetime(s, errors="coerce", format="mixed")
    return out


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def storage_path(org_id: int, name: str) -> Path:
    p = Path(get_settings().storage_dir) / f"org_{org_id}"
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def save_df(df: pd.DataFrame, org_id: int, dataset_id: int) -> str:
    path = storage_path(org_id, f"dataset_{dataset_id}.parquet")
    df.to_parquet(path, index=False)
    return str(path)


def load_df(ds) -> pd.DataFrame:
    p = Path(ds.storage_path)
    # defence in depth: the path must be inside the org's storage folder
    root = (Path(get_settings().storage_dir) / f"org_{ds.org_id}").resolve()
    if root not in p.resolve().parents or not p.exists():
        raise NotFound("Dataset file not found")
    return pd.read_parquet(p)


def sample_for_plot(df: pd.DataFrame, n: int = 20000) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=0)
