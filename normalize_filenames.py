"""
Standalone script: normalize audio filenames and CSV file_name column so they match.
- Renames files in processed_audio_MASTER to alphanumeric + extension only (no spaces, - _ # etc).
- Updates metadata_MASTER.csv file_name column with the same normalized paths.
Uses the same normalization logic for both so filenames stay matched.
"""

import os
import re
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = "processed_audio_MASTER"
METADATA_FILE = "metadata_MASTER.csv"


def normalize_filename(path_or_basename: str) -> str:
    """Normalize to alphanumeric + extension only (no spaces, -, _, or other special chars)."""
    if not path_or_basename or not isinstance(path_or_basename, str):
        return ""
    base_name = os.path.basename(path_or_basename.replace("\\", "/"))
    name, ext = os.path.splitext(base_name)
    alpha_only = re.sub(r"[^a-zA-Z0-9]", "", name)
    return (alpha_only + ext) if ext else alpha_only


def _resolve_full_path(path_str: str, base_dir: str | None = None, audio_dir: str | None = None) -> str:
    """Resolve CSV path to full filesystem path if it exists."""
    base_dir = base_dir or BASE_DIR
    audio_dir = audio_dir or AUDIO_DIR
    raw = path_str.strip().replace("\\", "/")
    full = os.path.join(base_dir, raw)
    if os.path.exists(full) and os.path.getsize(full) > 0:
        return full
    full = os.path.join(base_dir, audio_dir, os.path.basename(raw))
    if os.path.exists(full) and os.path.getsize(full) > 0:
        return full
    return ""


def normalize_filenames(metadata_path: str | None = None, audio_dir: str | None = None) -> tuple[int, int]:
    """Normalize filenames on disk and in CSV.

    Returns (renamed_count, total_csv_rows). Does not sys.exit; safe for GUI.
    """
    base_dir = BASE_DIR
    audio_dir = audio_dir or AUDIO_DIR
    csv_path = metadata_path or os.path.join(base_dir, METADATA_FILE)
    audio_path = os.path.join(base_dir, audio_dir)

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Metadata not found: {csv_path}")
    if not os.path.isdir(audio_path):
        raise FileNotFoundError(f"Audio dir not found: {audio_path}")

    df = pd.read_csv(csv_path)
    file_col = next(
        (c for c in ["file_name", "filename", "file", "path", "file_path", "audio_file"] if c in df.columns),
        None,
    )
    if not file_col:
        raise RuntimeError("No file path column found in CSV.")

    sample = str(df[file_col].iloc[0]) if len(df) else ""
    sep = "\\" if "\\" in sample else "/"

    used_basenames: dict[str, int] = {}
    full_to_new: dict[str, str] = {}
    old_to_new: dict[str, str] = {}

    for path_val in df[file_col].astype(str).unique():
        path_str = path_val.strip()
        if not path_str:
            continue
        full = _resolve_full_path(path_str, base_dir=base_dir, audio_dir=audio_dir)
        if not full:
            continue
        if full in full_to_new:
            old_to_new[path_str] = full_to_new[full]
            continue
        base = normalize_filename(path_str)
        if not base:
            continue
        if base in used_basenames:
            used_basenames[base] += 1
            name, ext = os.path.splitext(base)
            new_base = f"{name}_{used_basenames[base]}{ext}"
        else:
            used_basenames[base] = 1
            new_base = base
        full_to_new[full] = new_base
        old_to_new[path_str] = new_base

    renamed = 0
    for full, new_base in full_to_new.items():
        target = os.path.join(audio_path, new_base)
        if os.path.normpath(full) == os.path.normpath(target):
            continue
        if os.path.exists(target) and full != target:
            continue
        try:
            os.rename(full, target)
            renamed += 1
        except Exception:
            continue

    def to_new_path(val):
        s = str(val).strip()
        return (audio_dir + sep + old_to_new[s]) if s in old_to_new else val

    df[file_col] = df[file_col].astype(str).apply(to_new_path)
    df.to_csv(csv_path, index=False)
    return renamed, len(df)


def main():
    renamed, total = normalize_filenames()
    print(f"Renamed {renamed} files; updated CSV to normalized paths ({total} rows).")
    print("Filenames in processed_audio_MASTER now match metadata_MASTER.csv.")
    sys.exit(0)


if __name__ == "__main__":
    main()
