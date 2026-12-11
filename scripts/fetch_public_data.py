#!/usr/bin/env python3
"""Fetch verified public Zenodo datasets, validate signatures, and probe local datasets."""

import csv
import hashlib
import json
import os
import struct
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import openpyxl
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
DERIVED_DIR = BASE_DIR / "data" / "derived"

TARGETS = [
    {
        "record_id": "10389172",
        "folder": "zenodo_10389172_paleodictyon",
        "include_files": None,  # download all 6 files (.glb + 5 thumbnails)
        "skip_files": set(),
    },
    {
        "record_id": "20311830",
        "folder": "zenodo_20311830_burrow_mhw_hypoxia",
        "include_files": None,
        "skip_files": set(),
    },
    {
        "record_id": "20311790",
        "folder": "zenodo_20311790_burrow_hypoxia",
        "include_files": None,
        "skip_files": set(),
    },
    {
        "record_id": "15625599",
        "folder": "zenodo_15625599_burrow_mhw",
        "include_files": None,
        "skip_files": set(),
    },
    {
        "record_id": "5533425",
        "folder": "zenodo_5533425_crayfish",
        "include_files": None,
        "skip_files": set(),
    },
    {
        "record_id": "11081881",
        "folder": "zenodo_11081881_crab_sediment",
        "include_files": None,
        "skip_files": set(),
    },
    {
        "record_id": "1226712",
        "folder": "zenodo_1226712_marsh_crab_meta",
        "include_files": {
            "readme.txt",
            "sediment properties.xlsx",
            "field flow velocities.xlsx",
            "initiation of motion.xlsx",
            "OBS.zip",
        },
        "skip_files": {"lidar.zip", "ADV.zip"},
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file_signature(path: Path) -> Dict[str, Any]:
    """Check magic bytes to reject HTML error pages and verify known container formats."""
    with path.open("rb") as f:
        head = f.read(512)
    if len(head) == 0:
        return {"valid": False, "kind": "empty", "reason": "0 bytes"}

    stripped = head.lstrip().lower()
    if stripped.startswith(b"<!doctype html") or stripped.startswith(b"<html"):
        return {"valid": False, "kind": "html_error", "reason": "HTML response instead of data"}

    ext = path.suffix.lower()
    if ext in {".xlsx", ".zip"}:
        if not head.startswith(b"PK\x03\x04"):
            return {"valid": False, "kind": ext, "reason": "Missing PK zip header"}
        if ext == ".zip":
            try:
                with zipfile.ZipFile(path) as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        return {"valid": False, "kind": "zip", "reason": f"Corrupt zip entry: {bad}"}
            except Exception as exc:
                return {"valid": False, "kind": "zip", "reason": str(exc)}
        return {"valid": True, "kind": ext}

    if ext in {".jpg", ".jpeg"}:
        if not head.startswith(b"\xff\xd8\xff"):
            return {"valid": False, "kind": "jpeg", "reason": "Missing JPEG SOI header"}
        return {"valid": True, "kind": "jpeg"}

    if ext == ".glb":
        if not head.startswith(b"glTF"):
            return {"valid": False, "kind": "glb", "reason": "Missing glTF magic header"}
        version, length = struct.unpack("<II", head[4:12])
        if length != path.stat().st_size:
            return {
                "valid": False,
                "kind": "glb",
                "reason": f"GLB header length {length} != file size {path.stat().st_size}",
            }
        return {"valid": True, "kind": f"glb_v{version}"}

    if ext in {".csv", ".txt", ".md"}:
        return {"valid": True, "kind": "text"}

    return {"valid": True, "kind": ext or "unknown"}


def download_file(url: str, dest: Path, expected_size: int) -> int:
    """Download file via streaming GET if not already valid on disk."""
    if dest.exists() and dest.stat().st_size == expected_size:
        sig = check_file_signature(dest)
        if sig["valid"]:
            return 200

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        status = resp.status_code
        if status != 200:
            return status
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return 200


def fetch_all_zenodo() -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "records": [],
    }
    for tgt in TARGETS:
        rid = tgt["record_id"]
        api_url = f"https://zenodo.org/api/records/{rid}"
        print(f"[Zenodo {rid}] Querying metadata...")
        resp = requests.get(api_url, timeout=30)
        rec_entry: Dict[str, Any] = {
            "record_id": rid,
            "api_url": api_url,
            "api_status": resp.status_code,
            "folder": str(RAW_DIR / tgt["folder"]),
            "files": [],
            "skipped": [],
        }
        if resp.status_code != 200:
            manifest["records"].append(rec_entry)
            print(f"  ERROR: API returned HTTP {resp.status_code}")
            continue

        meta = resp.json()
        m = meta.get("metadata", {})
        rec_entry["title"] = m.get("title")
        rec_entry["doi"] = meta.get("doi") or m.get("doi")
        rec_entry["license"] = (m.get("license") or {}).get("id")
        rec_entry["publication_date"] = m.get("publication_date")

        target_dir = RAW_DIR / tgt["folder"]
        target_dir.mkdir(parents=True, exist_ok=True)

        for fmeta in meta.get("files", []):
            key = fmeta["key"]
            if key in tgt["skip_files"] or (
                tgt["include_files"] is not None and key not in tgt["include_files"]
            ):
                rec_entry["skipped"].append({"filename": key, "size": fmeta.get("size", 0)})
                continue

            furl = fmeta["links"]["self"]
            expected_size = int(fmeta.get("size", 0))
            dest = target_dir / key
            print(f"  Downloading {key} ({expected_size / 1e6:.2f} MB)...")
            status = download_file(furl, dest, expected_size)
            sig = check_file_signature(dest) if dest.exists() else {"valid": False, "reason": "missing"}
            actual_size = dest.stat().st_size if dest.exists() else 0
            fhash = sha256_file(dest) if dest.exists() and sig["valid"] else None

            if status != 200 or not sig["valid"]:
                raise RuntimeError(
                    f"Download/validation failed for {rid}/{key}: status={status}, sig={sig}"
                )

            rec_entry["files"].append(
                {
                    "filename": key,
                    "url": furl,
                    "status": status,
                    "expected_size": expected_size,
                    "actual_size": actual_size,
                    "checksum_api": fmeta.get("checksum"),
                    "sha256": fhash,
                    "signature": sig,
                    "local_path": str(dest),
                }
            )
        manifest["records"].append(rec_entry)

    manifest_path = RAW_DIR / "download_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest -> {manifest_path}")
    return manifest


def probe_xlsx(path: Path) -> Dict[str, Any]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = []
    for name in wb.sheetnames:
        ws = wb[name]
        rows = []
        row_count = 0
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            row_count += 1
            if i < 3:
                rows.append([str(c)[:60] if c is not None else "" for c in row[:15]])
        sheets.append({"sheet": name, "rows": row_count, "preview": rows})
    wb.close()
    return {"file": str(path), "sheets": sheets}


def probe_csv(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
        delim = ";" if first_line.count(";") > first_line.count(",") else ","
        f.seek(0)
        reader = csv.reader(f, delimiter=delim)
        header = next(reader, [])
        n_rows = sum(1 for _ in reader)
    return {"file": str(path), "delimiter": delim, "n_rows": n_rows, "columns": header[:25]}


def probe_zspace() -> Dict[str, Any]:
    res: Dict[str, Any] = {"mounted": False, "datasets": {}}
    candidates = {
        "nanquan_20260522": Path(os.environ.get("AQUAGEOM_NANQUAN_DIR", BASE_DIR / "data/raw/nanquan")),
        "calib_260610": Path(os.environ.get("AQUAGEOM_CALIB_DIR", BASE_DIR / "data/raw/calibration")),
    }
    for name, root in candidates.items():
        if not root.exists():
            res["datasets"][name] = {"accessible": False}
            continue
        mp4s: List[Path] = []
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(".mp4"):
                    p = Path(dirpath) / fn
                    try:
                        if p.stat().st_size > 0:
                            mp4s.append(p)
                    except OSError:
                        pass
        mp4s.sort()
        sample_info = None
        if mp4s:
            cap = cv2.VideoCapture(str(mp4s[0]))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                sample_info = {
                    "sample_file": str(mp4s[0]),
                    "width": w,
                    "height": h,
                    "fps": fps,
                    "frame_count": n_frames,
                    "duration_s": round(n_frames / fps, 2) if fps > 0 else None,
                }
            cap.release()
        res["datasets"][name] = {
            "accessible": True,
            "mp4_count": len(mp4s),
            "sample_probe": sample_info,
        }
    return res


def probe_all(manifest: Dict[str, Any]) -> None:
    probe: Dict[str, Any] = {"zenodo_tables": [], "brackish": {}, "zspace": probe_zspace()}

    for rec in manifest["records"]:
        for fentry in rec["files"]:
            p = Path(fentry["local_path"])
            ext = p.suffix.lower()
            try:
                if ext == ".xlsx":
                    probe["zenodo_tables"].append(probe_xlsx(p))
                elif ext == ".csv":
                    probe["zenodo_tables"].append(probe_csv(p))
            except Exception as exc:
                probe["zenodo_tables"].append({"file": str(p), "error": str(exc)})

    for split in ["train", "valid", "test"]:
        brackish_aaU = Path(os.environ.get("AQUAGEOM_BRACKISH_AAU",
                                         str(BASE_DIR / "data/raw/brackish/annotations/annotations_AAU")))
        csv_path = brackish_aaU / f"{split}.csv"
        if csv_path.exists():
            probe["brackish"][split] = probe_csv(csv_path)

    probe_path = DERIVED_DIR / "public_data_probe.json"
    with probe_path.open("w", encoding="utf-8") as f:
        json.dump(probe, f, indent=2, ensure_ascii=False)
    print(f"Saved data probe -> {probe_path}")


if __name__ == "__main__":
    manifest = fetch_all_zenodo()
    probe_all(manifest)
