"""
PHASE 5: Prediction history (save, search, filter, delete, export, statistics).

Every dashboard number in the app comes from `get_statistics()`, which reads
the real saved predictions. Nothing is hard-coded, so a new installation
correctly shows zero.

What is saved
-------------
* ok / low_confidence / rejected predictions are saved.
* invalid uploads (not an image, too small, ...) are NOT saved: there is
  no prediction to record.

Filters (all optional, combined with AND):
    search      text found in the disease, crop or image name
    crop        exact crop, e.g. "Tomato"
    status      "ok" | "low_confidence" | "rejected"
    health      "healthy" | "diseased"
    date_from   first day included (date or 'YYYY-MM-DD')
    date_to     last day included
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from database.db_connection import get_connection
from utils.image_utils import load_rgb_image

SAVED_STATUSES = ("ok", "low_confidence", "rejected")
CLEAR_CONFIRMATION = "DELETE"
THUMBNAIL_SIZE = 256
MAX_NAME_LENGTH = 200
MAX_PLANT_NAME_LENGTH = 40
UNSUPPORTED_REASON = "unsupported_crop"
# Letters (any language), spaces and a few separators, e.g. "Onion", "Lady's finger (okra)".
_PLANT_NAME_RE = re.compile(r"^[^\W\d_][\w\s'().,-]*$", re.UNICODE)
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# Column order for the CSV export (thumbnails are not exported).
EXPORT_COLUMNS = ("id", "created_at", "image_name", "status", "crop", "disease", "is_healthy",
                  "confidence", "top_k", "user_crop", "model_name", "inference_ms",
                  "image_width", "image_height", "image_sha256")


@dataclass
class HistoryFilter:
    search: str | None = None
    crop: str | None = None
    status: str | None = None
    health: str | None = None
    date_from: date | str | None = None
    date_to: date | str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(value, "%Y-%m-%d").date()


def _escape_like(text: str) -> str:
    """Make % and _ typed by the user match literally inside LIKE."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_where(f: HistoryFilter | None) -> tuple[str, list[Any]]:
    """
    Build the WHERE clause. Column names are fixed strings written here;
    only the VALUES come from the user, and they always go into `params`.
    """
    if f is None:
        return "", []
    clauses: list[str] = []
    params: list[Any] = []
    if f.search and f.search.strip():
        pattern = f"%{_escape_like(f.search.strip())}%"
        clauses.append("(disease LIKE ? ESCAPE '\\' OR crop LIKE ? ESCAPE '\\' "
                       "OR image_name LIKE ? ESCAPE '\\' OR user_crop LIKE ? ESCAPE '\\')")
        params += [pattern, pattern, pattern, pattern]
    if f.crop:
        clauses.append("crop = ?")
        params.append(f.crop)
    if f.status:
        if f.status not in SAVED_STATUSES:
            raise ValueError(f"Unknown status '{f.status}'")
        clauses.append("status = ?")
        params.append(f.status)
    if f.health:
        if f.health not in ("healthy", "diseased"):
            raise ValueError("health must be 'healthy' or 'diseased'")
        clauses.append("is_healthy = ?")
        params.append(1 if f.health == "healthy" else 0)
    if f.date_from:
        clauses.append("created_at >= ?")
        params.append(_to_date(f.date_from).strftime("%Y-%m-%d 00:00:00"))
    if f.date_to:
        # inclusive end date: everything before the start of the next day
        clauses.append("created_at < ?")
        params.append((_to_date(f.date_to) + timedelta(days=1)).strftime("%Y-%m-%d 00:00:00"))
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _row_to_dict(row, include_thumbnail: bool) -> dict[str, Any]:
    record = dict(row)
    record["top_k"] = json.loads(record.get("top_k") or "[]")
    if record.get("is_healthy") is not None:
        record["is_healthy"] = bool(record["is_healthy"])
    if not include_thumbnail:
        record.pop("thumbnail", None)
    return record


def clean_image_name(name: str | None) -> str:
    """Keep only the file name (no folders) and limit its length."""
    name = Path(str(name or "")).name.strip() or "uploaded_image"
    return name[:MAX_NAME_LENGTH]


def clean_plant_name(name: str | None) -> str:
    """
    Validate the plant name a user types for an unsupported crop.
    Raises ValueError with a message the app can show.
    """
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    if not name:
        raise ValueError("Please type the name of the plant.")
    if len(name) > MAX_PLANT_NAME_LENGTH:
        raise ValueError(f"Please keep the plant name under {MAX_PLANT_NAME_LENGTH} characters.")
    if not _PLANT_NAME_RE.match(name):
        raise ValueError("Use letters only (for example: Onion, Mango, Lady's finger).")
    return name[:1].upper() + name[1:]


def make_thumbnail(image_bytes: bytes, size: int = THUMBNAIL_SIZE) -> bytes | None:
    """Small JPEG preview for the history page (about 10 KB instead of MBs)."""
    try:
        img = load_rgb_image(image_bytes)
    except Exception:   # never fail a save just because a preview could not be made
        return None
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------
def save_prediction(result, image_name: str, image_bytes: bytes | None = None,
                    user_crop: str | None = None, created_at: datetime | None = None,
                    db_path=None) -> int:
    """
    Save one prediction and return its new id.

    `result` is a model.predict.PredictionResult (or a dict with the same keys).
    """
    data = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    status = data.get("status")
    if status not in SAVED_STATUSES:
        raise ValueError(f"Only {SAVED_STATUSES} predictions are saved, got '{status}'")

    is_healthy = data.get("is_healthy")
    values = (
        (created_at or datetime.now()).strftime(TIMESTAMP_FORMAT),
        clean_image_name(image_name),
        hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
        data.get("image_width") or None,
        data.get("image_height") or None,
        make_thumbnail(image_bytes) if image_bytes else None,
        status,
        data.get("reason"),
        data.get("class_name"),
        data.get("crop"),
        data.get("disease"),
        None if is_healthy is None else int(bool(is_healthy)),
        data.get("confidence"),
        json.dumps(data.get("top_k") or [], ensure_ascii=False),
        user_crop or None,
        data.get("model_name"),
        data.get("inference_ms"),
    )
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (created_at, image_name, image_sha256, image_width, image_height, thumbnail,
                status, reason, class_name, crop, disease, is_healthy, confidence, top_k,
                user_crop, model_name, inference_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            values)
        return int(cur.lastrowid)


def save_unsupported_plant(plant_name: str, image_name: str, image_bytes: bytes | None = None,
                           image_size: tuple[int, int] | None = None,
                           created_at: datetime | None = None, db_path=None) -> int:
    """
    Record a photo of a plant the model does not support (the user typed its name).
    No diagnosis is stored, because the model was never run on it.
    """
    plant = clean_plant_name(plant_name)
    width, height = image_size or (0, 0)
    record = {"status": "rejected", "reason": UNSUPPORTED_REASON, "image_width": width,
              "image_height": height, "top_k": []}
    return save_prediction(record, image_name, image_bytes, user_crop=plant,
                           created_at=created_at, db_path=db_path)


def record_title(record: dict) -> str:
    """Short human label for a history record (used by several pages)."""
    if record.get("reason") == UNSUPPORTED_REASON:
        return f'Unsupported plant: {record.get("user_crop") or "unknown"}'
    if record.get("crop"):
        return f'{record["crop"]} — {record["disease"]}'
    return "Not identified"


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------
def get_prediction(record_id: int, db_path=None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (int(record_id),)).fetchone()
    return _row_to_dict(row, include_thumbnail=True) if row else None


def get_predictions(filters: HistoryFilter | None = None, limit: int | None = None,
                    offset: int = 0, newest_first: bool = True,
                    include_thumbnail: bool = False, db_path=None) -> list[dict[str, Any]]:
    where, params = _build_where(filters)
    order = "DESC" if newest_first else "ASC"      # chosen from two fixed strings
    sql = f"SELECT * FROM predictions{where} ORDER BY created_at {order}, id {order}"
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params += [int(limit), int(offset)]
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r, include_thumbnail) for r in rows]


def count_predictions(filters: HistoryFilter | None = None, db_path=None) -> int:
    where, params = _build_where(filters)
    with get_connection(db_path) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM predictions{where}", params).fetchone()[0])


def distinct_crops(db_path=None) -> list[str]:
    """Crops that actually appear in the history (for the filter dropdown)."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT crop FROM predictions "
                            "WHERE crop IS NOT NULL ORDER BY crop").fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------
def delete_prediction(record_id: int, db_path=None) -> bool:
    """Delete one record. Returns False if it did not exist."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
        return cur.rowcount > 0


def clear_history(confirmation: str, db_path=None) -> int:
    """
    Delete ALL records. The caller must pass the word "DELETE", so the history
    cannot be wiped by an accidental call or click. Returns the number deleted.
    """
    if confirmation != CLEAR_CONFIRMATION:
        raise PermissionError(f'Type "{CLEAR_CONFIRMATION}" to confirm clearing the history')
    with get_connection(db_path) as conn:
        return conn.execute("DELETE FROM predictions").rowcount


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _csv_safe(value: Any) -> Any:
    """
    Stop "CSV injection": a cell starting with = + - @ can run as a formula
    when the file is opened in Excel. Image names come from users, so such
    cells get a leading apostrophe.
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_csv(filters: HistoryFilter | None = None, db_path=None) -> str:
    """History as CSV text (newest first). Encode with 'utf-8-sig' for Excel."""
    records = get_predictions(filters, db_path=db_path)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPORT_COLUMNS)
    for rec in records:
        rec = dict(rec)
        rec["top_k"] = "; ".join(f"{t['display_name']} ({t['confidence']:.1%})"
                                 for t in rec["top_k"])
        if rec["confidence"] is not None:
            rec["confidence"] = round(rec["confidence"], 4)
        writer.writerow([_csv_safe(rec.get(col)) for col in EXPORT_COLUMNS])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Statistics (dashboard)
# ---------------------------------------------------------------------------
def get_statistics(db_path=None, recent_days: int = 30) -> dict[str, Any]:
    """
    Summary of the saved history. With an empty database every count is 0
    and every "most common" value is None; the app shows an empty state.
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT created_at, status, reason, user_crop, crop, disease, is_healthy, "
            "confidence, class_name FROM predictions").fetchall()

    diagnosed = [r for r in rows if r["status"] in ("ok", "low_confidence")]
    diseased = [r for r in diagnosed if r["is_healthy"] == 0]
    disease_counts = Counter(f"{r['crop']} — {r['disease']}" for r in diseased)
    crop_counts = Counter(r["crop"] for r in diagnosed)
    status_counts = Counter(r["status"] for r in rows)
    unsupported = Counter(r["user_crop"] for r in rows if r["reason"] == UNSUPPORTED_REASON)

    today = datetime.now().date()
    start = today - timedelta(days=recent_days - 1)
    per_day = Counter(r["created_at"][:10] for r in rows)
    daily = [{"date": (start + timedelta(days=i)).isoformat(),
              "count": per_day.get((start + timedelta(days=i)).isoformat(), 0)}
             for i in range(recent_days)]

    confidences = [r["confidence"] for r in diagnosed if r["confidence"] is not None]
    most_common = disease_counts.most_common(1)
    return {
        "total": len(rows),
        "diagnosed": len(diagnosed),
        "healthy": sum(1 for r in diagnosed if r["is_healthy"] == 1),
        "diseased": len(diseased),
        "low_confidence": status_counts.get("low_confidence", 0),
        "rejected": status_counts.get("rejected", 0),
        "unsupported": sum(unsupported.values()),
        "unsupported_plants": dict(unsupported.most_common()),
        "average_confidence": (sum(confidences) / len(confidences)) if confidences else None,
        "most_common_disease": most_common[0][0] if most_common else None,
        "most_common_disease_count": most_common[0][1] if most_common else 0,
        "by_disease": dict(disease_counts.most_common()),
        "by_crop": dict(crop_counts.most_common()),
        "by_status": {s: status_counts.get(s, 0) for s in SAVED_STATUSES},
        "daily": daily,
        "first_prediction": min((r["created_at"] for r in rows), default=None),
        "last_prediction": max((r["created_at"] for r in rows), default=None),
    }
