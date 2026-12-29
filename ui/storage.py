"""
SQLite Persistence Layer (`ui/storage.py`)
Saves predictions, optional actual-effort feedback, and app preferences cleanly
on disk so data persists across page reloads (no extra pip dependencies).
"""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "agile_effort.db"


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they do not exist yet."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_code TEXT NOT NULL,
                created_at TEXT NOT NULL,
                story_summary TEXT,
                team_experience REAL,
                team_members INTEGER,
                complexity_label TEXT,
                complexity_score INTEGER,
                size_score INTEGER,
                platform TEXT,
                predicted_sp REAL,
                fibonacci_sp INTEGER,
                estimated_hours REAL,
                uncertainty_low REAL,
                uncertainty_high REAL,
                actual_sp REAL,
                model_used TEXT,
                et_pred REAL,
                knn_pred REAL,
                mlp_pred REAL,
                inputs_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(
    story_summary: str,
    input_dict: Dict[str, Any],
    result: Dict[str, Any],
    model_used: str = "Voting Ensemble",
) -> str:
    """Persist a prediction to SQLite and return its human-readable Prediction ID."""
    init_db()
    with _connect() as conn:
        cur = conn.execute("SELECT COUNT(*) FROM predictions")
        next_num = int(cur.fetchone()[0]) + 1
        code = f"AE-{next_num:04d}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_code, created_at, story_summary,
                team_experience, team_members, complexity_label, complexity_score,
                size_score, platform, predicted_sp, fibonacci_sp, estimated_hours,
                uncertainty_low, uncertainty_high, actual_sp, model_used,
                et_pred, knn_pred, mlp_pred, inputs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
            """,
            (
                code,
                created_at,
                story_summary.strip() if story_summary.strip() else "Untitled User Story",
                float(input_dict["Experience"]),
                int(input_dict["Teammembers"]),
                result["category"],
                int(input_dict["Complexity"]),
                int(input_dict["Size"]),
                str(input_dict["platform"]),
                round(float(result["ens_display"]), 2),
                int(result["fibonacci_sp"]),
                round(float(result["estimated_hours"]), 1),
                round(float(result["uncertainty_low"]), 2),
                round(float(result["uncertainty_high"]), 2),
                model_used,
                round(float(result["predictions"]["Extra Trees"]), 2),
                round(float(result["predictions"]["KNN"]), 2),
                round(float(result["predictions"]["MLP"]), 2),
                json.dumps(input_dict),
            ),
        )
        conn.commit()
    return code


def load_predictions_df() -> pd.DataFrame:
    """Load all saved predictions newest-first as a Pandas DataFrame."""
    init_db()
    with _connect() as conn:
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    return df


def update_actual_effort(row_id: int, actual_sp: float) -> None:
    """Record actual completed Story Points (real-life team feedback loop)."""
    init_db()
    with _connect() as conn:
        conn.execute("UPDATE predictions SET actual_sp = ? WHERE id = ?", (float(actual_sp), int(row_id)))
        conn.commit()


def delete_prediction(row_id: int) -> None:
    """Delete one saved prediction row by SQLite primary key."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(row_id),))
        conn.commit()


def clear_all_predictions() -> None:
    """Delete all saved predictions from SQLite."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()


def get_setting(key: str, default: str) -> str:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        conn.commit()
