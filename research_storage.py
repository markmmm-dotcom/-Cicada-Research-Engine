
import sqlite3
import json

from pathlib import Path
from datetime import datetime


DB_PATH = Path(__file__).parent / "research.db"




def initialize_storage():
    with sqlite3.connect(DB_PATH) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS rune_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS page_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                transcription TEXT NOT NULL,
                source TEXT,
                notes TEXT,
                version_number INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (page_id)
                    REFERENCES liber_primus_pages(id)
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS liber_primus_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_code TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                transcription TEXT NOT NULL,
                source TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        columns = [
            row[1]
            for row in db.execute(
                "PRAGMA table_info(rune_analyses)"
            ).fetchall()
        ]

        if "page_id" not in columns:
            db.execute("""
                ALTER TABLE rune_analyses
                ADD COLUMN page_id INTEGER
            """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS ai_research_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_label TEXT NOT NULL,
                model TEXT NOT NULL,
                verdict TEXT NOT NULL,
                input_excerpt TEXT NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_ai_research_run(page_label, model, verdict, input_excerpt, results):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        cursor = db.execute("""
            INSERT INTO ai_research_runs
            (page_label, model, verdict, input_excerpt, results_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            page_label,
            model,
            verdict,
            input_excerpt[:500],
            json.dumps(results, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
        ))

        return cursor.lastrowid


def get_ai_research_runs(limit=20):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row

        rows = db.execute("""
            SELECT * FROM ai_research_runs
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def update_hypothesis_status(hypothesis_id, new_status):
    with sqlite3.connect(DB_PATH) as db:
        cursor = db.execute(
            """
            UPDATE hypotheses
            SET status = ?
            WHERE id = ?
            """,
            (new_status, hypothesis_id),
        )
        return cursor.rowcount



def save_rune_analysis(original_text, results, page_id=None):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        cursor = db.execute("""
            INSERT INTO rune_analyses
            (original_text, results_json, created_at, page_id)
            VALUES (?, ?, ?, ?)
        """, (
            original_text,
            json.dumps(results, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
            page_id
        ))

        return cursor.lastrowid



def get_rune_analyses():
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row

        rows = db.execute("""
            SELECT * FROM rune_analyses
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]

def add_liber_primus_page(
    page_code,
    title,
    transcription,
    source="",
    notes=""
):
    initialize_storage()

    now = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(DB_PATH) as db:
        cursor = db.execute("""
            INSERT INTO liber_primus_pages
            (page_code, title, transcription, source, notes,
             created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            page_code,
            title,
            transcription,
            source,
            notes,
            now,
            now
        ))

        return cursor.lastrowid


def get_liber_primus_pages():
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row

        rows = db.execute("""
            SELECT id, page_code, title, source,
                   notes, created_at, updated_at
            FROM liber_primus_pages
            ORDER BY page_code
        """).fetchall()

        return [dict(row) for row in rows]


def get_liber_primus_page(page_id):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row

        row = db.execute("""
            SELECT * FROM liber_primus_pages
            WHERE id = ?
        """, (page_id,)).fetchone()

        return dict(row) if row else None


def get_page_versions(page_id):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row

        rows = db.execute("""
            SELECT *
            FROM page_versions
            WHERE page_id = ?
            ORDER BY version_number DESC
        """, (page_id,)).fetchall()

        return [dict(row) for row in rows]


def update_liber_primus_page(page_id, title, transcription, source="", notes=""):
    initialize_storage()
    now = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(DB_PATH) as db:

        db.row_factory = sqlite3.Row

        old_page = db.execute("""
            SELECT * FROM liber_primus_pages
            WHERE id = ?
        """, (page_id,)).fetchone()

        if old_page is None:
            return 0

        version_number = db.execute("""
            SELECT COALESCE(MAX(version_number), 0) + 1
            FROM page_versions
            WHERE page_id = ?
        """, (page_id,)).fetchone()[0]

        db.execute("""
            INSERT INTO page_versions (
                page_id,
                title,
                transcription,
                source,
                notes,
                version_number,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            page_id,
            old_page["title"],
            old_page["transcription"],
            old_page["source"],
            old_page["notes"],
            version_number,
            now
        ))

        cursor = db.execute("""
            UPDATE liber_primus_pages
            SET title = ?,
                transcription = ?,
                source = ?,
                notes = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            title,
            transcription,
            source,
            notes,
            now,
            page_id
        ))

        return cursor.rowcount


    
def delete_liber_primus_page(page_id):
    initialize_storage()

    with sqlite3.connect(DB_PATH) as db:
        linked_analyses = db.execute(
            """
            SELECT COUNT(*)
            FROM rune_analyses
            WHERE page_id = ?
            """,
            (page_id,)
        ).fetchone()[0]

        if linked_analyses > 0:
            return {
                "deleted": False,
                "reason": "linked_analyses",
                "count": linked_analyses
            }

        cursor = db.execute(
            """
            DELETE FROM liber_primus_pages
            WHERE id = ?
            """,
            (page_id,)
        )

        if cursor.rowcount == 0:
            return {
                "deleted": False,
                "reason": "not_found",
                "count": 0
            }

        return {
            "deleted": True,
            "reason": None,
            "count": 0
        }
