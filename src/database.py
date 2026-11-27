"""
Database Module for GPS and Indoor Position Estimator
------------------------------------------------------
Manages persistence using SQLite for:
1. Beacons (coordinates & metadata)
2. Measurements (true distances, noise, noisy readings, RSSI)
3. Estimated Positions (true vs estimated, error metrics, orthogonality stats)
"""

import sqlite3
import os
from typing import List, Tuple, Dict, Any, Optional
from datetime import datetime

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
    "positioning.db"
)


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Returns a SQLite connection with foreign keys enabled."""
    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initializes the SQLite schema with tables for beacons, measurements, and estimates."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # 1. Beacons Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS beacons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                x REAL NOT NULL,
                y REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 2. Measurements Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                beacon_id INTEGER,
                beacon_name TEXT NOT NULL,
                true_distance REAL NOT NULL,
                measured_distance REAL NOT NULL,
                noise_added REAL NOT NULL,
                signal_strength_rssi REAL NOT NULL,
                is_selected_in_top_k INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (beacon_id) REFERENCES beacons(id) ON DELETE SET NULL
            );
        """)

        # 3. Estimated Positions Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS estimated_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL UNIQUE,
                true_x REAL NOT NULL,
                true_y REAL NOT NULL,
                estimated_x REAL NOT NULL,
                estimated_y REAL NOT NULL,
                error_distance REAL NOT NULL,
                num_beacons_total INTEGER NOT NULL,
                num_beacons_used INTEGER NOT NULL,
                noise_level REAL NOT NULL,
                residual_norm REAL NOT NULL,
                at_r_norm REAL NOT NULL,
                is_orthogonal INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        conn.commit()


def upsert_beacon(name: str, x: float, y: float, db_path: Optional[str] = None) -> int:
    """Inserts or updates a beacon coordinate and returns its ID."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO beacons (name, x, y)
            VALUES (?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                x = excluded.x,
                y = excluded.y
        """, (name, x, y))
        conn.commit()
        
        cursor.execute("SELECT id FROM beacons WHERE name = ?", (name,))
        row = cursor.fetchone()
        return row["id"]


def save_simulation_run(
    session_id: str,
    true_pos: Tuple[float, float],
    est_pos: Tuple[float, float],
    error_dist: float,
    noise_level: float,
    num_total: int,
    num_used: int,
    residual_norm: float,
    at_r_norm: float,
    is_orthogonal: bool,
    measurements: List[Dict[str, Any]],
    db_path: Optional[str] = None
) -> None:
    """Saves a complete simulation session, including measurements and positioning result."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # Save estimate
        cursor.execute("""
            INSERT INTO estimated_positions (
                session_id, true_x, true_y, estimated_x, estimated_y,
                error_distance, num_beacons_total, num_beacons_used,
                noise_level, residual_norm, at_r_norm, is_orthogonal
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id, true_pos[0], true_pos[1], est_pos[0], est_pos[1],
            error_dist, num_total, num_used,
            noise_level, residual_norm, at_r_norm, 1 if is_orthogonal else 0
        ))

        # Save individual measurements
        for m in measurements:
            cursor.execute("""
                INSERT INTO measurements (
                    session_id, beacon_id, beacon_name, true_distance,
                    measured_distance, noise_added, signal_strength_rssi,
                    is_selected_in_top_k
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                m.get("beacon_id"),
                m["beacon_name"],
                m["true_distance"],
                m["measured_distance"],
                m["noise_added"],
                m["signal_strength_rssi"],
                1 if m.get("is_selected", True) else 0
            ))

        conn.commit()


def get_recent_estimates(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent estimation runs ordered by creation time."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM estimated_positions
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        return [dict(row) for row in cursor.fetchall()]


def get_all_estimates(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves all estimation runs ordered by creation time (for export/filtering)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM estimated_positions
            ORDER BY created_at DESC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_estimate_by_session_id(session_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves a single estimation run by its session_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM estimated_positions
            WHERE session_id = ?
        """, (session_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_measurements_for_session(session_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves all measurements associated with a particular session."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM measurements
            WHERE session_id = ?
            ORDER BY signal_strength_rssi DESC
        """, (session_id,))
        return [dict(row) for row in cursor.fetchall()]


def clear_database(db_path: Optional[str] = None) -> None:
    """Clears all records from tables for testing or resetting."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM measurements;")
        cursor.execute("DELETE FROM estimated_positions;")
        cursor.execute("DELETE FROM beacons;")
        conn.commit()
