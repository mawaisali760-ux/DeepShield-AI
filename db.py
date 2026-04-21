import sqlite3
from datetime import datetime

def save_result(file_name, file_type, prediction, confidence):
    conn = sqlite3.connect("detections.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT,
            file_type TEXT,
            prediction TEXT,
            confidence REAL,
            timestamp TEXT
        )
    """)

    cursor.execute("""
        INSERT INTO detection_history
        (file_name, file_type, prediction, confidence, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (
        file_name,
        file_type,
        prediction,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

def fetch_history():
    conn = sqlite3.connect("detections.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT file_name, file_type, prediction, confidence, timestamp
        FROM detection_history
        ORDER BY timestamp DESC
    """)

    rows = cursor.fetchall()
    conn.close()
    return rows
