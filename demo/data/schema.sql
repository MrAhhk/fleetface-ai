-- ============================================================================
-- FleetFace AI — Local SQLite Schema (Demo Web Application)
-- Tables aligned with Report Table 3.2: drivers, shifts, notifications,
-- settings, and sync_queue (Offline-first).
-- ============================================================================

CREATE TABLE IF NOT EXISTS drivers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    driver_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    sample_count INTEGER DEFAULT 5,
    avatar_file TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shifts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    driver_id INTEGER,
    driver_name TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration_sec INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    checkin_snapshot TEXT,
    gps_coords TEXT DEFAULT '10.7769,106.7009',
    gps_address TEXT DEFAULT '',
    close_reason TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    driver_name TEXT,
    similarity REAL DEFAULT 0.0,
    liveness_score REAL DEFAULT 0.0,
    snapshot_file TEXT,
    created_at TEXT NOT NULL,
    synced INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cloud_path TEXT NOT NULL,
    json_body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
