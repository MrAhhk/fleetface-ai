-- Schema tham khảo nếu triển khai trên Supabase PostgreSQL (Free Tier 500MB)
CREATE TABLE IF NOT EXISTS devices (
  device_id TEXT PRIMARY KEY,
  vehicle_plate TEXT NOT NULL,
  status TEXT DEFAULT 'OFFLINE',
  current_driver TEXT,
  mode TEXT,
  fps REAL DEFAULT 0,
  similarity REAL DEFAULT 0,
  liveness_score REAL DEFAULT 0,
  shift_active BOOLEAN DEFAULT FALSE,
  shift_duration_sec INTEGER DEFAULT 0,
  last_seen TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS drivers (
  driver_code TEXT PRIMARY KEY,
  full_name TEXT NOT NULL,
  embedding JSONB NOT NULL,
  sample_count INTEGER DEFAULT 5,
  avatar_b64 TEXT,
  vehicle_assigned TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS shifts (
  id TEXT PRIMARY KEY,
  device_id TEXT REFERENCES devices(device_id),
  vehicle_plate TEXT,
  driver_code TEXT,
  driver_name TEXT NOT NULL,
  start_time TIMESTAMPTZ NOT NULL,
  end_time TIMESTAMPTZ,
  duration_sec INTEGER DEFAULT 0,
  status TEXT DEFAULT 'ACTIVE',
  snapshot_b64 TEXT
);

CREATE TABLE IF NOT EXISTS notifications (
  id TEXT PRIMARY KEY,
  device_id TEXT,
  vehicle_plate TEXT,
  event_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  driver_name TEXT,
  similarity REAL DEFAULT 0,
  liveness_score REAL DEFAULT 0,
  snapshot_b64 TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  timestamp_ms BIGINT NOT NULL
);
