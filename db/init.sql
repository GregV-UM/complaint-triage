CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    complaint_id TEXT,
    text_length INTEGER NOT NULL,
    label TEXT NOT NULL,
    top_score REAL NOT NULL,
    top3 JSONB NOT NULL,
    model_version TEXT NOT NULL,
    crosswalk_version TEXT,
    latency_ms REAL
);
CREATE DATABASE mlflow;
