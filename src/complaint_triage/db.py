import logging
import os

import psycopg
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)

#the narrative itself is never stored, only its length (data minimisation)
INSERT_SQL = """
INSERT INTO predictions (complaint_id, text_length, label, top_score, top3, model_version, crosswalk_version, latency_ms)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


def save_prediction(complaint_id, text_length, label, top_score, top3, model_version, crosswalk_version, latency_ms):
    url = os.environ.get("DATABASE_URL")
    if not url:
        log.debug("DATABASE_URL not set; prediction not stored")
        return
    try:
        with psycopg.connect(url) as conn:
            conn.execute(INSERT_SQL, (complaint_id, text_length, label, top_score, Jsonb(top3),
                                      model_version, crosswalk_version, latency_ms))
    except psycopg.Error:
        log.exception("could not store the prediction")
