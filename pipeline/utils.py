"""Shared lookup and run-bookkeeping helpers used by the pipeline and the LLM agents."""

# pylint: disable=duplicate-code

import json
import logging
import secrets
import sqlite3
from datetime import datetime

from pipeline.database import get_connection, save_to_db, update_row_db
from pipeline.logging_config import configure_logging, describe_error
from pipeline.models import DailyRun

configure_logging()

WAIT_SECONDS = 5


def generate_time_id(random_length=4) -> str:
    """Build a sortable ID from the current timestamp plus a random hex suffix."""
    # Timestamp down to seconds
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # Append random hex bytes
    random_suffix = secrets.token_hex(random_length // 2)
    return f"{timestamp}_{random_suffix}"


def get_papers(dailyrun_id):
    """Return the papers associated with a dailyrun as JSON-ready dicts.

    Raises sqlite3.Error if the database can't be read, so callers can tell a
    database failure apart from a run that has no papers.
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        # get the papers_ids JSON array from the dailyRun row and decode it into
        # individual arxiv_ids
        paper_ids = []
        cursor.execute("SELECT papers_ids FROM dailyRun WHERE id = ?", (dailyrun_id,))
        row = cursor.fetchone()
        if row and row["papers_ids"]:
            try:
                paper_ids = json.loads(row["papers_ids"])
            except json.JSONDecodeError as e:
                logging.error(
                    "Exception on get_papers(): Decoding papers_ids from dailyRun %s: %s",
                    dailyrun_id,
                    describe_error(e),
                )

        papers_processed = []
        # Extract papers with IDs from paper_ids from the papers table
        for arxiv_id in paper_ids:
            cursor.execute("SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,))
            res = cursor.fetchone()
            # add paper to papers_processed
            if res is not None:
                papers_processed.append(res)
    except sqlite3.Error as e:
        logging.error(
            "Exception on get_papers(): Reading papers for dailyRun %s: %s",
            dailyrun_id,
            describe_error(e),
        )
        raise
    finally:
        # close the read connection
        if conn is not None:
            conn.close()

    # Prepare paper data p is a sqlite3.Row object, convert it to a dict for JSON serialization
    return [dict(p) for p in papers_processed]


def drop_unsummarized_papers(dailyrun_id):
    """Remove the run's papers that have no complete summary, so nothing uses them.

    They are deleted from the papers table (a later run can then pick them again)
    and from the run's papers_ids (which the newsletter and podcast read).
    Returns (dropped_ids, kept_ids). Raises sqlite3.Error if the database fails.
    """
    dropped, kept = [], []
    # a paper matched under several categories can be listed twice: count it once
    papers = {p["arxiv_id"]: p for p in get_papers(dailyrun_id)}
    for arxiv_id, paper in papers.items():
        complete = paper["ai_summary"] and paper["ai_why_relevant"]
        (kept if complete else dropped).append(arxiv_id)

    if dropped:
        conn = get_connection()
        try:
            # one transaction: both changes are saved, or neither is
            with conn:
                conn.executemany(
                    "DELETE FROM papers WHERE arxiv_id = ?", [(i,) for i in dropped]
                )
                conn.execute(
                    "UPDATE dailyRun SET papers_ids = ? WHERE id = ?",
                    (json.dumps(kept), dailyrun_id),
                )
        finally:
            conn.close()
    return dropped, kept


def get_id(id_type: str, dailyrun_id):
    """Return the newsletter_id or podcast_id column value for a dailyrun."""
    if id_type == "newsletter":
        column = "newsletter_id"
    elif id_type == "podcastEpisode":
        column = "podcast_id"
    else:
        logging.error("Exception on get_id(): Unknown type '%s'", id_type)
        return None

    conn = None
    result_id = None
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(f"SELECT {column} FROM dailyRun WHERE id = ?", (dailyrun_id,))
        row = cursor.fetchone()
        if row:
            result_id = row[column]
    except sqlite3.Error as e:
        logging.error(
            "Exception on get_id(): Failed to get %s for dailyRun %s: %s",
            column,
            dailyrun_id,
            describe_error(e),
        )
    finally:
        if conn is not None:
            conn.close()

    return result_id


def finish_daily_run(dailyrun_id, status, started_at, error_message=None):
    """Record the final status, completion time and error message on the dailyRun row.

    If the run ended before its dailyRun row was created (e.g. fetching or paper
    selection failed), a new row is inserted so the run is still recorded.
    """
    if dailyrun_id is None:
        try:
            save_to_db(
                DailyRun(
                    id=generate_time_id(),
                    started_at=started_at,
                    completed_at=datetime.now(),
                    status=status,
                    error_message=error_message,
                ),
                "dailyRun",
            )
        except sqlite3.Error as e:
            logging.error(
                "Exception on finish_daily_run(): Failed to create dailyRun row "
                "for status %s: %s",
                status.value,
                describe_error(e),
            )
        return
    try:
        update_row_db(
            col_name="completed_at",
            new_value=datetime.now().isoformat(),
            row_id=dailyrun_id,
            table_name="dailyRun",
        )
        update_row_db(
            col_name="status",
            new_value=status.value,
            row_id=dailyrun_id,
            table_name="dailyRun",
        )
        if error_message:
            update_row_db(
                col_name="error_message",
                new_value=error_message,
                row_id=dailyrun_id,
                table_name="dailyRun",
            )
    except (sqlite3.Error, ValueError) as e:
        logging.error(
            "Exception on finish_daily_run(): Failed to update dailyRun %s: %s",
            dailyrun_id,
            describe_error(e),
        )
