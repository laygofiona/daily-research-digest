"""Tests for the daily pipeline.

The first group are smoke tests that verify external dependencies (arXiv, OpenAI,
S3, config, .env) are reachable. The rest are offline unit tests for the pipeline
logic: each runs against a fresh SQLite database in a temp directory, with the
LLM, SMTP, S3 and arXiv calls replaced by mocks.
"""

# The unit tests deliberately exercise private helpers such as _select_top_papers
# and _publish_podcast.
# pylint: disable=protected-access,too-many-lines

import datetime
import io
import json
import logging
import os
import re
import shutil
import smtplib
import sqlite3
from decimal import Decimal
from types import SimpleNamespace
from unittest import mock

import pytest
import aiohttp
import arxiv
import boto3
import requests
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError, NoCredentialsError
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior, UserError
from pydantic_ai.usage import RunUsage

from llm import agents
from pipeline import database
from pipeline import main as main_mod
from pipeline import retry as retry_mod
from pipeline import logging_config
from pipeline import schedule
from pipeline import utils
from pipeline.database import init_db, save_to_db, update_row_db
from pipeline.errors import StageError
from pipeline.logging_config import describe_error
from pipeline.metrics import llmMetrics, runMetrics
from pipeline.models import DailyRun, Paper, Preferences, StatusEnum

load_dotenv()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
REQUIRED_ENV_KEYS = [
    "OPENAI_API_KEY",
    "SENDER_EMAIL",
    "RECEIVER_EMAIL",
    "APP_PASSWORD",
    "BUCKET_NAME",
    "AWS_REGION",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_PROVIDER",
]


def test_arxiv_connection():
    """Check that the arXiv API is reachable and returns results."""
    search = arxiv.Search(query="cat:cs.AI", max_results=1)
    results = list(arxiv.Client().results(search))
    assert len(results) == 1


def test_openai_api_key_credits():
    """Check that the configured OpenAI API key is valid and has credits."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    try:
        response = client.models.list()
    except OpenAIError as e:
        pytest.fail(f"OpenAI API key is invalid or has no available credits: {e}")
    assert len(response.data) > 0


def test_s3_bucket_connection():
    """Check that the configured S3 bucket is reachable with current credentials."""
    bucket_name = os.getenv("BUCKET_NAME")
    assert bucket_name, "BUCKET_NAME is not set in the environment"

    s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
    try:
        s3.head_bucket(Bucket=bucket_name)
    except (ClientError, NoCredentialsError) as e:
        pytest.fail(f"Could not connect to S3 bucket '{bucket_name}': {e}")


def test_config_json_is_valid():
    """Check that config.json parses into valid, internally-consistent Preferences."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    # will raise a validation error if any field is missing or the wrong type
    preferences = Preferences(**config_data)

    assert len(preferences.arxiv_categories) > 0
    assert len(preferences.keywords) > 0
    assert preferences.papers_per_digest > 0
    assert preferences.max_papers_fetched_per_category > 0
    assert preferences.papers_per_digest <= preferences.max_papers_fetched_per_category


def test_env_file_has_required_keys():
    """Check that the .env file is populated with all required keys."""
    for key in REQUIRED_ENV_KEYS:
        value = os.getenv(key)
        assert value, f"Missing or empty required .env key: {key}"


# ---------------------------------------------------------------------------
# Offline unit tests: helpers and fixtures
# ---------------------------------------------------------------------------

RUN_ID = "20261221120000_abcd"


@pytest.fixture(name="db")
def fixture_db(tmp_path, monkeypatch):
    """Run the test inside tmp_path so every helper's default "app.db" is a fresh DB."""
    monkeypatch.chdir(tmp_path)
    init_db()
    return tmp_path / "app.db"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Skip the rate-limit sleeps in the LLM steps and tenacity's retry backoff.

    agents.time is the global time module, and tenacity's default sleep calls
    time.sleep, so this one patch covers both.
    """
    monkeypatch.setattr(agents.time, "sleep", lambda *_: None)


def make_paper(arxiv_id, abstract="A study about python tooling."):
    """Build a Paper with sensible defaults."""
    now = datetime.datetime.now()
    return Paper(
        arxiv_id=arxiv_id,
        title=f"Title {arxiv_id}",
        authors=["Ada Lovelace"],
        abstract=abstract,
        categories=["cs.AI"],
        primary_category="cs.AI",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
        updated_at=now,
        fetched_at=now,
    )


def create_run(run_id=RUN_ID, paper_ids=None):
    """Insert a RUNNING dailyRun row (and its papers) into the test DB."""
    for pid in paper_ids or []:
        save_to_db(make_paper(pid), "papers")
    save_to_db(
        DailyRun(
            id=run_id,
            started_at=datetime.datetime.now(),
            status=StatusEnum.RUNNING,
            papers_ids=paper_ids,
        ),
        "dailyRun",
    )


def fetch_runs(db_path):
    """Return every dailyRun row as a dict."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM dailyRun ORDER BY rowid")]
    conn.close()
    return rows


def make_prefs(papers_per_digest=2):
    """Preferences-like object with only the fields main() reads."""
    return SimpleNamespace(
        arxiv_categories=["cs.AI"],
        keywords=["python"],
        max_papers_fetched_per_category=10,
        papers_per_digest=papers_per_digest,
        user_intention="learn about python tooling",
        tone="casual",
    )


# ---------------------------------------------------------------------------
# pipeline.utils
# ---------------------------------------------------------------------------


def test_generate_time_id_format_and_uniqueness():
    """IDs are a sortable timestamp plus a random hex suffix."""
    ids = {utils.generate_time_id() for _ in range(50)}
    assert len(ids) > 1
    for run_id in ids:
        assert re.fullmatch(r"\d{14}_[0-9a-f]{4}", run_id)


@pytest.mark.usefixtures("db")
def test_get_papers_returns_only_the_runs_papers():
    """get_papers loads the papers listed on the dailyRun row, not other papers."""
    create_run(paper_ids=["p1", "p2"])
    save_to_db(make_paper("other"), "papers")

    papers = utils.get_papers(RUN_ID)

    assert sorted(p["arxiv_id"] for p in papers) == ["p1", "p2"]
    assert all(isinstance(p, dict) for p in papers)


@pytest.mark.usefixtures("db")
def test_filter_papers_picks_unsummarized_papers_again():
    """Papers saved without a summary can be selected again; summarized ones can't."""
    for arxiv_id, summary in (("done", "a summary"), ("failed", None), ("empty", "")):
        paper = make_paper(arxiv_id)
        paper.ai_summary = summary
        save_to_db(paper, "papers")
    candidates = [make_paper(pid) for pid in ("done", "failed", "empty", "new")]

    run_id = agents.LLMClient.filter_papers(candidates, ["python"], 5, "learn")

    selected = [p["arxiv_id"] for p in utils.get_papers(run_id)]
    assert selected == ["failed", "empty", "new"]


@pytest.mark.usefixtures("db")
def test_drop_unsummarized_papers_only_touches_this_run():
    """Papers missing either text are dropped; other runs' papers are left alone."""
    create_run(paper_ids=["full", "half", "none"])
    save_to_db(make_paper("other"), "papers")
    update_row_db("ai_summary", "text", "full", "papers")
    update_row_db("ai_why_relevant", "text", "full", "papers")
    update_row_db("ai_summary", "text", "half", "papers")

    assert utils.drop_unsummarized_papers(RUN_ID) == (["half", "none"], ["full"])

    assert [p["arxiv_id"] for p in utils.get_papers(RUN_ID)] == ["full"]
    with sqlite3.connect("app.db") as conn:
        left = {row[0] for row in conn.execute("SELECT arxiv_id FROM papers")}
    assert left == {"full", "other"}


@pytest.mark.usefixtures("db")
def test_get_papers_returns_empty_list_for_run_without_papers():
    """A run with no selected papers is not an error."""
    create_run(paper_ids=[])
    assert utils.get_papers(RUN_ID) == []


def test_get_papers_raises_on_database_error(db):
    """A database failure is raised, not hidden as an empty list."""
    create_run(paper_ids=["p1"])
    conn = sqlite3.connect(db)
    conn.execute("DROP TABLE papers")
    conn.commit()
    conn.close()

    with pytest.raises(sqlite3.Error):
        utils.get_papers(RUN_ID)


# ---------------------------------------------------------------------------
# llm.agents
# ---------------------------------------------------------------------------


def fake_summary_result(summary="short summary", why="why it matters"):
    """Mimic the object returned by Agent.run_sync for the summarizer."""
    return SimpleNamespace(
        output=SimpleNamespace(ai_summary=summary, ai_why_relevant=why)
    )


def test_summarize_papers_counts_failures_and_writes_successes(db, monkeypatch):
    """Only the run's papers are summarized; failures are counted, successes saved."""
    create_run(paper_ids=["p1", "p2"])
    # a paper fetched today but not selected for this run must be ignored
    save_to_db(make_paper("not-selected"), "papers")

    agent = mock.MagicMock()
    # p1 succeeds; p2 fails on every one of its 4 retry attempts
    agent.run_sync.side_effect = [fake_summary_result()] + [
        RuntimeError("LLM down")
    ] * 4
    monkeypatch.setattr(agents, "Agent", mock.MagicMock(return_value=agent))
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())
    monkeypatch.setattr(agents, "_extract_pdf_text_from_url", lambda url: "pdf text")

    failed = agents.LLMClient.summarize_papers(RUN_ID, "learn", "casual")

    assert failed == 1
    assert agent.run_sync.call_count == 5
    conn = sqlite3.connect(db)
    summaries = dict(conn.execute("SELECT arxiv_id, ai_summary FROM papers").fetchall())
    conn.close()
    assert summaries == {"p1": "short summary", "p2": None, "not-selected": None}


@pytest.mark.usefixtures("db")
def test_summarize_papers_returns_zero_when_no_papers(monkeypatch):
    """No selected papers means nothing failed and the LLM is never called."""
    create_run(paper_ids=[])
    agent_cls = mock.MagicMock()
    monkeypatch.setattr(agents, "Agent", agent_cls)

    assert agents.LLMClient.summarize_papers(RUN_ID, "learn", "casual") == 0
    agent_cls.assert_not_called()


def test_summarize_papers_returns_none_on_database_error(monkeypatch):
    """A database error while loading papers means the step could not run."""
    monkeypatch.setattr(
        agents,
        "get_papers",
        mock.MagicMock(side_effect=sqlite3.OperationalError("locked")),
    )
    assert agents.LLMClient.summarize_papers(RUN_ID, "learn", "casual") is None


@pytest.mark.parametrize(
    "method", ["generate_newsletter_content", "generate_podcast_script"]
)
def test_content_steps_raise_stage_error_on_database_error(monkeypatch, method):
    """Newsletter and podcast generation turn a DB error into a StageError."""
    monkeypatch.setattr(
        agents,
        "get_papers",
        mock.MagicMock(side_effect=sqlite3.OperationalError("locked")),
    )
    with pytest.raises(StageError) as exc_info:
        getattr(agents.LLMClient, method)(RUN_ID, "casual", "learn")
    assert exc_info.value.stage == method


def test_select_top_papers_skips_llm_when_under_limit(monkeypatch):
    """With no more candidates than the limit, all are kept without an LLM call."""
    agent_cls = mock.MagicMock()
    monkeypatch.setattr(agents, "Agent", agent_cls)
    papers = [make_paper("p1"), make_paper("p2")]

    top, ids = agents._select_top_papers(papers, 2, "learn", ["python"])

    assert top == papers
    assert ids == ["p1", "p2"]
    agent_cls.assert_not_called()


def test_select_top_papers_returns_llm_selection(monkeypatch):
    """The papers whose IDs the ranking agent returns are selected."""
    agent = mock.MagicMock()
    agent.run_sync.return_value = SimpleNamespace(
        output=SimpleNamespace(selected_ids=["p3", "p1"])
    )
    monkeypatch.setattr(agents, "Agent", mock.MagicMock(return_value=agent))
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())
    papers = [make_paper(f"p{i}") for i in range(1, 5)]

    top, ids = agents._select_top_papers(papers, 2, "learn", ["python"])

    assert ids == ["p3", "p1"]
    assert [p.arxiv_id for p in top] == ["p3", "p1"]


@pytest.mark.parametrize("failure_point", ["init", "run_sync"])
def test_select_top_papers_raises_stage_error_on_llm_failure(
    monkeypatch, failure_point
):
    """A ranking failure raises instead of looking like a day with no papers."""
    if failure_point == "init":
        agent_cls = mock.MagicMock(side_effect=RuntimeError("bad API key"))
    else:
        agent = mock.MagicMock()
        agent.run_sync.side_effect = TimeoutError("LLM timeout")
        agent_cls = mock.MagicMock(return_value=agent)
    monkeypatch.setattr(agents, "Agent", agent_cls)
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())
    papers = [make_paper(f"p{i}") for i in range(5)]

    with pytest.raises(StageError) as exc_info:
        agents._select_top_papers(papers, 2, "learn", ["python"])
    assert exc_info.value.stage == "filter_papers"


# ---------------------------------------------------------------------------
# pipeline.main helpers
# ---------------------------------------------------------------------------


def test_checkpoint_db_moves_wal_writes_into_db_file(db, tmp_path):
    """After the checkpoint, a copy of app.db alone (no -wal file) has every write."""
    wal = tmp_path / "app.db-wal"
    # An idle open connection keeps SQLite from folding the WAL in on close,
    # like a run where something still holds the database at exit
    keeper = sqlite3.connect(db)
    # connect() is lazy; a finished query really opens the file without holding a lock
    keeper.execute("SELECT count(*) FROM sqlite_master").fetchone()
    try:
        create_run()
        assert wal.stat().st_size > 0

        assert database.checkpoint_db() is True
        assert wal.stat().st_size == 0
    finally:
        keeper.close()

    copy = tmp_path / "uploaded.db"
    shutil.copy(db, copy)
    conn = sqlite3.connect(copy)
    try:
        assert conn.execute("SELECT id FROM dailyRun").fetchall() == [(RUN_ID,)]
    finally:
        conn.close()


def test_checkpoint_db_does_not_create_missing_db(tmp_path, monkeypatch):
    """A run that never made app.db must not leave an empty one to upload."""
    monkeypatch.chdir(tmp_path)

    assert database.checkpoint_db() is False
    assert not (tmp_path / "app.db").exists()


def test_main_checkpoints_db_even_when_recording_status_fails(monkeypatch):
    """The checkpoint runs last, even if the pipeline and finish_daily_run both fail."""
    calls = []

    def fail_init_db():
        raise sqlite3.OperationalError("disk I/O error")

    def fail_finish(*_args):
        calls.append("finish_daily_run")
        raise RuntimeError("could not record status")

    monkeypatch.setattr(main_mod, "init_db", fail_init_db)
    monkeypatch.setattr(main_mod, "finish_daily_run", fail_finish)
    monkeypatch.setattr(
        main_mod, "checkpoint_db", lambda: calls.append("checkpoint_db")
    )

    with pytest.raises(RuntimeError):
        main_mod.main()
    assert calls == ["finish_daily_run", "checkpoint_db"]


def test_finish_daily_run_updates_existing_row(db):
    """Status, completion time and error message are written to the run's row."""
    create_run()
    started_at = datetime.datetime.now()

    utils.finish_daily_run(
        RUN_ID, StatusEnum.PARTIAL, started_at, "podcast: failed to build episode MP3"
    )

    [row] = fetch_runs(db)
    assert row["status"] == "partial"
    assert row["error_message"] == "podcast: failed to build episode MP3"
    assert datetime.datetime.fromisoformat(row["completed_at"])


def test_finish_daily_run_creates_row_when_run_never_started(db):
    """A run that failed before its dailyRun row existed is still recorded."""
    started_at = datetime.datetime(2026, 12, 21, 7, 0, 0)

    utils.finish_daily_run(
        None, StatusEnum.FAILED, started_at, "ConnectionError: arxiv down"
    )

    [row] = fetch_runs(db)
    assert row["status"] == "failed"
    assert row["error_message"] == "ConnectionError: arxiv down"
    assert row["started_at"] == started_at.isoformat()
    assert row["completed_at"] is not None
    assert re.fullmatch(r"\d{14}_[0-9a-f]{4}", row["id"])


def test_finish_daily_run_does_not_raise_on_database_error(monkeypatch):
    """Recording the status must never crash main()'s finally block."""
    monkeypatch.setattr(
        utils,
        "update_row_db",
        mock.MagicMock(side_effect=sqlite3.OperationalError("locked")),
    )
    utils.finish_daily_run(RUN_ID, StatusEnum.SUCCESS, datetime.datetime.now())


@pytest.mark.parametrize(
    "failing_step, expected",
    [
        ("build_podcast_episode", "podcast: failed to build episode MP3"),
        ("upload_podcast_episode", "podcast: failed to upload episode to S3"),
        ("regenerate_rss_feed", "podcast: failed to generate RSS feed"),
        ("upload_rss_to_s3", "podcast: failed to upload RSS feed to S3"),
        (None, None),
    ],
)
def test_publish_podcast_reports_failing_step(monkeypatch, failing_step, expected):
    """Each podcast step's failure is reported by name; later steps are skipped."""
    steps = {
        "build_podcast_episode": mock.MagicMock(return_value="/tmp/ep.mp3"),
        "upload_podcast_episode": mock.MagicMock(return_value="https://s3/ep.mp3"),
        "regenerate_rss_feed": mock.MagicMock(return_value="/tmp/feed.xml"),
        "upload_rss_to_s3": mock.MagicMock(return_value="https://s3/feed.xml"),
    }
    if failing_step:
        steps[failing_step].return_value = None
    for name, fake in steps.items():
        monkeypatch.setattr(main_mod, name, fake)
    monkeypatch.setattr(main_mod, "get_id", mock.MagicMock(return_value=42))
    monkeypatch.setattr(main_mod, "update_row_db", mock.MagicMock())
    monkeypatch.setattr(main_mod, "REGION", "ca-central-1")

    assert main_mod._publish_podcast(RUN_ID) == expected

    order = list(steps)
    if failing_step:
        for later in order[order.index(failing_step) + 1 :]:
            steps[later].assert_not_called()


def test_publish_podcast_reports_missing_region(monkeypatch):
    """Without AWS_REGION the podcast step is skipped with a clear reason."""
    build = mock.MagicMock()
    monkeypatch.setattr(main_mod, "build_podcast_episode", build)
    monkeypatch.setattr(main_mod, "REGION", None)

    assert main_mod._publish_podcast(RUN_ID) == "podcast: AWS_REGION is not set"
    build.assert_not_called()


def test_upload_steps_do_not_touch_bucket_setup(monkeypatch):
    """The daily run only uploads; it never creates the bucket or changes its policy."""
    s3 = mock.MagicMock()
    monkeypatch.setattr(main_mod.boto3, "client", mock.MagicMock(return_value=s3))
    monkeypatch.setattr(
        main_mod.requests,
        "head",
        mock.MagicMock(return_value=SimpleNamespace(status_code=200)),
    )

    main_mod.upload_podcast_episode("/tmp/ep.mp3")
    main_mod.upload_rss_to_s3("/tmp/feed.xml")

    for setup_call in (
        "head_bucket",
        "create_bucket",
        "put_public_access_block",
        "put_bucket_policy",
    ):
        getattr(s3, setup_call).assert_not_called()
    assert s3.upload_file.call_count == 2


def test_email_newsletter_returns_true_on_success(monkeypatch):
    """A sent email returns True and records sent_at."""
    smtp = mock.MagicMock()
    monkeypatch.setattr(main_mod.smtplib, "SMTP_SSL", mock.MagicMock(return_value=smtp))
    update = mock.MagicMock()
    monkeypatch.setattr(main_mod, "update_row_db", update)

    assert main_mod.email_newsletter(
        "<p>hi</p>", "from@example.com", "to@example.com", 7
    )
    smtp.__enter__.return_value.send_message.assert_called_once()
    assert update.call_args.kwargs["col_name"] == "sent_at"


def test_email_newsletter_returns_false_on_smtp_error(monkeypatch):
    """A persistent transient SMTP failure is retried 4 times, then returns False."""
    smtp_ssl = mock.MagicMock(
        side_effect=smtplib.SMTPServerDisconnected("connection unexpectedly closed")
    )
    monkeypatch.setattr(main_mod.smtplib, "SMTP_SSL", smtp_ssl)
    assert (
        main_mod.email_newsletter("<p>hi</p>", "from@example.com", "to@example.com", 7)
        is False
    )
    assert smtp_ssl.call_count == 4


def test_email_newsletter_does_not_retry_bad_app_password(monkeypatch):
    """A rejected login (535) fails on the first attempt: retrying can't fix it."""
    smtp = mock.MagicMock()
    smtp.__enter__.return_value.login.side_effect = smtplib.SMTPAuthenticationError(
        535, b"Username and Password not accepted"
    )
    smtp_ssl = mock.MagicMock(return_value=smtp)
    monkeypatch.setattr(main_mod.smtplib, "SMTP_SSL", smtp_ssl)

    assert (
        main_mod.email_newsletter("<p>hi</p>", "from@example.com", "to@example.com", 7)
        is False
    )
    assert smtp_ssl.call_count == 1


def test_email_newsletter_retries_transient_smtp_error(monkeypatch):
    """A transient connection failure is retried and the email still goes out."""
    smtp = mock.MagicMock()
    smtp_ssl = mock.MagicMock(side_effect=[OSError("connection reset"), smtp])
    monkeypatch.setattr(main_mod.smtplib, "SMTP_SSL", smtp_ssl)
    monkeypatch.setattr(main_mod, "update_row_db", mock.MagicMock())

    assert main_mod.email_newsletter(
        "<p>hi</p>", "from@example.com", "to@example.com", 7
    )
    assert smtp_ssl.call_count == 2
    smtp.__enter__.return_value.send_message.assert_called_once()


def test_select_top_papers_retries_transient_llm_error(monkeypatch):
    """A one-off agent.run_sync failure is retried instead of failing the run."""
    agent = mock.MagicMock()
    agent.run_sync.side_effect = [
        TimeoutError("LLM timeout"),
        SimpleNamespace(output=SimpleNamespace(selected_ids=["p1"])),
    ]
    monkeypatch.setattr(agents, "Agent", mock.MagicMock(return_value=agent))
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())
    papers = [make_paper(f"p{i}") for i in range(1, 5)]

    _, ids = agents._select_top_papers(papers, 1, "learn", ["python"])

    assert ids == ["p1"]
    assert agent.run_sync.call_count == 2


def test_s3_upload_retries_then_reraises_original_error():
    """After 4 failed attempts the original boto3 error is raised, not a RetryError."""
    s3 = mock.MagicMock()
    s3.upload_file.side_effect = ClientError(
        {"Error": {"Code": "SlowDown", "Message": "slow down"}}, "PutObject"
    )
    with pytest.raises(ClientError):
        main_mod._s3_upload_file(s3, "/tmp/ep.mp3", "podcasts/ep.mp3", "audio/mpeg")
    assert s3.upload_file.call_count == 4


def test_pdf_download_does_not_retry_404(monkeypatch):
    """A PDF that returns 404 is requested once, not 4 times."""
    response = requests.Response()
    response.status_code = 404
    get = mock.MagicMock(return_value=response)
    monkeypatch.setattr(agents.requests, "get", get)

    with pytest.raises(requests.HTTPError):
        agents._download_pdf("https://arxiv.org/pdf/missing")
    assert get.call_count == 1


def test_s3_upload_does_not_retry_missing_local_file():
    """A missing local file fails on the first attempt."""
    s3 = mock.MagicMock()
    s3.upload_file.side_effect = FileNotFoundError("media/cover_image.jpeg")
    with pytest.raises(FileNotFoundError):
        main_mod._s3_upload_file(s3, "media/cover_image.jpeg", "k", "image/jpeg")
    assert s3.upload_file.call_count == 1


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


def _aws_error(code, status):
    return ClientError(
        {
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "PutObject",
    )


def _s3_upload_failed(code, status):
    """Build an S3UploadFailedError chained to a ClientError, as boto3 raises it."""
    try:
        try:
            raise _aws_error(code, status)
        except ClientError as e:
            raise S3UploadFailedError(
                f"Failed to upload: {e}"
            )  from e
    except S3UploadFailedError as wrapped:
        return wrapped


@pytest.mark.parametrize(
    "exc, expected",
    [
        # PDF download (requests)
        (_http_error(404), False),
        (_http_error(403), False),
        (_http_error(429), True),
        (_http_error(503), True),
        (requests.ConnectionError("reset"), True),
        (requests.Timeout("slow"), True),
        (requests.exceptions.MissingSchema("no scheme"), False),
        # LLM (pydantic-ai)
        (ModelHTTPError(401, "gpt"), False),
        (ModelHTTPError(400, "gpt", body={"code": "context_length_exceeded"}), False),
        (ModelHTTPError(429, "gpt", body={"code": "insufficient_quota"}), False),
        (ModelHTTPError(429, "gpt", body={"code": "rate_limit_exceeded"}), True),
        (ModelHTTPError(500, "gpt"), True),
        (UnexpectedModelBehavior("invalid structured output"), True),
        (UserError("bad agent config"), False),
        # TTS (edge-tts / aiohttp)
        (
            aiohttp.WSServerHandshakeError(
                None, (), status=403, message="Invalid response status"
            ),
            False,
        ),
        (
            aiohttp.WSServerHandshakeError(None, (), status=503, message="busy"),
            True,
        ),
        (aiohttp.ServerDisconnectedError(), True),
        # S3 (boto3)
        (_aws_error("AccessDenied", 403), False),
        (_aws_error("NoSuchBucket", 404), False),
        (_aws_error("RequestTimeout", 400), True),
        (_aws_error("SlowDown", 503), True),
        (_s3_upload_failed("AccessDenied", 403), False),
        (_s3_upload_failed("InternalError", 500), True),
        (NoCredentialsError(), False),
        # SMTP
        (smtplib.SMTPAuthenticationError(535, b"bad credentials"), False),
        (smtplib.SMTPAuthenticationError(454, b"try again later"), True),
        (smtplib.SMTPRecipientsRefused({"x@example.com": (550, b"no mailbox")}), False),
        (smtplib.SMTPServerDisconnected("closed"), True),
        # local files and bugs
        (FileNotFoundError("missing.mp3"), False),
        (PermissionError("denied"), False),
        (TypeError("bad arg"), False),
        (ConnectionResetError("reset"), True),
        (TimeoutError("timed out"), True),
    ],
)
def test_is_retryable(exc, expected):
    """Transient errors are retried; errors that will never succeed are not."""
    assert retry_mod.is_retryable(exc) is expected


def test_generate_newsletter_html_returns_none_on_database_error(monkeypatch):
    """A DB error while loading papers means no newsletter HTML."""
    monkeypatch.setattr(
        main_mod,
        "get_papers",
        mock.MagicMock(side_effect=sqlite3.OperationalError("locked")),
    )
    assert main_mod.generate_newsletter_html(RUN_ID) is None


# ---------------------------------------------------------------------------
# pipeline.main.main(): end-to-end status logic
# ---------------------------------------------------------------------------


@pytest.fixture(name="pipeline_env")
def fixture_pipeline_env(db, monkeypatch):
    """Patch every external step of main() with a passing fake; tests override one.

    filter_papers creates a real RUNNING dailyRun row in the temp DB, so the
    final status written by main() can be read back from the database.
    """

    def fake_filter_papers(*_args, **_kwargs):
        create_run(paper_ids=["p1", "p2"])
        return RUN_ID

    llm = mock.MagicMock()
    llm.filter_papers.side_effect = fake_filter_papers
    llm.summarize_papers.return_value = 0

    def fake_summarize_papers(*_args, **_kwargs):
        # write summaries for all but the last return_value papers (None: for no paper)
        failed = llm.summarize_papers.return_value
        done = [] if failed is None else ["p1", "p2"][: 2 - failed]
        for pid in done:
            for col in ("ai_summary", "ai_why_relevant"):
                update_row_db(col, "text", pid, "papers")
        return mock.DEFAULT  # i.e. return_value

    llm.summarize_papers.side_effect = fake_summarize_papers

    fakes = SimpleNamespace(
        llm=llm,
        read_config_json=mock.MagicMock(return_value=make_prefs()),
        fetch_papers=mock.MagicMock(return_value=[make_paper("p1"), make_paper("p2")]),
        generate_newsletter_html=mock.MagicMock(return_value="<p>newsletter</p>"),
        email_newsletter=mock.MagicMock(return_value=True),
        _publish_podcast=mock.MagicMock(return_value=None),
    )
    monkeypatch.setattr(main_mod, "LLMClient", llm)
    for name in (
        "read_config_json",
        "fetch_papers",
        "generate_newsletter_html",
        "email_newsletter",
        "_publish_podcast",
    ):
        monkeypatch.setattr(main_mod, name, getattr(fakes, name))
    fakes.db = db
    return fakes


def run_main(env):
    """Run main() and return the single dailyRun row it recorded.

    Also checks the exit contract: main() exits with code 1 only for a FAILED
    run, and returns normally (exit code 0) for SUCCESS and PARTIAL.
    """
    try:
        main_mod.main()
        exit_code = 0
    except SystemExit as e:
        exit_code = e.code
    rows = fetch_runs(env.db)
    assert len(rows) == 1
    assert rows[0]["completed_at"] is not None
    assert exit_code == (1 if rows[0]["status"] == "failed" else 0)
    return rows[0]


def test_main_success(pipeline_env):
    """Every step succeeds: SUCCESS with no error message."""
    row = run_main(pipeline_env)
    assert row["status"] == "success"
    assert row["error_message"] is None
    pipeline_env.email_newsletter.assert_called_once()
    pipeline_env._publish_podcast.assert_called_once_with(RUN_ID)


@pytest.mark.parametrize(
    "summarize_result, expected_message",
    [
        (2, "2 of 2 failed to summarize (p1, p2)"),
        (None, "summarization step could not run"),
    ],
)
def test_main_failed_when_no_paper_summarized(
    pipeline_env, summarize_result, expected_message
):
    """No paper summarized at all: the run is FAILED and nothing is sent."""
    pipeline_env.llm.summarize_papers.return_value = summarize_result
    row = run_main(pipeline_env)
    assert row["status"] == "failed"
    assert row["error_message"] == (
        f"StageError: Stage 'summarize_papers' failed: {expected_message}."
    )
    pipeline_env.llm.generate_newsletter_content.assert_not_called()
    pipeline_env.email_newsletter.assert_not_called()
    pipeline_env._publish_podcast.assert_not_called()


def test_main_success_when_some_papers_summarized(pipeline_env):
    """One of two papers summarized: SUCCESS, with the failure in error_message."""
    pipeline_env.llm.summarize_papers.return_value = 1
    row = run_main(pipeline_env)
    assert row["status"] == "success"
    assert row["error_message"] == "papers: 1 of 2 failed to summarize (p2)"
    # the failed paper is gone from the run (newsletter, podcast) and the papers table
    assert [p["arxiv_id"] for p in utils.get_papers(RUN_ID)] == ["p1"]
    assert json.loads(row["papers_ids"]) == ["p1"]
    with sqlite3.connect(pipeline_env.db) as conn:
        assert conn.execute("SELECT arxiv_id FROM papers").fetchall() == [("p1",)]
    pipeline_env.email_newsletter.assert_called_once()
    pipeline_env._publish_podcast.assert_called_once()


def test_main_partial_when_podcast_publish_fails(pipeline_env):
    """A podcast publishing failure makes the run PARTIAL."""
    pipeline_env._publish_podcast.return_value = (
        "podcast: failed to upload episode to S3"
    )
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == "podcast: failed to upload episode to S3"


def test_main_partial_when_podcast_script_fails(pipeline_env):
    """A podcast script StageError is PARTIAL: the email still goes, the podcast is skipped."""
    pipeline_env.llm.generate_podcast_script.side_effect = StageError(
        "generate_podcast_script", "title is None"
    )
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == "podcast: script generation failed (title is None)"
    pipeline_env.email_newsletter.assert_called_once()
    pipeline_env._publish_podcast.assert_not_called()


@pytest.mark.parametrize(
    "html, email_ok, expected_message",
    [
        (None, True, "newsletter: failed to render HTML"),
        ("<p>newsletter</p>", False, "newsletter: failed to send email"),
    ],
)
def test_main_partial_when_newsletter_fails(
    pipeline_env, html, email_ok, expected_message
):
    """Newsletter render/send failures make the run PARTIAL; the podcast still publishes."""
    pipeline_env.generate_newsletter_html.return_value = html
    pipeline_env.email_newsletter.return_value = email_ok
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == expected_message
    pipeline_env._publish_podcast.assert_called_once()


def test_main_partial_lists_every_failure(pipeline_env):
    """Several non-fatal failures are all recorded in error_message."""
    pipeline_env.llm.summarize_papers.return_value = 1
    pipeline_env.email_newsletter.return_value = False
    pipeline_env._publish_podcast.return_value = "podcast: failed to generate RSS feed"
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == (
        "papers: 1 of 2 failed to summarize (p2); newsletter: failed to send email; "
        "podcast: failed to generate RSS feed"
    )


def test_main_failed_when_newsletter_content_fails(pipeline_env):
    """A newsletter content StageError is fatal: FAILED with the error, nothing sent."""
    pipeline_env.llm.generate_newsletter_content.side_effect = StageError(
        "generate_newsletter_content", "title is None"
    )
    row = run_main(pipeline_env)
    assert row["status"] == "failed"
    assert row["error_message"].startswith(
        "StageError: Stage 'generate_newsletter_content'"
    )
    pipeline_env.email_newsletter.assert_not_called()
    pipeline_env._publish_podcast.assert_not_called()


def test_main_failed_keeps_earlier_failures_in_message(pipeline_env):
    """When a later step raises, earlier non-fatal failures are kept in the message."""
    pipeline_env.llm.summarize_papers.return_value = 1
    pipeline_env.email_newsletter.side_effect = RuntimeError("boom")
    row = run_main(pipeline_env)
    assert row["status"] == "failed"
    assert row["error_message"] == (
        "RuntimeError: boom (earlier failures: papers: 1 of 2 failed to summarize (p2))"
    )


def test_main_success_with_no_new_papers_skips_everything(pipeline_env):
    """Zero selected papers: SUCCESS "no new papers", no LLM content, email or podcast."""

    def filter_nothing(*_args, **_kwargs):
        create_run(paper_ids=[])
        return RUN_ID

    pipeline_env.llm.filter_papers.side_effect = filter_nothing
    row = run_main(pipeline_env)
    assert row["status"] == "success"
    assert row["error_message"] == "no new papers"
    pipeline_env.llm.summarize_papers.assert_not_called()
    pipeline_env.llm.generate_newsletter_content.assert_not_called()
    pipeline_env.llm.generate_podcast_script.assert_not_called()
    pipeline_env.email_newsletter.assert_not_called()
    pipeline_env._publish_podcast.assert_not_called()


def test_main_failed_before_run_row_exists(pipeline_env):
    """A failure before filtering (e.g. arXiv down) still records a FAILED run."""
    pipeline_env.fetch_papers.side_effect = ConnectionError("arxiv down")
    row = run_main(pipeline_env)
    assert row["status"] == "failed"
    assert row["error_message"] == "ConnectionError: arxiv down"
    pipeline_env.llm.filter_papers.assert_not_called()


def test_main_failed_when_paper_ranking_fails(db, monkeypatch):
    """Real filter_papers with a failing ranking agent: FAILED, and no papers saved.

    Uses the real LLMClient.filter_papers so the StageError path from
    _select_top_papers through main() is covered end to end.
    """
    monkeypatch.setattr(
        main_mod, "read_config_json", mock.MagicMock(return_value=make_prefs(2))
    )
    monkeypatch.setattr(
        main_mod,
        "fetch_papers",
        mock.MagicMock(return_value=[make_paper(f"p{i}") for i in range(5)]),
    )
    monkeypatch.setattr(
        agents, "Agent", mock.MagicMock(side_effect=RuntimeError("bad API key"))
    )
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())

    with pytest.raises(SystemExit) as exc_info:
        main_mod.main()
    assert exc_info.value.code == 1

    [row] = fetch_runs(db)
    assert row["status"] == "failed"
    assert "filter_papers" in row["error_message"]
    assert "bad API key" in row["error_message"]
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0
    conn.close()


# ---------------------------------------------------------------------------
# Logging: no emails, keys or config in logs
# ---------------------------------------------------------------------------

SECRET_EMAIL = "reader@example.com"
SECRET_KEY = "sk-proj-SECRETabcdef123456"


def _model_http_401():
    return ModelHTTPError(
        401,
        "gpt",
        body={"message": f"Incorrect API key provided: {SECRET_KEY}"},
    )


def _invalid_config_error():
    try:
        Preferences(keywords=["my secret research topic"])
    except Exception as e:  # pylint: disable=broad-exception-caught
        return e
    raise AssertionError("Preferences accepted an incomplete config")


@pytest.mark.parametrize(
    "exc, expected",
    [
        (
            smtplib.SMTPRecipientsRefused({SECRET_EMAIL: (550, b"no such user")}),
            "SMTPRecipientsRefused (SMTP 550)",
        ),
        (
            smtplib.SMTPAuthenticationError(
                535, f"bad login for {SECRET_EMAIL}".encode()
            ),
            "SMTPAuthenticationError (SMTP 535)",
        ),
        (_model_http_401(), "ModelHTTPError (HTTP 401)"),
        (_aws_error("AccessDenied", 403), "ClientError (AccessDenied, HTTP 403)"),
        (
            _s3_upload_failed("NoSuchBucket", 404),
            "S3UploadFailedError (NoSuchBucket, HTTP 404)",
        ),
        (_http_error(404), "HTTPError (HTTP 404)"),
        (
            StageError("filter_papers", f"agent failed: {SECRET_KEY}"),
            "StageError (stage filter_papers)",
        ),
        (_invalid_config_error(), "ValidationError"),
        (RuntimeError(f"boom {SECRET_EMAIL}"), "RuntimeError"),
        (
            sqlite3.OperationalError("database is locked"),
            "OperationalError (database is locked)",
        ),
    ],
)
def test_describe_error_never_includes_the_message(exc, expected):
    """Errors are logged as type + code only: messages can hold addresses, keys, config."""
    described = logging_config.describe_error(exc)
    assert described == expected
    for secret in (SECRET_EMAIL, SECRET_KEY, "my secret research topic"):
        assert secret not in described


def _emit_through_redacting_handler(logger_name, emit):
    """Log via a handler carrying RedactingFilter and return the formatted output."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(logging_config.RedactingFilter())
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    logger.propagate = False
    try:
        emit(logger)
    finally:
        logger.removeHandler(handler)
        logger.propagate = True
    return stream.getvalue()


def test_redacting_filter_scrubs_secrets_and_traceback_messages(monkeypatch):
    """Whatever slips past the call sites (incl. library logs) is scrubbed at the handler."""
    monkeypatch.setenv("APP_PASSWORD", "hunter2-app-password")

    def emit(logger):
        logger.warning(
            "login %s with %s using %s from AKIAABCDEFGHIJKLMNOP",
            SECRET_EMAIL,
            "hunter2-app-password",
            SECRET_KEY,
        )
        try:
            raise RuntimeError(f"SMTP refused {SECRET_EMAIL}")
        except RuntimeError:
            logger.exception("send failed")

    output = _emit_through_redacting_handler("third_party_lib", emit)

    for secret in (
        SECRET_EMAIL,
        SECRET_KEY,
        "hunter2-app-password",
        "AKIAABCDEFGHIJKLMNOP",
    ):
        assert secret not in output
    assert "[REDACTED]" in output
    # the traceback keeps file/line/function for debugging, but not the message
    assert "Traceback (most recent call last)" in output
    assert "in emit" in output
    assert "SMTP refused" not in output


def test_configure_logging_quiets_url_logging_libraries():
    """arxiv/httpx log query and request URLs at INFO, so only their warnings are kept."""
    logging_config.configure_logging()
    for name in ("arxiv", "httpx", "botocore", "openai", "pydantic_ai"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING


def test_main_logs_no_email_or_config(pipeline_env, monkeypatch, caplog):
    """A full run logs counts and IDs only: no receiver address or user_intention."""
    monkeypatch.setenv("RECEIVER_EMAIL", SECRET_EMAIL)
    monkeypatch.setenv("SENDER_EMAIL", "sender@example.com")
    pipeline_env.llm.summarize_papers.return_value = 1

    with caplog.at_level(logging.INFO):
        run_main(pipeline_env)

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "Newsletter sent." in logged
    for leaked in (
        SECRET_EMAIL,
        "sender@example.com",
        make_prefs().user_intention,
        "[REDACTED]",  # would mean a call site passed a secret and only the filter caught it
    ):
        assert leaked not in logged


def test_main_failure_log_has_error_type_not_message(pipeline_env, caplog):
    """An unexpected exception is logged by type; its message (here an address) is not."""
    pipeline_env.email_newsletter.side_effect = RuntimeError(f"rejected {SECRET_EMAIL}")

    with caplog.at_level(logging.INFO):
        row = run_main(pipeline_env)

    assert row["status"] == "failed"
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("Exception on main(): RuntimeError") for m in messages)
    assert not any(SECRET_EMAIL in m for m in messages)


def test_build_crontab_uses_delivery_time():
    """The generated crontab fires daily at delivery_time's hour and minute."""
    crontab = schedule.build_crontab(datetime.time(8, 5))
    job_lines = [line for line in crontab.splitlines() if not line.startswith("#")]
    assert job_lines == [f"5 8 * * * {schedule.PIPELINE_COMMAND}"]


def test_write_crontab_reads_delivery_time_from_config(tmp_path):
    """write_crontab schedules the job from config.json's delivery_time."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config_data = json.load(f)
    config_data["delivery_time"] = "21:30"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    crontab_path = tmp_path / "crontab"

    scheduled = schedule.write_crontab(str(config_path), str(crontab_path))

    assert scheduled == datetime.time(21, 30)
    assert f"30 21 * * * {schedule.PIPELINE_COMMAND}" in crontab_path.read_text()


# ---------------------------------------------------------------------------
# pipeline.metrics
# ---------------------------------------------------------------------------


def fake_usage(cost):
    """RunUsage of one LLM call with fixed token counts."""
    return RunUsage(requests=1, input_tokens=100, output_tokens=20, cost=cost)


@pytest.mark.usefixtures("db")
def test_summarize_papers_adds_up_usage_of_every_call(monkeypatch):
    """One LLM call per paper: tokens and cost are summed, unknown prices counted."""
    create_run(paper_ids=["p1", "p2"])
    results = [fake_summary_result(), fake_summary_result()]
    results[0].usage = fake_usage(Decimal("0.25"))
    results[1].usage = fake_usage(None)
    agent = mock.MagicMock()
    agent.run_sync.side_effect = results
    monkeypatch.setattr(agents, "Agent", mock.MagicMock(return_value=agent))
    monkeypatch.setattr(agents, "get_model", lambda: "openai:test")
    monkeypatch.setattr(agents, "_extract_pdf_text_from_url", lambda url: "pdf text")
    metric = llmMetrics("summarize_papers")

    failed = agents.LLMClient.summarize_papers(RUN_ID, "learn", "casual", metric)

    assert failed == 0
    assert (metric.input_tokens, metric.output_tokens) == (200, 40)
    assert (metric.total_tokens, metric.total_requests) == (240, 2)
    assert (metric.total_cost, metric.unpriced_calls) == (0.25, 1)
    assert metric.model == "openai:test"
    assert metric.time_taken > 0


def test_stage_collects_each_error_once():
    """Logged errors are collected; the StageError that wraps one is not counted again."""
    metrics = runMetrics()
    with pytest.raises(StageError):
        with metrics.stage("fetch"):
            try:
                raise _http_error(503)
            except requests.HTTPError as e:
                logging.error("Exception on fetch(): %s", describe_error(e))
                raise StageError("fetch", "could not fetch") from e
    with pytest.raises(ValueError):
        with metrics.stage("parse"):
            raise ValueError(SECRET_EMAIL)
    logging.error("outside any stage")

    [logged, raised] = metrics.error_metrics
    assert (logged.stage_name, logged.status_code) == ("fetch", 503)
    assert logged.function_name == "test_stage_collects_each_error_once"
    assert (raised.stage_name, raised.error_message) == ("parse", "ValueError")


def test_main_prints_metrics(pipeline_env, capsys):
    """The console summary has the paper counts, total cost, stages and errors."""

    def fake_newsletter(*_args, llm_metric, **_kwargs):
        llm_metric.record_usage(fake_usage(Decimal("0.5")), "openai:test")

    def fail_publish(_dailyrun_id):
        logging.error("Exception on upload(): failed")
        return "podcast: failed"

    pipeline_env.llm.generate_newsletter_content.side_effect = fake_newsletter
    pipeline_env.llm.summarize_papers.return_value = 1
    pipeline_env._publish_podcast.side_effect = fail_publish
    run_main(pipeline_env)

    out = capsys.readouterr().out
    assert "Papers: 2 fetched, 2 selected, 1 summarized" in out
    assert "Total LLM cost: $0.500000" in out
    assert "Errors: 1\n  [publish_podcast] fail_publish:" in out


def test_main_does_not_record_a_run_when_already_succeeded(pipeline_env):
    """A second run on the same day does nothing and adds no dailyRun row."""
    run_main(pipeline_env)
    run_main(pipeline_env)  # asserts there is still exactly one row
    pipeline_env.fetch_papers.assert_called_once()
