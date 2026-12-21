"""Tests for the daily pipeline.

The first group are smoke tests that verify external dependencies (arXiv, OpenAI,
S3, config, .env) are reachable. The rest are offline unit tests for the pipeline
logic: each runs against a fresh SQLite database in a temp directory, with the
LLM, SMTP, S3 and arXiv calls replaced by mocks.
"""

# The unit tests deliberately exercise private helpers such as _select_top_papers
# and _publish_podcast.
# pylint: disable=protected-access

import datetime
import json
import os
import re
import smtplib
import sqlite3
from types import SimpleNamespace
from unittest import mock

import pytest
import arxiv
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv

from llm import agents
from pipeline import main as main_mod
from pipeline import schedule
from pipeline import utils
from pipeline.database import init_db, save_to_db
from pipeline.errors import StageError
from pipeline.models import DailyRun, Paper, Preferences, StatusEnum

load_dotenv()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
REQUIRED_ENV_KEYS = [
    "OPENAI_API_KEY",
    "SENDER_EMAIL",
    "RECEIVER_EMAIL",
    "APP_PASSWORD",
    "BUCKET_NAME",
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

    s3 = boto3.client("s3")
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
    """Skip the rate-limit sleeps in the LLM steps."""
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
    agent.run_sync.side_effect = [fake_summary_result(), RuntimeError("LLM down")]
    monkeypatch.setattr(agents, "Agent", mock.MagicMock(return_value=agent))
    monkeypatch.setattr(agents, "get_model", mock.MagicMock())
    monkeypatch.setattr(agents, "_extract_pdf_text_from_url", lambda url: "pdf text")

    failed = agents.LLMClient.summarize_papers(RUN_ID, "learn", "casual")

    assert failed == 1
    assert agent.run_sync.call_count == 2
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

    top, ids = agents._select_top_papers(
        papers, 2, "learn", ["python"]
    )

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

    top, ids = agents._select_top_papers(
        papers, 2, "learn", ["python"]
    )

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
        agents._select_top_papers(
            papers, 2, "learn", ["python"]
        )
    assert exc_info.value.stage == "filter_papers"


# ---------------------------------------------------------------------------
# pipeline.main helpers
# ---------------------------------------------------------------------------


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
    utils.finish_daily_run(
        RUN_ID, StatusEnum.SUCCESS, datetime.datetime.now()
    )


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

    assert (
        main_mod._publish_podcast(RUN_ID) == expected
    )

    order = list(steps)
    if failing_step:
        for later in order[order.index(failing_step) + 1 :]:
            steps[later].assert_not_called()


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
    """An SMTP failure returns False instead of raising."""
    monkeypatch.setattr(
        main_mod.smtplib,
        "SMTP_SSL",
        mock.MagicMock(side_effect=smtplib.SMTPException("auth failed")),
    )
    assert (
        main_mod.email_newsletter("<p>hi</p>", "from@example.com", "to@example.com", 7)
        is False
    )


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
    """Run main() and return the single dailyRun row it recorded."""
    main_mod.main()
    rows = fetch_runs(env.db)
    assert len(rows) == 1
    assert rows[0]["completed_at"] is not None
    return rows[0]


def test_main_success(pipeline_env):
    """Every step succeeds: SUCCESS with no error message."""
    row = run_main(pipeline_env)
    assert row["status"] == "success"
    assert row["error_message"] is None
    pipeline_env.email_newsletter.assert_called_once()
    pipeline_env._publish_podcast.assert_called_once_with(
        RUN_ID
    )


@pytest.mark.parametrize(
    "summarize_result, expected_message",
    [
        (2, "papers: 2 failed to summarize"),
        (None, "papers: summarization step could not run"),
    ],
)
def test_main_partial_when_papers_fail(
    pipeline_env, summarize_result, expected_message
):
    """Paper summarization failures make the run PARTIAL but it still publishes."""
    pipeline_env.llm.summarize_papers.return_value = summarize_result
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == expected_message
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
    pipeline_env._publish_podcast.return_value = (
        "podcast: failed to generate RSS feed"
    )
    row = run_main(pipeline_env)
    assert row["status"] == "partial"
    assert row["error_message"] == (
        "papers: 1 failed to summarize; newsletter: failed to send email; "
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
    pipeline_env.llm.summarize_papers.return_value = 3
    pipeline_env.email_newsletter.side_effect = RuntimeError("boom")
    row = run_main(pipeline_env)
    assert row["status"] == "failed"
    assert row["error_message"] == (
        "RuntimeError: boom (earlier failures: papers: 3 failed to summarize)"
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

    main_mod.main()

    [row] = fetch_runs(db)
    assert row["status"] == "failed"
    assert "filter_papers" in row["error_message"]
    assert "bad API key" in row["error_message"]
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0
    conn.close()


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
