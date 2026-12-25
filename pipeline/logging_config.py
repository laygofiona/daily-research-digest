"""Shared logging configuration for the pipeline, agents, and utils modules.

Log policy: logs may contain fixed text, counts, run IDs, arXiv IDs and status
values, and nothing else: no email addresses, API keys/passwords, config
values (keywords, user intention, ...), bucket names, URLs or file paths.

That is enforced in two layers:
- call sites only pass safe values, and describe exceptions with
  describe_error(), which gives the exception type and a status/error code but
  never its message (messages can contain addresses, key fragments or config);
- RedactingFilter, on every root handler, scrubs anything that slips through
  (e-mail addresses, API keys, secret .env values) from every record, including
  third-party library logs, and reduces tracebacks to file/line/function only.
"""

import logging
import os
import re
import smtplib
import sqlite3
import traceback

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError

from pipeline.errors import StageError

REDACTED = "[REDACTED]"

# .env values that must never appear in a log line, whatever logged them
SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "APP_PASSWORD",
    "SENDER_EMAIL",
    "RECEIVER_EMAIL",
    "BUCKET_NAME",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)

# patterns for secrets whose exact value we may not know
SECRET_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"),  # e-mail addresses
    re.compile(
        r"\bsk-[A-Za-z0-9_*.-]{6,}"
    ),  # OpenAI-style keys, incl. masked "sk-...abcd"
    re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b"),  # AWS access key IDs
    re.compile(r"(?i)\b(bearer|authorization:?)\s+\S+"),  # auth headers
)

# Libraries that log request URLs or payloads at INFO/DEBUG (arxiv logs every
# query URL, which spells out the configured categories). Only their warnings
# and errors are kept, and those still pass through RedactingFilter.
THIRD_PARTY_LOGGERS = (
    "aiohttp",
    "arxiv",
    "asyncio",
    "boto3",
    "botocore",
    "edge_tts",
    "httpcore",
    "httpx",
    "logfire",
    "openai",
    "pydantic_ai",
    "s3transfer",
    "urllib3",
)


def http_status(exc):
    """Return the HTTP status carried by exc, or None if it has none."""
    # requests.HTTPError: exc.response.status_code
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status
    # openai.APIStatusError and pydantic_ai ModelHTTPError: exc.status_code
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    # aiohttp.ClientResponseError, incl. the WSServerHandshakeError edge-tts raises
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    return None


def describe_error(exc):
    """Describe exc for a log line without its message.

    Gives the exception type plus, where available, a code that says what went
    wrong without identifying anyone: an HTTP status, AWS error code, SMTP reply
    code or pipeline stage, e.g. "ClientError (AccessDenied, HTTP 403)".
    """
    details = []

    # boto3's S3UploadFailedError wraps the ClientError that caused it
    aws_error = exc.__context__ if isinstance(exc, S3UploadFailedError) else exc
    if isinstance(exc, StageError):
        details.append(f"stage {exc.stage}")
    elif isinstance(aws_error, ClientError):
        response = aws_error.response
        code = response.get("Error", {}).get("Code")
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code:
            details.append(str(code))
        if status:
            details.append(f"HTTP {status}")
    elif isinstance(exc, smtplib.SMTPResponseException):
        details.append(f"SMTP {exc.smtp_code}")
    elif isinstance(exc, smtplib.SMTPRecipientsRefused):
        # the addresses are the dict keys: log only the codes
        codes = sorted({code for code, _ in exc.recipients.values()})
        details.append("SMTP " + ", ".join(str(c) for c in codes))
    elif isinstance(exc, sqlite3.Error):
        # SQLite messages name tables/columns of our own schema, not row data
        # ("database is locked", "no such table: papers")
        details.append(str(exc))
    else:
        status = http_status(exc)
        if status is not None:
            details.append(f"HTTP {status}")

    name = type(exc).__name__
    return f"{name} ({', '.join(details)})" if details else name


def safe_traceback(exc_info):
    """Format a traceback as file/line/function only, without exception messages."""
    _, exc, tb = exc_info
    frames = [
        f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
        for frame in traceback.extract_tb(tb)
    ]
    return "Traceback (most recent call last):\n" + "\n".join(
        frames + [describe_error(exc)]
    )


def redact(text):
    """Replace secret .env values and secret-looking substrings in text."""
    for name in SECRET_ENV_VARS:
        value = os.getenv(name)
        # skip empty/very short values, which would match all over the place
        if value and len(value) >= 4:
            text = text.replace(value, REDACTED)
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


class RedactingFilter(logging.Filter):  # pylint: disable=too-few-public-methods
    """Scrub secrets from every record and strip messages from tracebacks."""

    def filter(self, record):
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{safe_traceback(record.exc_info)}"
            record.exc_info = None
        record.exc_text = None
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        record.msg = redact(message)
        record.args = None
        return True


def configure_logging():
    """Set up a consistent log format/level across all entry points."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for name in THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    # handler-level, so it also covers records propagated from library loggers
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())
