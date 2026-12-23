"""Shared retry policy for calls to external services (arXiv PDFs, LLM, TTS, S3, SMTP).

Only errors that might succeed on a later attempt are retried (timeouts, dropped
connections, 5xx responses, throttling). Errors that will fail the same way every
time (bad credentials, missing files, 4xx responses, malformed requests, bugs) are
raised immediately so the pipeline doesn't spend ~15s per call retrying them.
"""

import logging
import smtplib

from botocore.exceptions import (
    ClientError,
    NoCredentialsError,
    NoRegionError,
    ParamValidationError,
    PartialCredentialsError,
)
from pydantic_ai.exceptions import ContentFilterError, UsageLimitExceeded, UserError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

logger = logging.getLogger(__name__)

# 4xx statuses that mean "try again later" rather than "this request is wrong":
# 408 Request Timeout, 425 Too Early, 429 Too Many Requests
RETRYABLE_4XX = {408, 425, 429}

# AWS error codes that are transient even though some come back with a 4xx status
# (e.g. S3's RequestTimeout is a 400)
RETRYABLE_AWS_CODES = {
    "RequestTimeout",
    "RequestTimeoutException",
    "Throttling",
    "ThrottlingException",
    "ThrottledException",
    "RequestThrottled",
    "RequestThrottledException",
    "TooManyRequestsException",
    "SlowDown",
    "PriorityRequestTimeout",
    "RequestLimitExceeded",
    "InternalError",
    "ServiceUnavailable",
}

# LLM-provider error codes returned with a 429 that will not clear by waiting
PERMANENT_LLM_ERROR_CODES = {"insufficient_quota", "billing_hard_limit_reached"}

# Errors that are permanent whatever service raised them
PERMANENT_ERROR_TYPES = (
    # local files: a missing cover image or MP3 won't appear on retry
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
    # bugs and bad input (also covers requests' InvalidURL/MissingSchema and
    # pydantic ValidationError, which subclass ValueError)
    TypeError,
    ValueError,
    AttributeError,
    KeyError,
    IndexError,
    NameError,
    NotImplementedError,
    AssertionError,
    # AWS misconfiguration
    NoCredentialsError,
    PartialCredentialsError,
    NoRegionError,
    ParamValidationError,
    # SMTP server doesn't support a command we need
    smtplib.SMTPNotSupportedError,
    # pydantic-ai: bad agent setup, run budget used up, prompt blocked by a content filter
    UserError,
    UsageLimitExceeded,
    ContentFilterError,
)


def _http_status(exc):
    """Return the HTTP status carried by exc, or None if it has none."""
    # requests.HTTPError: exc.response.status_code
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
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


def _llm_error_code(exc):
    """Return the provider's error code from an LLM HTTP error body, if any."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("error"), dict):
        body = body["error"]
    return body.get("code") or body.get("type")


def _is_retryable_aws_error(exc):
    code = exc.response.get("Error", {}).get("Code", "")
    if code in RETRYABLE_AWS_CODES:
        return True
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    # AccessDenied, NoSuchBucket, InvalidAccessKeyId, SignatureDoesNotMatch, ...
    if isinstance(status, int) and 400 <= status < 500:
        return False
    return True


def _is_retryable_smtp_error(exc):
    # SMTP reply codes: 4xx = temporary failure, 5xx = permanent failure
    # (e.g. 535 bad username/app password, 550 mailbox unavailable)
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        codes = [code for code, _ in exc.recipients.values()]
        return not codes or any(code < 500 for code in codes)
    if isinstance(exc, smtplib.SMTPResponseException):
        return not 500 <= exc.smtp_code < 600
    # SMTPServerDisconnected and plain SMTPException: worth another try
    return True


def is_retryable(exc):
    """Return True if exc might succeed on a later attempt."""
    if isinstance(exc, PERMANENT_ERROR_TYPES):
        return False

    # boto3's S3UploadFailedError wraps the ClientError that caused it
    if not isinstance(exc, ClientError) and isinstance(exc.__context__, ClientError):
        exc = exc.__context__

    if isinstance(exc, ClientError):
        return _is_retryable_aws_error(exc)

    if isinstance(exc, smtplib.SMTPException):
        return _is_retryable_smtp_error(exc)

    status = _http_status(exc)
    if status is not None:
        if status == 429 and _llm_error_code(exc) in PERMANENT_LLM_ERROR_CODES:
            return False  # out of credits looks like a rate limit, but waiting won't fix it
        # 404 PDF, 401/403 bad API key, 400 prompt too long, edge-tts 403, ...
        if 400 <= status < 500 and status not in RETRYABLE_4XX:
            return False

    # timeouts, connection errors, 5xx, throttling, flaky model output
    return True


# Up to 4 attempts in total, waiting ~2s, ~4s, ~8s (plus up to 1s jitter, capped
# at 60s) between them, for errors is_retryable() accepts. reraise=True
# re-raises the last attempt's own exception rather than tenacity's RetryError,
# so callers' existing except clauses still catch it. Works on both sync and
# async functions.
with_retry = retry(
    retry=retry_if_exception(is_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(multiplier=2, max=60),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
