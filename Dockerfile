# build an image with Python 3.12 Alpine
FROM python:3.12-alpine

# install supercronic & tzdata (for timezone support)
RUN apk add --no-cache supercronic tzdata

# set local timezone (Adjust to your local timezone, e.g., America/Toronto, America/New_York)
ENV TZ=America/Toronto

# pydantic-ai: skip the startup banner (log noise on every run) and the daily
# online check for new versions (an extra network call from the scheduled job)
ENV PYDANTIC_AI_NO_BANNER=1 \
    PYDANTIC_AI_NO_VERSION_CHECK=1

# set working directory
WORKDIR /code

# install uv (pinned to the version that wrote uv.lock)
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

# Install into /opt/venv, not /code/.venv: compose.yaml bind-mounts the project
# over /code, which would hide a venv created there. Use the image's own Python.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
ENV PATH="/opt/venv/bin:$PATH"

# install the locked runtime dependencies (no pytest/ruff); --locked fails the
# build if uv.lock is out of date with pyproject.toml
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-cache

# copy source code
COPY . .

EXPOSE 8000

# Generate the crontab from delivery_time in config.json, then run supercronic on it
# Written to /tmp because /code is bind-mounted from the host in compose.yaml
# CMD ["sh", "-c", "python -m pipeline.schedule /tmp/crontab && exec supercronic /tmp/crontab"]
# uncomment the following line to run the pipeline directly instead of using supercronic
CMD ["python", "-m", "pipeline.main"]