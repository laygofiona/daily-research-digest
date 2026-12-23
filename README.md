# Daily research digest

A daily research digest pipeline. Give it the arXiv categories and keywords
you care about, and every day it will:

1. Fetch the latest papers from arXiv in your chosen categories.
2. Filter them down to the most relevant ones for your learning goals, using
   an LLM.
3. Summarize each paper and explain why it's relevant to you.
4. Generate and email you a newsletter with the day's picks.
5. Generate an AI-narrated podcast episode covering the same papers, upload
   it to S3, and publish it as an RSS feed you can subscribe to from
   Pocket Casts, Apple Podcasts, or any other podcast app.

The goal is to replace mindless scrolling with a focused, daily habit of
reading and listening to research in the fields you actually want to learn.

This is a single-tenant, self-hosted app. It is designed for one user running it on their own machine via Docker. User preferences are saved in a config.json file. 

## How It Works

```mermaid
flowchart TD
    Cron["Docker + supercronic<br/>(daily @ delivery_time)"] --> Main[pipeline.main]

    subgraph Fetch["Fetch & Filter"]
        Main --> Config["Load config.json<br/>Pydantic"]
        Config --> Fetch1["fetch_papers()<br/>arxiv API"]
        Fetch1 --> DB1[("SQLite")]
        DB1 --> Filter["filter_papers()<br/>Pydantic AI + OpenAI"]
        Filter --> DB2[("SQLite: papers, dailyRun")]
    end

    subgraph Gen["Summarize & Write"]
        DB2 --> PDF["_extract_pdf_text_from_url()<br/>pypdf"]
        PDF --> Summarize["summarize_papers()<br/>Pydantic AI + OpenAI"]
        Summarize --> News["generate_newsletter_content()<br/>Pydantic AI + OpenAI"]
        Summarize --> Script["generate_podcast_script()<br/>Pydantic AI + OpenAI"]
    end

    subgraph Letter["Newsletter"]
        News --> HTML["generate_newsletter_html()<br/>Jinja2"]
        HTML --> Email["email_newsletter()<br/>smtplib + Gmail"]
        Email --> Inbox(["Your Inbox"])
    end

    subgraph Cast["Podcast"]
        Script --> TTS["build_podcast_episode()<br/>edge-tts + mutagen"]
        TTS --> S3Up["upload_podcast_episode()<br/>boto3 / AWS S3"]
        S3Up --> RSS["regenerate_rss_feed()<br/>feedgen"]
        RSS --> RSSUp["upload_rss_to_s3()<br/>boto3 / AWS S3"]
        RSSUp --> Feed(["Pocket Casts / Apple Podcasts"])
    end
```

**Tech stack:**

| Layer | Technology |
|---|---|
| Paper source | [arxiv](https://pypi.org/project/arxiv/) (arXiv API client) |
| Data validation / models | [Pydantic](https://docs.pydantic.dev/) |
| LLM orchestration | [Pydantic AI](https://ai.pydantic.dev/) + OpenAI (`gpt-5-nano`) |
| PDF parsing | [pypdf](https://pypi.org/project/pypdf/) |
| Storage | SQLite |
| Newsletter templating | [Jinja2](https://jinja.palletsprojects.com/) |
| Email delivery | `smtplib` + Gmail (app password) |
| Text-to-speech | [edge-tts](https://pypi.org/project/edge-tts/) |
| Audio tagging | [mutagen](https://mutagen.readthedocs.io/) |
| Podcast hosting | [boto3](https://boto3.amazonaws.com/) + AWS S3 |
| RSS feed generation | [feedgen](https://feedgen.kiesow.be/) |
| Scheduling / deployment | Docker + [supercronic](https://github.com/aptible/supercronic) |

## Requirements

- Python 3.12+ (or Docker)
- An OpenAI API key
- A Gmail account with an [app password](https://myaccount.google.com/apppasswords) (used to send the newsletter)
- An AWS account with an S3 bucket (used to host the podcast audio and RSS feed)

## Setup

### 1. Install dependencies

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml`,
locked in `uv.lock`). Install uv, then:

```bash
uv sync
```

This creates `.venv` with Python 3.12 and installs the locked runtime and dev
dependencies (pytest, ruff). To add or upgrade a dependency, use `uv add <package>`
or `uv lock --upgrade-package <package>` and commit the updated `uv.lock`.

### 2. Create `config.json`

Create a `config.json` file in the project root:

```json
{
  "arxiv_categories": [
    "cs.AI",
    "..."
  ],
  "keywords": [
    "..."
  ],
  "email": "<your email>",
  "delivery_time": "07:00",
  "timezone": "America/Toronto",
  "papers_per_digest": 6,
  "max_papers_fetched_per_category": 30,
  "llm_model": "gpt-5-nano",
  "llm_provider": "openai",
  "user_intention": "...",
  "tone": "..."
}
```

| Field | Description |
|---|---|
| `arxiv_categories` | arXiv category codes to pull papers from (e.g. `cs.AI`, `cs.AR`) |
| `keywords` | Keywords used to filter papers for relevance |
| `email` | Your email address |
| `delivery_time` | Time of day the pipeline runs in Docker (`HH:MM`, 24-hour, in the container's `TZ`). Restart the container after changing it |
| `timezone` | Timezone for `delivery_time`, e.g. `America/Toronto` |
| `papers_per_digest` | Max number of papers included in each day's digest |
| `max_papers_fetched_per_category` | Max papers fetched per category before filtering |
| `llm_model` | *(Optional)* Model used for filtering, summarizing, and writing content. Falls back to `DEFAULT_LLM_MODEL` in `.env` |
| `llm_provider` | *(Optional)* LLM provider (currently `openai`). Falls back to `DEFAULT_LLM_PROVIDER` in `.env` |
| `user_intention` | What you're trying to learn or achieve — guides paper selection and summaries |
| `tone` | Tone/style used for the newsletter and podcast script |

### 3. Create `.env`

Create a `.env` file in the project root with:

```
OPENAI_API_KEY=
SENDER_EMAIL=
RECEIVER_EMAIL=
APP_PASSWORD=
BUCKET_NAME=
AWS_REGION=ca-central-1
TZ=America/Toronto
DEFAULT_LLM_MODEL=gpt-5-nano
DEFAULT_LLM_PROVIDER=openai
```

| Key | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `SENDER_EMAIL` | Gmail address the newsletter is sent from |
| `RECEIVER_EMAIL` | Address the newsletter is sent to |
| `APP_PASSWORD` | Gmail [app password](https://myaccount.google.com/apppasswords) for `SENDER_EMAIL` (not your regular Gmail password) |
| `BUCKET_NAME` | Name of the S3 bucket used to host podcast audio and the RSS feed |
| `AWS_REGION` | **Required.** AWS region the S3 bucket lives in, e.g. `ca-central-1`. Used for S3 calls and the public episode/feed URLs |
| `TZ` | Timezone the Docker container runs in, e.g. `America/Toronto` — controls when the daily cron job fires. Overrides the default set in the `Dockerfile` |
| `DEFAULT_LLM_MODEL` | Fallback model used when `llm_model` isn't set in `config.json` (e.g. `gpt-5-nano`) |
| `DEFAULT_LLM_PROVIDER` | Fallback provider used when `llm_provider` isn't set in `config.json` (e.g. `openai`) |

`AWS_REGION` must be set in `.env`; the pipeline has no default region.
Without it the podcast isn't published (the newsletter is still sent and the
run is recorded as `partial` with `podcast: AWS_REGION is not set`), and
`scripts/setup_bucket.py` refuses to run. Use the region your bucket is in; if
you're updating an existing setup, add `AWS_REGION=<your bucket's region>` to
your `.env` before the next run.

The LLM is chosen as follows: if both `llm_provider` and `llm_model` are set in
`config.json`, those are used; otherwise the pipeline falls back to
`DEFAULT_LLM_PROVIDER` and `DEFAULT_LLM_MODEL` from `.env`.

### 4. Configure AWS credentials

Create `.aws/config`:

```
[default]
region=<your aws region>
```

Create `.aws/credentials`:

```
[default]
aws_access_key_id=<your aws access key id>
aws_secret_access_key=<your aws secret access key>
```

Keep `region` here the same as `AWS_REGION` in `.env`.

### 5. Create the S3 bucket (once)

Run this once by hand, before the first pipeline run:

```bash
uv run python scripts/setup_bucket.py
# or, with Docker:
docker compose run --rm script python scripts/setup_bucket.py
```

It creates the `BUCKET_NAME` bucket in `AWS_REGION` if it doesn't exist and
applies a public-read policy so podcast apps can fetch the episodes and RSS
feed. It's safe to re-run. The daily pipeline doesn't create or reconfigure
the bucket: it only uploads to it, so its AWS credentials just need
`s3:PutObject` on the bucket. Running the setup script needs permission to
create the bucket and change its public access block and bucket policy.

## Running

### Locally

```bash
uv run python -m pipeline.main
```

### With Docker

```bash
docker compose build && docker compose up -d
```

This builds the image, installs dependencies, and runs the pipeline daily
via cron ([supercronic](https://github.com/aptible/supercronic)) inside the
container. On startup the container generates its crontab from
`delivery_time` in `config.json` (see `pipeline/schedule.py`), so the job
fires at that time each day, in the timezone set by `TZ` in your `.env`
(falls back to `America/Toronto` from the `Dockerfile` if unset).

The crontab is only generated at startup, so after changing `delivery_time`
restart the container to pick up the new time:

```bash
docker compose restart
```

## Listening to your podcast

Once the pipeline has run at least once, it publishes an RSS feed to your S3
bucket at:

```
https://<BUCKET_NAME>.s3.<AWS_REGION>.amazonaws.com/rss/feed.xml
```

Add that URL to Pocket Casts, Apple Podcasts, or any podcast app that
supports subscribing via a custom RSS URL, and new episodes will show up
automatically each day.

## Tests

```bash
uv run pytest tests/
```

The test suite checks connectivity to arXiv, your OpenAI key, and your S3
bucket, plus validates your `config.json` and `.env` are populated
correctly (including `DEFAULT_LLM_MODEL` and `DEFAULT_LLM_PROVIDER`). Some tests hit live services and require valid credentials to
pass.

## Contributing

Contributions are welcome!

1. Fork the repo and create a branch off `main` for your change. Create a feature/<your brannch name> branch.
2. Set up your own `config.json`, `.env`, and AWS credentials as described
   above so you can run the pipeline locally.
3. Make your changes, keeping functions small and consistent with the
   existing style (see `pipeline/` and `llm/agents.py`).
4. Run the test suite (`uv run pytest tests/`) and confirm nothing regresses.
5. Open a pull request with a clear description of what changed and why.

For bugs or feature ideas, please open an issue first so it can be discussed
before you invest time in a PR.
