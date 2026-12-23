"""Generate the supercronic crontab from delivery_time in config.json.

Run at container start (see Dockerfile) so the daily job fires at the
configured delivery_time:

    python -m pipeline.schedule /tmp/crontab
"""

import datetime
import json
import sys

from pipeline.models import Preferences

CONFIG_PATH = "config.json"
DEFAULT_CRONTAB_PATH = "/tmp/crontab"
# redirect the pipeline's output to the container's stdout so it shows in Docker logs
PIPELINE_COMMAND = "python -m pipeline.main >> /proc/1/fd/1 2>&1"


def build_crontab(delivery_time: datetime.time) -> str:
    """Return a crontab that runs the pipeline every day at delivery_time."""
    return (
        f"# Generated from delivery_time in config.json; do not edit by hand.\n"
        f"{delivery_time.minute} {delivery_time.hour} * * * {PIPELINE_COMMAND}\n"
    )


def write_crontab(config_path: str, crontab_path: str) -> datetime.time:
    """Read delivery_time from config_path, write the crontab and return the time."""
    with open(config_path, "r", encoding="utf-8") as f:
        preferences = Preferences(**json.load(f))

    with open(crontab_path, "w", encoding="utf-8") as f:
        f.write(build_crontab(preferences.delivery_time))
    return preferences.delivery_time


if __name__ == "__main__":
    output_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CRONTAB_PATH
    write_crontab(CONFIG_PATH, output_path)
    # delivery_time and paths are config: keep them out of the container logs
    print("Scheduled daily pipeline run.")
