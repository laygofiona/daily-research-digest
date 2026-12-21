# build an image with Python 3.12 Alpine
FROM python:3.12-alpine

# install supercronic & tzdata (for timezone support)
RUN apk add --no-cache supercronic tzdata

# set local timezone (Adjust to your local timezone, e.g., America/Toronto, America/New_York)
ENV TZ=America/Toronto

# set working directory
WORKDIR /code

# copy dependencies and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy source code
COPY . .

EXPOSE 8000

# Generate the crontab from delivery_time in config.json, then run supercronic on it
# Written to /tmp because /code is bind-mounted from the host in compose.yaml
CMD ["sh", "-c", "python -m pipeline.schedule /tmp/crontab && exec supercronic /tmp/crontab"]
# uncomment the following line to run the pipeline directly instead of using supercronic
# CMD ["python", "-m", "pipeline.main"]