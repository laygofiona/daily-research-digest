"""One-time setup: create the podcast S3 bucket and make its objects public-read.

Run once by hand from the project root (not part of the daily pipeline):

    python scripts/setup_bucket.py

or, with Docker:

    docker compose run --rm script python scripts/setup_bucket.py

Reads BUCKET_NAME and AWS_REGION from the environment / .env. Safe to re-run:
an existing bucket you own is left in place and its public-read settings are
reapplied.
"""

import json
import os
import sys

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv


def _bucket_exists(s3, bucket_name):
    """Return True if the bucket exists and we can access it, False if it doesn't exist."""
    try:
        s3.head_bucket(Bucket=bucket_name)
        return True
    except ClientError as e:
        error_code = e.response["Error"]["Code"]
        if error_code in ("404", "NoSuchBucket"):
            return False
        if error_code in ("403", "AccessDenied"):
            sys.exit(
                f"Bucket '{bucket_name}' exists but these credentials can't access it "
                "(it may belong to another AWS account; bucket names are global)."
            )
        raise


def _create_bucket(s3, bucket_name, region):
    try:
        if region == "us-east-1":
            # us-east-1 is the default and rejects an explicit LocationConstraint
            s3.create_bucket(Bucket=bucket_name)
        else:
            s3.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Created bucket {bucket_name} in {region}.")
    except ClientError as e:
        if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
            raise
        print(f"Bucket {bucket_name} already exists.")


def _make_public_read(s3, bucket_name):
    # allow public bucket policies (S3 blocks them by default on new buckets)
    s3.put_public_access_block(
        Bucket=bucket_name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": False,
            "IgnorePublicAcls": False,
            "BlockPublicPolicy": False,
            "RestrictPublicBuckets": False,
        },
    )

    # grant anyone READ/download access to every object, so podcast apps can
    # fetch the MP3s, RSS feed, cover image and website page
    public_read_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "PublicReadGetObject",
                "Effect": "Allow",
                "Principal": "*",
                "Action": "s3:GetObject",
                "Resource": [
                    f"arn:aws:s3:::{bucket_name}/podcasts/*",
                    f"arn:aws:s3:::{bucket_name}/podcast/*",
                    f"arn:aws:s3:::{bucket_name}/rss/*",
                ],
            }
        ],
    }
    s3.put_bucket_policy(Bucket=bucket_name, Policy=json.dumps(public_read_policy))
    print(f"Applied public-read policy to {bucket_name}.")


def setup_bucket(bucket_name, region):
    """Create bucket_name in region if needed, then make its objects public-read."""
    s3 = boto3.client("s3", region_name=region)
    if _bucket_exists(s3, bucket_name):
        print(f"Bucket {bucket_name} already exists.")
    else:
        _create_bucket(s3, bucket_name, region)
    _make_public_read(s3, bucket_name)


def main():
    """Read BUCKET_NAME/AWS_REGION and set up the bucket, exiting non-zero on failure."""
    load_dotenv()
    bucket_name = os.getenv("BUCKET_NAME")
    region = os.getenv("AWS_REGION")
    missing = [
        name
        for name, value in (("BUCKET_NAME", bucket_name), ("AWS_REGION", region))
        if not value
    ]
    if missing:
        sys.exit(f"Set {' and '.join(missing)} in .env or the environment first.")

    try:
        setup_bucket(bucket_name, region)
    except (ClientError, BotoCoreError) as e:
        sys.exit(f"Bucket setup failed: {e}")

    print(
        f"Done. Objects will be served from "
        f"https://{bucket_name}.s3.{region}.amazonaws.com/<key>"
    )


if __name__ == "__main__":
    main()
