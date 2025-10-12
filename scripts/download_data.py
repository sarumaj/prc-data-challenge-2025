import argparse
import logging
import os
import sys
from pathlib import Path

import dotenv
from minio import Minio

dotenv.load_dotenv()

parser = argparse.ArgumentParser(description="Download data from MinIO bucket")
parser.add_argument(
    "--endpoint",
    type=str,
    default=os.environ.get("MINIO_ENDPOINT", "s3-console.opensky-network.org"),
    help="MinIO endpoint",
)
parser.add_argument("--bucket", type=str, default="prc-2025-datasets", help="Name of the MinIO bucket")
parser.add_argument(
    "--download-path",
    type=Path,
    default=Path("data"),
    help="Path to download the data into",
)
parser.add_argument("--access-key", type=str, default=os.environ.get("MINIO_ACCESS_KEY"), help="MinIO access key")
parser.add_argument("--secret-key", type=str, default=os.environ.get("MINIO_SECRET_KEY"), help="MinIO secret key")
parser.add_argument("--insecure", action="store_true", help="Use insecure HTTP (no TLS) to connect to the endpoint")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

download_root: Path = Path(args.download_path)

if args.access_key is None or args.secret_key is None:
    logger.warning("MINIO access/secret key not provided; attempting anonymous access")

try:
    client = Minio(
        args.endpoint,
        access_key=args.access_key,
        secret_key=args.secret_key,
        secure=not args.insecure,
    )
except Exception:
    logger.exception("Failed to create MinIO client")
    sys.exit(2)

downloaded = 0
failed = 0
objects = client.list_objects(bucket_name=args.bucket, recursive=True)
for obj in objects:
    if obj.object_name is None:
        continue

    dest = download_root / obj.object_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # fget_object writes directly to disk and returns None on success
        client.fget_object(bucket_name=args.bucket, object_name=obj.object_name, file_path=str(dest))
        logger.info("Downloaded %s -> %s", obj.object_name, dest)
        downloaded += 1
    except Exception:
        logger.exception("Failed to download %s", obj.object_name)
        failed += 1

logger.info("Finished. downloaded=%d failed=%d", downloaded, failed)
