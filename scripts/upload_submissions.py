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
parser.add_argument("--bucket", type=str, default="prc-2025-zestful-volcano", help="Name of the MinIO bucket")
parser.add_argument(
    "--upload-path",
    type=Path,
    default=Path("submissions"),
    help="Path to upload the data from",
)
parser.add_argument(
    "--glob-pattern", type=str, default="submission-v*.parquet", help="Glob pattern to match files for upload"
)
parser.add_argument("--access-key", type=str, default=os.environ.get("MINIO_ACCESS_KEY"), help="MinIO access key")
parser.add_argument("--secret-key", type=str, default=os.environ.get("MINIO_SECRET_KEY"), help="MinIO secret key")
parser.add_argument("--insecure", action="store_true", help="Use insecure HTTP (no TLS) to connect to the endpoint")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

upload_root: Path = Path(args.download_path)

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

files = list(upload_root.rglob(args.glob_pattern))
logger.info(f"Found {len(files)} files matching pattern '{args.glob_pattern}' in '{upload_root}'")

uploaded = 0
failed = 0
for file_path in files:
    if not file_path.is_file():
        logger.warning("Skipping non-file: %s", file_path)
        continue

    object_name = file_path.relative_to(upload_root).as_posix()
    try:
        client.fput_object(bucket_name=args.bucket, object_name=object_name, file_path=str(file_path))
        logger.info("Uploaded %s -> %s/%s", file_path, args.bucket, object_name)
        uploaded += 1
    except Exception:
        logger.exception("Failed to upload %s", file_path)
        failed += 1

logger.info("Upload complete: %d uploaded, %d failed", uploaded, failed)
