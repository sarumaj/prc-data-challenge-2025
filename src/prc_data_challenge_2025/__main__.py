"""The main module for the PRC Data Challenge 2025 MinIO client.
Provides command-line interface for downloading and uploading data to/from a MinIO bucket.
"""

# pyright: basic
import argparse
import hashlib
import json
import os
import sys
from io import StringIO
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import dotenv
from minio import Minio
from tqdm import tqdm

if __name__ == "__main__":
    (
        lambda path: dotenv.load_dotenv(
            stream=(
                StringIO(
                    "\n".join(
                        line
                        for line in (
                            (
                                f"MINIO_ENDPOINT={urlparse(v).hostname}"
                                if k == "url"
                                else (
                                    f"MINIO_ACCESS_KEY={v}"
                                    if k == "accessKey"
                                    else ("MINIO_SECRET_KEY={v}" if k == "secretKey" else None)
                                )
                            )
                            for d in (json.loads(path.read_text()),)
                            for k, v in d.items()
                            if isinstance(d, dict)
                        )
                        if line
                    )
                    + "\n"
                )
                if path is not None
                else None
            )
        )
    )(
        next(
            filter(
                lambda p: p.exists(),
                (
                    Path("credentials.json"),
                    Path.home() / "credentials.json",
                    Path.home() / ".config" / "credentials.json",
                ),
            ),
            None,
        )
    )


def parse_args() -> argparse.Namespace:
    common_parser = argparse.ArgumentParser(
        description="MinIO client for downloading and uploading data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    common_parser.add_argument(
        "--endpoint",
        type=str,
        default=os.environ.get("MINIO_ENDPOINT", "s3.opensky-network.org"),
        help="MinIO endpoint",
    )
    common_parser.add_argument(
        "--access-key", type=str, default=os.environ.get("MINIO_ACCESS_KEY"), help="MinIO access key"
    )
    common_parser.add_argument(
        "--secret-key", type=str, default=os.environ.get("MINIO_SECRET_KEY"), help="MinIO secret key"
    )
    common_parser.add_argument(
        "--insecure", action="store_true", help="Use insecure HTTP (no TLS) to connect to the endpoint"
    )

    subparsers = common_parser.add_subparsers(dest="command", required=True, metavar="command")

    downloader = subparsers.add_parser("download", help="Download data from MinIO bucket")
    downloader.add_argument("--bucket", type=str, default="prc-2025-datasets", help="Name of the MinIO bucket")
    downloader.add_argument(
        "--download-path",
        type=Path,
        default=Path("data"),
        help="Path to download the data into",
    )

    uploader = subparsers.add_parser("upload", help="Upload data to MinIO bucket")
    uploader.add_argument("--bucket", type=str, default="prc-2025-zestful-volcano", help="Name of the MinIO bucket")
    uploader.add_argument(
        "--upload-path",
        type=Path,
        default=Path("submissions"),
        help="Path to upload the data from",
    )
    uploader.add_argument(
        "--glob-pattern", type=str, default="zestful-volcano-v*.parquet", help="Glob pattern to match files for upload"
    )

    args = common_parser.parse_args()
    print(f"Arguments: {args}")
    return args


class Client:
    def __init__(self, endpoint: str, access_key: Optional[str], secret_key: Optional[str], secure: bool):
        """MinIO client wrapper

        Args:
            endpoint (str): MinIO endpoint
            access_key (Optional[str]): MinIO access key
            secret_key (Optional[str]): MinIO secret key
            secure (bool): Use secure connection (TLS)
        """
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    def download(self, download_path: Path, bucket_name: str):
        """Download data from MinIO bucket

        Args:
            download_path (Path): Path to download the data into
            bucket_name (str): Name of the MinIO bucket
        """

        downloaded, failed, skipped = 0, 0, 0
        objects = list(self.client.list_objects(bucket_name=bucket_name, recursive=True))
        print(f'Found {len(objects)} objects in bucket "{bucket_name}"')

        progressbar = tqdm(objects, total=len(objects), desc="Downloading files")
        for obj in progressbar:
            if obj.object_name is None:
                continue

            progressbar.set_description(f'Downloading file: "{obj.object_name}"')
            dest = download_path / obj.object_name
            if dest.exists():
                algo, checksum = None, None
                if obj.etag is not None:
                    algo, checksum = "md5", obj.etag.strip('"')

                sha256 = (obj.metadata.get("sha256") or obj.metadata.get("x-amz-meta-sha256")) if obj.metadata else None
                if sha256 is not None:
                    algo, checksum = "sha256", sha256

                if algo and checksum:
                    h = hashlib.new(algo)
                    with open(dest, "rb") as f:
                        for chunk in iter(lambda: f.read(8192), b""):
                            h.update(chunk)

                    if h.hexdigest() == checksum:
                        skipped += 1
                        continue

            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.client.fget_object(
                    bucket_name=obj.bucket_name,
                    object_name=obj.object_name,
                    file_path=str(dest.absolute()),
                )
                downloaded += 1

            except Exception as e:
                print(f"Failed to download {obj.object_name}: {e}")
                failed += 1

        print(f"Finished. Downloaded={downloaded:,d}, failed={failed:,d}, skipped={skipped:,d}.")

    def upload(self, upload_path: Path, bucket_name: str, glob_pattern: str):
        """Upload data to MinIO bucket

        Args:
            upload_path (Path): Path to upload the data from
            bucket_name (str): Name of the MinIO bucket
            glob_pattern (str): Glob pattern to match files for upload
        """
        files = list(upload_path.rglob(glob_pattern))
        print(f'Found {len(files)} files matching pattern "{glob_pattern}" in "{upload_path}"')

        uploaded, failed = 0, 0
        progressbar = tqdm(files, total=len(files), desc="Uploading files")
        for file_path in progressbar:
            if not file_path.is_file():
                continue

            progressbar.set_description(f'Uploading file: "{file_path.relative_to(upload_path)}"')

            try:
                self.client.fput_object(
                    bucket_name=bucket_name,
                    object_name=file_path.name,
                    file_path=str(file_path.resolve()),
                )
                uploaded += 1

            except Exception as e:
                print(f"Failed to upload {file_path}: {e}")
                failed += 1

        print(f"Upload complete. Uploaded={uploaded:,d}, failed={failed:,d}.")


def execute_minio_client():
    args = parse_args()

    if args.command is None:
        print("No command specified. Use --help for more information.")
        sys.exit(1)

    if args.access_key is None or args.secret_key is None:
        print("MINIO access/secret key not provided; attempting anonymous access")

    try:
        client = Client(
            args.endpoint,
            access_key=args.access_key,
            secret_key=args.secret_key,
            secure=not args.insecure,
        )
    except Exception as e:
        print(f"Failed to create MinIO client: {e}")
        sys.exit(2)

    if args.command == "download":
        download_root: Path = args.download_path
        client.download(download_path=download_root, bucket_name=args.bucket)

    elif args.command == "upload":
        upload_root: Path = args.upload_path
        client.upload(upload_path=upload_root, bucket_name=args.bucket, glob_pattern=args.glob_pattern)

    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)
