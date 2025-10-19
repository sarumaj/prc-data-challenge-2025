"""Module for the PRC Data Challenge 2025 MinIO client.
Provides command-line interface for downloading and uploading data to/from a MinIO bucket.
"""

# pyright: basic
import argparse
import hashlib
import json
import mmap
import os
from functools import partial
from io import StringIO
from pathlib import Path
from typing import List, Tuple
from urllib.parse import urlparse

import dotenv
from minio import Minio
from minio.datatypes import Object
from tqdm import tqdm


class BucketObject(Object):
    """A MinIO Object that supports checksum retrieval"""

    @classmethod
    def cast(cls, obj: Object) -> "BucketObject":
        """Create a BucketObject from a MinIO Object"""
        obj_ = cls.__new__(cls)
        obj_.__dict__.update(obj.__dict__)
        return obj_

    @property
    def checksum(self) -> Tuple[str, str] | Tuple[None, None]:
        """Get the checksum algorithm and value for the object, if available"""
        if self.etag is not None:
            return "md5", self.etag.strip('"')

        sha256 = (self.metadata.get("sha256") or self.metadata.get("x-amz-meta-sha256")) if self.metadata else None
        if sha256 is not None:
            return "sha256", sha256

        return None, None


class MinioClient(Minio):
    """MinIO client wrapper"""

    def __init__(self, argv: List[str] | None = None):
        """MinIO client wrapper"""
        self._load_env_file()
        self._parse_args(argv)

        if self.args.access_key is None or self.args.secret_key is None:
            print("MINIO access/secret key not provided; attempting anonymous access")

        super().__init__(
            self.args.endpoint,
            access_key=self.args.access_key,
            secret_key=self.args.secret_key,
            secure=not self.args.insecure,
        )

    def _compare_checksums(self, file_path: Path, object_: BucketObject) -> bool:
        """Compare local file checksum with MinIO object checksum

        Args:
            file_path (Path): Path to the local file
            object_ (Object): MinIO object metadata

        Returns:
            bool: True if checksums match, False otherwise
        """
        if not file_path.exists() or not file_path.is_file():
            return False

        file_size = file_path.stat().st_size
        if file_size != object_.size:
            return False

        algo, checksum = object_.checksum
        if not algo or not checksum:
            return False

        KB = 1024
        MB = KB * 1024

        h = hashlib.new(algo)
        try:
            if file_size > 50 * MB:
                with open(file_path, "rb") as f:
                    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m_mapped_file:
                        for chunk in iter(lambda: m_mapped_file.read(MB), b""):
                            h.update(chunk)
            else:
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(MB), b""):
                        h.update(chunk)
        except (OSError, ValueError):
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(MB), b""):
                    h.update(chunk)

        return h.hexdigest() == checksum

    def _download(self):
        """Download data from MinIO bucket"""

        try:
            objects = list(self.list_objects(bucket_name=self.args.bucket_name, recursive=True))
        except Exception as e:
            print(f"Failed to list objects in bucket '{self.args.bucket_name}': {e}")
            return

        print(f'Found {len(objects)} objects in bucket "{self.args.bucket_name}"')

        downloaded, failed, skipped = 0, 0, 0
        progressbar = tqdm(objects, total=len(objects), desc="Downloading files")
        for obj in progressbar:
            if obj.object_name is None or obj.is_dir:
                continue

            progressbar.set_description(f'Downloading file: "{obj.object_name}"')
            dest = Path(self.args.download_path) / obj.object_name
            if self._compare_checksums(dest, BucketObject.cast(obj)):
                skipped += 1
                continue

            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.fget_object(
                    bucket_name=obj.bucket_name,
                    object_name=obj.object_name,
                    file_path=str(dest.absolute()),
                )
                downloaded += 1

            except Exception as e:
                print(f"Failed to download {obj.object_name}: {e}")
                failed += 1

        print(
            f"Finished. Downloaded={downloaded:,d}, failed={failed:,d}, skipped={skipped:,d}. "
            f"Directory: {self.args.download_path.resolve().relative_to(Path.cwd())}"
        )

    def _upload(self):
        """Upload data to MinIO bucket"""
        files = list(Path(self.args.upload_path).rglob(self.args.glob_pattern))
        print(f'Found {len(files)} files matching pattern "{self.args.glob_pattern}" in "{self.args.upload_path}"')

        try:
            object_lookup = {
                o.object_name: BucketObject.cast(o)
                for o in self.list_objects(bucket_name=self.args.bucket_name)
                if o.object_name and not o.is_dir
            }
        except Exception as e:
            print(f"Failed to list objects in bucket '{self.args.bucket_name}': {e}")
            return

        uploaded, failed, skipped = 0, 0, 0
        progressbar = tqdm(files, total=len(files), desc="Uploading files")
        for file_path in progressbar:
            if not file_path.is_file():
                continue

            if file_path.name in object_lookup and self._compare_checksums(file_path, object_lookup[file_path.name]):
                skipped += 1
                continue

            try:
                self.fput_object(
                    bucket_name=self.args.bucket_name,
                    object_name=file_path.name,
                    file_path=str(file_path.resolve()),
                )
                uploaded += 1

            except Exception as e:
                print(f"Failed to upload {file_path}: {e}")
                failed += 1

        print(
            f"Upload complete. Uploaded={uploaded:,d}, failed={failed:,d}, skipped={skipped:,d}. "
            f"Directory: {self.args.upload_path.resolve().relative_to(Path.cwd())}"
        )

    def _load_env_file(self):
        """Load environment variables from a .env file or credentials.json file"""
        result = dotenv.find_dotenv("credentials.json", usecwd=True)
        if not result:
            dotenv.load_dotenv()
            return

        credentials = json.loads(Path(result).read_text())
        if not isinstance(credentials, dict):
            dotenv.load_dotenv()
            return

        lines: List[str] = []
        if "url" in credentials:
            lines.append(f"MINIO_ENDPOINT={urlparse(credentials['url']).hostname}")
        if "accessKey" in credentials:
            lines.append(f"MINIO_ACCESS_KEY={credentials['accessKey']}")
        if "secretKey" in credentials:
            lines.append(f"MINIO_SECRET_KEY={credentials['secretKey']}")

        dotenv.load_dotenv(stream=StringIO("\n".join(lines) + "\n"))

    def _parse_args(self, argv: List[str] | None = None):
        """Parse command-line arguments

        Returns:
            argparse.Namespace: Parsed arguments
        """
        # Create a small parent parser that only contains the global options. We set
        # add_help=False so argparse doesn't add the -h/--help in the parent (the
        # main parser will provide help). This lets us reuse just the global
        # options for each subparser without copying the subparsers themselves.
        parent_parser = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parent_group = parent_parser.add_argument_group("global options")
        parent_group.add_argument(
            "--endpoint",
            type=str,
            default=None,
            help="MinIO endpoint",
        )
        parent_group.add_argument("--access-key", type=str, default=None, help="MinIO access key")
        parent_group.add_argument("--secret-key", type=str, default=None, help="MinIO secret key")
        parent_group.add_argument(
            "--insecure", action="store_true", help="Use insecure HTTP (no TLS) to connect to the endpoint"
        )

        # Main parser: include the parent so global options are available at the
        # top level (e.g. `prc-mc --endpoint ... download`). The subparsers will
        # also include the same parent so the options are available after the
        # subcommand (e.g. `prc-mc download --endpoint ...`).
        common_parser = argparse.ArgumentParser(
            prog="prc-mc",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
            add_help=True,
            description="MinIO client for downloading and uploading data",
            parents=[parent_parser],
        )

        subparsers = common_parser.add_subparsers(dest="command", required=True, help="Sub-command to run")

        def propagate(parser: argparse.ArgumentParser, args: argparse.Namespace):
            """Apply parsed arguments from subparser to the main args namespace"""
            new_args, _ = parser.parse_known_args()
            for key, value in vars(new_args).items():
                if getattr(args, key, None) is None and value is not None:
                    setattr(args, key, value)

        downloader = subparsers.add_parser(
            "download",
            aliases=["dl", "get", "fetch"],
            help="Download data from MinIO bucket",
            conflict_handler="resolve",
            parents=[parent_parser],
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        downloader.add_argument(
            "--download-path",
            type=Path,
            default=Path("data"),
            help="Path to download the data into",
        )
        downloader.add_argument("--bucket-name", type=str, default="prc-2025-datasets", help="Name of the MinIO bucket")
        downloader.set_defaults(
            func=self._download,
            propagate=partial(propagate, downloader),
        )

        uploader = subparsers.add_parser(
            "upload",
            aliases=["up", "put", "send"],
            help="Upload data to MinIO bucket",
            conflict_handler="resolve",
            parents=[parent_parser],
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        uploader.add_argument(
            "--upload-path",
            type=Path,
            default=Path("submissions"),
            help="Path to upload the data from",
        )
        uploader.add_argument(
            "--glob-pattern",
            type=str,
            default="zestful-volcano_v*.parquet",
            help="Glob pattern to match files for upload",
        )
        uploader.add_argument(
            "--bucket-name", type=str, default="prc-2025-zestful-volcano", help="Name of the MinIO bucket"
        )
        uploader.set_defaults(
            func=self._upload,
            propagate=partial(propagate, uploader),
        )

        self.args = common_parser.parse_args(argv)

        # propagate global arguments from subparser to main args
        if "command" in vars(self.args):
            self.args.propagate(self.args)

        # Apply environment variable fallbacks if command-line arguments weren't provided
        if self.args.endpoint is None:
            self.args.endpoint = os.environ.get("MINIO_ENDPOINT", "s3.opensky-network.org")
        if self.args.access_key is None:
            self.args.access_key = os.environ.get("MINIO_ACCESS_KEY")
        if self.args.secret_key is None:
            self.args.secret_key = os.environ.get("MINIO_SECRET_KEY")

    def execute(self):
        """Execute the client based on parsed arguments"""
        self.args.func()


def execute_minio_client(argv: List[str] | None = None):
    """Execute the MinIO client"""
    client = MinioClient(argv)
    client.execute()
