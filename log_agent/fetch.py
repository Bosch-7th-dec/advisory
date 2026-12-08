"""Download the full Loghub BGL and HDFS_v1 archives from Zenodo, verify, extract.

Run:  python -I log_agent/fetch.py   (from a directory outside dataset/)
Archives are untrusted data: nothing in them is executed or imported.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "full"
BASE = "https://zenodo.org/records/8196385/files/"
FILES = {  # folder: (file, size in bytes, md5) as listed by the Zenodo record
    "bgl": ("BGL.zip", 57489019, "4452953c470f2d95fcb32d5f6e733f7a"),
    "hdfs": ("HDFS_v1.zip", 186645559, "76a24b4d9a6164d543fb275f89773260"),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for folder, (name, size, digest) in FILES.items():
        out = ROOT / folder
        out.mkdir(parents=True, exist_ok=True)
        archive = out / name
        if not (archive.exists() and archive.stat().st_size == size and md5(archive) == digest):
            if any(out.iterdir()) and not archive.exists():
                sys.exit(f"{out} is not empty; refusing to download into it")
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(f"{BASE}{name}?download=1", archive)
                    break
                except OSError as error:
                    print(f"{name}: attempt {attempt + 1} failed: {error}")
            else:
                sys.exit(f"{name}: Zenodo unreachable")
        got_size, got_md5 = archive.stat().st_size, md5(archive)
        if (got_size, got_md5) != (size, digest):
            sys.exit(f"{name}: checksum mismatch (size {got_size}, md5 {got_md5})")
        print(f"{name}: {got_size} bytes, md5 {got_md5} verified")
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = (out / info.filename).resolve()
                if not target.is_relative_to(out.resolve()):
                    sys.exit(f"{name}: unsafe path in archive: {info.filename!r}")
            z.extractall(out)
            for info in z.infolist():
                if not info.is_dir():
                    print(f"   {info.filename}  {info.file_size} bytes")


if __name__ == "__main__":
    main()
