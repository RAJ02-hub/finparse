"""Move the finished dataset between Google Drive (Colab) and the HPC cluster
through a private Hugging Face dataset repo.

    # on Colab, after split + augment
    python data/hub.py push --src /content/drive/MyDrive/finparse --repo <user>/finparse-data
    # on the cluster
    python data/hub.py pull --repo <user>/finparse-data --dst $SCRATCH/finparse-data

Needs a Hugging Face token with write access: `huggingface-cli login` or HF_TOKEN.
Uploads train/val/test.jsonl and rendered/img + rendered/img_deg; raw filings stay on Drive.
upload_large_folder is resumable, so re-running after a disconnect continues.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


def push(src: Path, repo: str, private: bool = True) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    # Stage a clean folder view (symlinks, no copying of images) with only what training needs.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
            shutil.copy(src / name, stage / name)
        (stage / "rendered").mkdir()
        for sub in ("img", "img_deg"):
            (stage / "rendered" / sub).symlink_to((src / "rendered" / sub).resolve(), target_is_directory=True)
        api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(stage))
    print(f"pushed to https://huggingface.co/datasets/{repo}")


def pull(repo: str, dst: Path) -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dst), max_workers=16)
    print("downloaded to", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push"); p.add_argument("--src", type=Path, required=True); p.add_argument("--repo", required=True)
    p.add_argument("--public", action="store_true")
    q = sub.add_parser("pull"); q.add_argument("--repo", required=True); q.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "push":
        push(a.src, a.repo, private=not a.public)
    else:
        pull(a.repo, a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
