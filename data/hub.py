"""Move the finished dataset between Google Drive (Colab) and the HPC cluster
through a private Hugging Face dataset repo.

    # on Colab, after split + augment
    python data/hub.py push --src /content/drive/MyDrive/finparse --repo <user>/finparse-data
    # on the cluster
    python data/hub.py pull --repo <user>/finparse-data --dst $SCRATCH/finparse-data

Needs a Hugging Face token with write access: `huggingface-cli login` or HF_TOKEN.
Uploads train/val/test.jsonl plus rendered/img and rendered/img_deg packed as img.tar /
img_deg.tar; pull unpacks them back into dst/rendered/. Raw filings stay on Drive.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def push(src: Path, repo: str, private: bool = True, img_root: Path | None = None,
         stage_dir: Path = Path("/content/hf_stage")) -> None:
    """Upload the three label files plus the two image folders packed as .tar files.

    Why tar: ~15k small PNGs upload slowly and bloat a Hub repo, and upload tools
    skip symlinked folders. Two tar files upload fast and unpack in seconds.
    img_root: a local copy of rendered/ (faster than reading from Drive).
    """
    import tarfile

    from huggingface_hub import HfApi

    img_root = img_root or (src / "rendered")
    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        shutil.copy(src / name, stage_dir / name)
    for sub in ("img", "img_deg"):
        out = stage_dir / f"{sub}.tar"
        n = sum(1 for _ in (img_root / sub).iterdir())
        print(f"packing {n} files from {img_root / sub} -> {out}", flush=True)
        with tarfile.open(out, "w") as tar:  # PNG/JPEG are already compressed; plain tar is fastest
            tar.add(img_root / sub, arcname=f"rendered/{sub}")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(stage_dir),
                      commit_message="FinParse dataset: labels + packed images")
    print(f"pushed to https://huggingface.co/datasets/{repo}")


def pull(repo: str, dst: Path) -> None:
    """Download the repo and unpack img.tar / img_deg.tar into dst/rendered/."""
    import tarfile

    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dst), max_workers=16))
    for sub in ("img", "img_deg"):
        t = path / f"{sub}.tar"
        if t.exists() and not (path / "rendered" / sub).exists():
            print("unpacking", t, flush=True)
            with tarfile.open(t) as tar:
                tar.extractall(path, filter="data")
    print("downloaded to", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push"); p.add_argument("--src", type=Path, required=True); p.add_argument("--repo", required=True)
    p.add_argument("--public", action="store_true")
    p.add_argument("--img-root", type=Path, default=None, help="local copy of rendered/ (faster than Drive)")
    q = sub.add_parser("pull"); q.add_argument("--repo", required=True); q.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "push":
        push(a.src, a.repo, private=not a.public, img_root=a.img_root)
    else:
        pull(a.repo, a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
