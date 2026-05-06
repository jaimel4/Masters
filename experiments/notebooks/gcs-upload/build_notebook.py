"""Build the real Kaggle -> GCS uploader (streaming, idempotent)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def _token() -> str:
    cached = Path("/tmp/gcp_token.txt")
    if cached.exists():
        t = cached.read_text().strip()
        if t:
            return t
    return subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()


def main() -> None:
    token = _token()
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Kaggle -> GCS uploader\n\nStreaming, idempotent. Auth via short-lived token (diag-verified)."
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "import subprocess, sys, time\n",
                "t0 = time.time()\n",
                "print(f'[{time.time()-t0:6.1f}s] installing google-cloud-storage...', flush=True)\n",
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n",
                "                       'google-cloud-storage>=2.17', 'google-auth>=2.30'])\n",
                "print(f'[{time.time()-t0:6.1f}s] install done', flush=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                f"GCP_ACCESS_TOKEN = {token!r}\n",
                "GCP_BUCKET = 'stroke-thesis-data-1777893839'\n",
                "\n",
                "import datetime as _dt\n",
                "from google.auth.credentials import Credentials\n",
                "from google.cloud import storage\n",
                "\n",
                "class BearerCreds(Credentials):\n",
                "    def __init__(self, token):\n",
                "        super().__init__()\n",
                "        self.token = token\n",
                "        self.expiry = _dt.datetime.utcnow() + _dt.timedelta(minutes=55)\n",
                "    def refresh(self, request):\n",
                "        raise RuntimeError('token expired - re-run with fresh GCP_ACCESS_TOKEN')\n",
                "\n",
                "import time\n",
                "t_auth = time.time()\n",
                "print('creating storage client...', flush=True)\n",
                "client = storage.Client(project=None, credentials=BearerCreds(GCP_ACCESS_TOKEN))\n",
                "bucket = client.bucket(GCP_BUCKET)\n",
                "print(f'bucket.exists() -> {bucket.exists()}  ({time.time()-t_auth:.1f}s)', flush=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "INPUT = Path('/kaggle/input')\n",
                "\n",
                "def _walk(slug, max_depth=3):\n",
                "    '''Find <slug> directory up to max_depth levels below /kaggle/input.'''\n",
                "    stack = [(INPUT, 0)]\n",
                "    while stack:\n",
                "        d, depth = stack.pop()\n",
                "        if not d.is_dir() or depth > max_depth: continue\n",
                "        if slug.lower() in d.name.lower() and d != INPUT:\n",
                "            return d\n",
                "        try:\n",
                "            for child in d.iterdir():\n",
                "                if child.is_dir(): stack.append((child, depth+1))\n",
                "        except Exception: pass\n",
                "    raise FileNotFoundError(slug)\n",
                "\n",
                "RSNA_ROOT  = _walk('rsna-intracranial-hemorrhage')\n",
                "CKPT_ROOT  = _walk('rsna-ich-resnet50-checkpoint')\n",
                "CQ500_OUTER= _walk('cq500-ich-classification')\n",
                "CQ500_ROOT = CQ500_OUTER / 'Dataset' if (CQ500_OUTER / 'Dataset').exists() else CQ500_OUTER\n",
                "print(f'RSNA_ROOT  = {RSNA_ROOT}')\n",
                "print(f'CKPT_ROOT  = {CKPT_ROOT}')\n",
                "print(f'CQ500_ROOT = {CQ500_ROOT}')\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "import os, time\n",
                "from concurrent.futures import ThreadPoolExecutor, as_completed\n",
                "\n",
                "def _upload_one(local_path, key):\n",
                "    b = bucket.blob(key)\n",
                "    if b.exists():\n",
                "        try: sz = os.path.getsize(local_path)\n",
                "        except OSError: sz = 0\n",
                "        return sz, False\n",
                "    b.upload_from_filename(local_path, timeout=600)\n",
                "    try: sz = os.path.getsize(local_path)\n",
                "    except OSError: sz = 0\n",
                "    return sz, True\n",
                "\n",
                "def _list_existing_keys(prefix):\n",
                "    '''List every object under prefix/ in one pass.  One API call per\n",
                "    1000 objects instead of one per file -- 100x faster than blob.exists()\n",
                "    per upload candidate.  Returns a set of key strings.'''\n",
                "    print(f'  [{prefix}] listing existing objects in bucket...', flush=True)\n",
                "    t0 = time.time()\n",
                "    existing = set()\n",
                "    for blob in client.list_blobs(bucket, prefix=f'{prefix}/'):\n",
                "        existing.add(blob.name)\n",
                "        if len(existing) % 50000 == 0:\n",
                "            print(f'    listed {len(existing):,}  t={time.time()-t0:.0f}s', flush=True)\n",
                "    print(f'  [{prefix}] {len(existing):,} existing objects listed in {time.time()-t0:.0f}s', flush=True)\n",
                "    return existing\n",
                "\n",
                "def _upload_no_check(local_path, key):\n",
                "    '''Upload without checking first -- caller already filtered.'''\n",
                "    bucket.blob(key).upload_from_filename(local_path, timeout=600)\n",
                "    try: return os.path.getsize(local_path), True\n",
                "    except OSError: return 0, True\n",
                "\n",
                "def upload_tree(root, prefix, max_workers=32, batch_size=500, max_files=None):\n",
                "    '''Stream files to GCS, skipping anything already in the bucket.\n",
                "    Uses one bulk list_blobs() call up front rather than blob.exists()\n",
                "    per file -- the per-file approach made the kernel spend its entire\n",
                "    budget verifying already-uploaded skips instead of making progress.'''\n",
                "    t0 = time.time()\n",
                "    existing = _list_existing_keys(prefix)\n",
                "    walked = new_queued = done = done_bytes = 0\n",
                "    print(f'[{prefix}] walking {root} (max_files={max_files})', flush=True)\n",
                "    with ThreadPoolExecutor(max_workers=max_workers) as ex:\n",
                "        pending = {}\n",
                "        done_flag = False\n",
                "        def drain_some():\n",
                "            nonlocal done, done_bytes\n",
                "            for fut in as_completed(list(pending.keys())):\n",
                "                try:\n",
                "                    sz, _did = fut.result()\n",
                "                    done += 1\n",
                "                    done_bytes += sz\n",
                "                except Exception as e:\n",
                "                    print(f'  FAIL {pending[fut]}: {e}', flush=True)\n",
                "                del pending[fut]\n",
                "\n",
                "        for dirpath, _d, fnames in os.walk(str(root)):\n",
                "            if done_flag: break\n",
                "            for fname in fnames:\n",
                "                if max_files is not None and new_queued >= max_files:\n",
                "                    done_flag = True\n",
                "                    break\n",
                "                walked += 1\n",
                "                local = os.path.join(dirpath, fname)\n",
                "                rel = os.path.relpath(local, str(root))\n",
                "                key = f'{prefix}/{rel}'\n",
                "                if key in existing:\n",
                "                    continue  # already in bucket -- skip, no API call\n",
                "                pending[ex.submit(_upload_no_check, local, key)] = key\n",
                "                new_queued += 1\n",
                "                if len(pending) >= batch_size:\n",
                "                    drain_some()\n",
                "                    el = time.time() - t0\n",
                "                    rate = (done_bytes/1e6) / max(el, 1)\n",
                "                    print(f'  [{prefix}] walked={walked:,} queued={new_queued:,} '\n",
                "                          f'done={done:,} {done_bytes/1e9:.2f}GB {rate:.1f} MB/s t={el:.0f}s',\n",
                "                          flush=True)\n",
                "        drain_some()\n",
                "    el = time.time() - t0\n",
                "    print(f'[{prefix}] DONE in {el/60:.1f} min -- walked {walked:,}, uploaded {done:,} new files, '\n",
                "          f'{done_bytes/1e9:.2f} GB', flush=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": ["upload_tree(CKPT_ROOT, 'checkpoints')\n"],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": ["upload_tree(CQ500_ROOT, 'cq500')\n"],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Full RSNA upload.  _list_existing_keys() pre-lists the 125k+ already-\n",
                "# uploaded objects in a single bulk call, so the walk skips them in O(1)\n",
                "# set lookup rather than 125k HEAD requests.\n",
                "upload_tree(RSNA_ROOT, 'rsna')\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "for prefix in ('checkpoints', 'cq500', 'rsna'):\n",
                "    total = tb = 0\n",
                "    for b in client.list_blobs(bucket, prefix=f'{prefix}/'):\n",
                "        total += 1; tb += b.size\n",
                "    print(f'{prefix:12s} {total:>9,} objects   {tb/1e9:>7.2f} GB')\n",
            ],
        },
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).parent / "upload.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out} with {len(cells)} cells (token len={len(token)})")


if __name__ == "__main__":
    main()
