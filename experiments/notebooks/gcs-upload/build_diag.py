"""Builds a minimal diagnostic notebook.

Only tests:
  1. pip install google-cloud-storage
  2. embed token
  3. Auth + list bucket
  4. Upload ONE 11-byte file to gs://bucket/diag/hello.txt
  5. Read it back

No RSNA, no CQ500, no DICOM walks.  Under 30 seconds total runtime.
If this works, auth + bucket + path are all fine and we can build the real uploader.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# GCS upload diagnostic\n\nSingle 11-byte upload. Proves auth + path."],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "import subprocess, sys\n",
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'google-cloud-storage>=2.17', 'google-auth>=2.30'])\n",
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
                "print(f'Token len={len(GCP_ACCESS_TOKEN)}  bucket={GCP_BUCKET}')\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "from google.auth.credentials import Credentials\n",
                "from google.cloud import storage\n",
                "import datetime as _dt\n",
                "\n",
                "class BearerCreds(Credentials):\n",
                "    def __init__(self, token):\n",
                "        super().__init__()\n",
                "        self.token = token\n",
                "        self.expiry = _dt.datetime.utcnow() + _dt.timedelta(minutes=55)\n",
                "    def refresh(self, request):\n",
                "        raise RuntimeError('token expired')\n",
                "\n",
                "creds = BearerCreds(GCP_ACCESS_TOKEN)\n",
                "client = storage.Client(project=None, credentials=creds)\n",
                "bucket = client.bucket(GCP_BUCKET)\n",
                "print('Bucket.exists():', bucket.exists())\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Upload a tiny file.\n",
                "blob = bucket.blob('diag/hello.txt')\n",
                "blob.upload_from_string('hello kaggle\\n')\n",
                "print('uploaded. size:', blob.size, 'bytes')\n",
                "\n",
                "# Read it back.\n",
                "print('readback:', repr(blob.download_as_text()))\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# List what's in bucket so far.\n",
                "for b in list(client.list_blobs(bucket))[:20]:\n",
                "    print(f'{b.name:40s} {b.size:>8} bytes')\n",
            ],
        },
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).parent / "upload.ipynb"  # overwrite so push picks this up
out.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out} with {len(nb['cells'])} cells")
