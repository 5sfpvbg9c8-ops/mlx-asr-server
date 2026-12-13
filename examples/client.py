#!/usr/bin/env python3
"""Transcribe a file with any OpenAI-compatible client.

    pip install openai
    python examples/client.py clip.m4a          # uses $MLX_ASR_URL or localhost

Works the same against this server and against api.openai.com -- that is the point.
"""

import os
import sys

from openai import OpenAI

base_url = os.environ.get("MLX_ASR_URL", "http://127.0.0.1:11437/v1")
client = OpenAI(base_url=base_url, api_key="not-needed")

with open(sys.argv[1], "rb") as fh:
    result = client.audio.transcriptions.create(
        model=os.environ.get("MLX_ASR_MODEL", "mlx-community/Fun-ASR-Nano-2512"),
        file=fh,
    )
print(result.text)
