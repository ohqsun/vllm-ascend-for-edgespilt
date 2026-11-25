# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Control uses typed MessagePack. Only boundary activations cross the network."""

import hashlib
import json
import re
from pathlib import Path

import msgspec

from .protocol import Message


def checkpoint_digest(config):
    """Identify the resolved Hub snapshot or the serving weights on local disk."""
    path = Path(config.model)
    if not path.is_dir():
        resolved = getattr(config.hf_config, "_commit_hash", None) or config.revision
        if not resolved or not re.fullmatch(r"[0-9a-fA-F]{40}", resolved):
            raise ValueError("could not resolve Hub weights to an immutable commit; pass --revision with the SHA")
        return "hub:" + resolved.lower()
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        names = [p.name for p in sorted(path.glob("*.safetensors"))]
    if not names:
        raise ValueError("use a local safetensors Qwen3 checkpoint")
    digest = hashlib.sha256()
    configs = ["config.json"]
    if (path / "generation_config.json").is_file():
        configs.append("generation_config.json")
    for name in [*configs, *names]:
        part = hashlib.sha256()
        with (path / name).open("rb") as stream:
            while block := stream.read(4 << 20):
                part.update(block)
        digest.update(part.digest())
    return "sha256:" + digest.hexdigest()


def checkpoint_key(engine, digest):
    cfg = engine.config.model_config
    identity = ("ascend-fixed-ab-v1", digest, str(cfg.dtype),
                engine.layout.cuts, engine.layout.entry_upload_limits, engine.layout.max_model_len)
    return hashlib.sha256(msgspec.json.encode(identity)).hexdigest()


def pack(message: Message, frames=()):
    return [msgspec.msgpack.encode(message), *frames]


def unpack(frames):
    if not frames:
        raise ValueError("missing control frame")
    msg = msgspec.msgpack.decode(frames[0], type=Message)
    expected = 2 if msg.kind in ("work", "result") else 0
    if len(frames) != expected + 1:
        raise ValueError(f"{msg.kind} requires {expected} tensor frames")
    return msg, frames[1:]


def check_frames(frames, rows, width, element_size):
    expected = rows * width * element_size
    if len(frames) != 2 or any(len(buf) != expected for buf in frames):
        raise ValueError("boundary tensor shape or dtype mismatch")


def split_frames(frames, counts, row_bytes):
    views = [memoryview(buf) for buf in frames]
    if any(len(buf) != sum(counts) * row_bytes for buf in views):
        raise ValueError("cloud output does not cover every batch row")
    offset = 0
    for count in counts:
        end = offset + count * row_bytes
        yield tuple(buf[offset:end] for buf in views)
        offset = end
