"""Read local Ollama manifests. No network or user-supplied file paths in workflows."""

from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import re
import struct

from .model_database import database_path


PROFILES = {
    # GGUF architecture, hidden width, language blocks, native ComfyUI stream
    "anima": ("qwen3", 1024, 28, "qwen3_06b"),
    "moss_image": ("qwen35", 4096, 32, "qwen35_9b"),
    "krea2": ("qwen3vl", 2560, 36, "qwen3vl_4b"),
}
LABELS = {"anima": "Anima", "moss_image": "MOSS", "krea2": "Krea 2"}
MODEL_LAYER = "application/vnd.ollama.image.model"


@dataclass(frozen=True)
class LocalModel:
    tag: str
    profile: str
    blob: Path
    modified: int

    @property
    def label(self):
        return f"[{LABELS[self.profile]}] {self.tag}"


def models_directory():
    override = os.getenv("ONEKO_OLLAMA_MODELS")
    config = database_path().with_name("ollama_clip.json")
    if not override and config.is_file():
        override = json.loads(config.read_text(encoding="utf-8-sig"))["models_dir"]
    return Path(override or os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser()


def identify(architecture, width, blocks):
    for profile, spec in PROFILES.items():
        if spec[:3] == (architecture, width, blocks):
            return profile
    return None


def reader_profile(reader):
    def field(name):
        item = reader.get_field(name)
        return item.contents() if item is not None else None
    arch = field("general.architecture")
    return identify(arch, field(f"{arch}.embedding_length"), field(f"{arch}.block_count"))


def read_weights(path):
    # The native ComfyUI tokenizers supply the vocabulary. Avoid creating hundreds
    # of thousands of NumPy views for GGUF token strings, merges and token types.
    import gguf
    import numpy as np

    class TextWeights(gguf.GGUFReader):
        def _get_field_parts(self, offset, raw_type):
            kind = gguf.GGUFValueType
            if raw_type != kind.ARRAY or self.byte_order == "S":
                return super()._get_field_parts(offset, raw_type)
            item_type, count = struct.unpack_from("<IQ", self.data, offset)
            end = offset + 12
            if item_type == kind.STRING:
                for _ in range(count):
                    end += 8 + struct.unpack_from("<Q", self.data, end)[0]
            elif item_type in self.gguf_scalar_to_np:
                end += count * np.dtype(self.gguf_scalar_to_np[item_type]).itemsize
            else:
                return super()._get_field_parts(offset, raw_type)
            if end > len(self.data):
                raise ValueError("Unvollständige GGUF-Metadaten.")
            return end - offset, [], [], [kind.ARRAY, kind(item_type)]

    return TextWeights(path, mode="r")


@lru_cache(maxsize=256)
def _blob_profile(blob, size, modified):
    # Ollama caches the scalar GGUF metadata by digest on recent versions.
    with blob.open("rb") as f:
        if f.read(4) != b"GGUF":
            return None
    metadata = blob.parent.parent / "metadata" / (blob.name + ".json")
    if metadata.is_file():
        try:
            kv = json.loads(metadata.read_bytes())["kv"]
            arch = kv["general.architecture"]
            return identify(arch, kv[f"{arch}.embedding_length"], kv[f"{arch}.block_count"])
        except (KeyError, TypeError, ValueError, OSError):
            pass
    return reader_profile(read_weights(blob))


def _entry(root, manifest, parts):
    registry, *name, tag = parts
    if registry in ("ollama.com", "registry.ollama.ai"):
        if name[0] == "library":
            name = name[1:]
    else:
        name.insert(0, registry)
    data = json.loads(manifest.read_bytes())
    layers = [item for item in data["layers"] if item.get("mediaType") == MODEL_LAYER]
    if len(layers) != 1 or not name:
        return None
    digest = layers[0]["digest"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    blob = root / "blobs" / digest.replace(":", "-")
    stat = blob.stat()
    if stat.st_size != layers[0]["size"]:
        return None
    profile = _blob_profile(blob, stat.st_size, stat.st_mtime_ns)
    if profile:
        return LocalModel("/".join(name) + ":" + tag, profile, blob, stat.st_mtime_ns)
    return None


def inventory():
    root = models_directory()
    found = {}
    for folder in ("manifests-v2", "manifests"):
        base = root / folder
        if not base.is_dir():
            continue
        for manifest in base.rglob("*"):
            parts = manifest.relative_to(base).parts
            if len(parts) < 3 or not manifest.is_file():
                continue
            try:
                entry = _entry(root, manifest, parts)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ImportError, struct.error, OverflowError) as exc:
                logging.debug("Oneko Ollama CLIP: skipping %s (%s)", manifest, exc)
                continue
            if entry:
                found.setdefault(entry.tag.casefold(), entry)
    # Ollama aliases can reference the same blob. Prefer the shortest local tag.
    unique = {}
    for model in sorted(found.values(), key=lambda m: (len(m.tag), m.tag)):
        unique.setdefault(model.blob, model)
    return {entry.label: entry for entry in sorted(unique.values(), key=lambda m: m.label.casefold())}
