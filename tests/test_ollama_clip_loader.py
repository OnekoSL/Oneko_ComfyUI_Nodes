"""Synthetic stores and tensor checks. No Ollama daemon or model download."""
import json
from pathlib import Path

import pytest
import torch

import Oneko_ComfyUI_Nodes as package
from Oneko_ComfyUI_Nodes.nodes import ollama_clip_store as store, ollama_clip_gguf as backend
from Oneko_ComfyUI_Nodes.nodes.ollama_clip_loader import EMPTY, OnekoOllamaCLIPLoader


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("ONEKO_OLLAMA_MODELS", str(tmp_path))
    (tmp_path / "blobs").mkdir()
    (tmp_path / "metadata").mkdir()
    return tmp_path


def install(root, profile, name, digit="1", folder="manifests-v2/ollama.com/library"):
    arch, width, blocks, _ = store.PROFILES[profile]
    digest = digit * 64
    blob = root / "blobs" / ("sha256-" + digest)
    blob.write_bytes(b"GGUFtest")
    (root / "metadata" / (blob.name + ".json")).write_text(json.dumps({"kv": {
        "general.architecture": arch, arch + ".embedding_length": width, arch + ".block_count": blocks,
    }}))
    manifest = root / folder / name / "Q8_0"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:" + "a" * 64},
        {"mediaType": store.MODEL_LAYER, "digest": "sha256:" + digest, "size": 8},
    ]}))
    return manifest, blob


def test_registration_and_empty_store(root):
    assert package.NODE_CLASS_MAPPINGS["OnekoOllamaCLIPLoader"] is OnekoOllamaCLIPLoader
    assert OnekoOllamaCLIPLoader.RETURN_TYPES == ("CLIP", "STRING")
    assert OnekoOllamaCLIPLoader.INPUT_TYPES()["required"]["model"][0] == [EMPTY]
    with pytest.raises(ValueError, match="nicht gefunden"):
        OnekoOllamaCLIPLoader().load_clip("auto", str(root / "blobs"), "cpu")


def test_active_local_directory_can_override_stale_environment(root, monkeypatch):
    monkeypatch.delenv("ONEKO_OLLAMA_MODELS")
    monkeypatch.setenv("OLLAMA_MODELS", str(root / "old"))
    monkeypatch.setattr(store, "database_path", lambda: root / "model_database.json")
    assert store.models_directory() == root / "old"
    (root / "ollama_clip.json").write_text(json.dumps({"models_dir": str(root)}))
    assert store.models_directory() == root
    monkeypatch.setenv("ONEKO_OLLAMA_MODELS", str(root / "custom"))
    assert store.models_directory() == root / "custom"


def test_discovers_both_ollama_layouts_by_metadata_not_name_and_deduplicates(root):
    install(root, "anima", "unrelated", "1", "manifests/registry.ollama.ai/library")
    install(root, "anima", "longer-alias", "1", "manifests/hf.co/someone")
    install(root, "krea2", "test", "2", "manifests-v2/hf.co/Author")
    install(root, "moss_image", "custom", "3")
    assert list(store.inventory()) == [
        "[Anima] unrelated:Q8_0", "[Krea 2] hf.co/Author/test:Q8_0", "[MOSS] custom:Q8_0",
    ]


@pytest.mark.parametrize("arch,width,blocks", [
    ("qwen3", 2560, 36), ("qwen35", 4096, 40), ("qwen3vl", 4096, 32), ("qwen35", 2560, 32),
])
def test_rejects_similar_but_incompatible_models(arch, width, blocks):
    assert store.identify(arch, width, blocks) is None


def test_incomplete_corrupt_and_malicious_manifests_do_not_hide_good_options(root):
    install(root, "moss_image", "ok")
    bad, _ = install(root, "anima", "corrupt", "2")
    bad.write_text("{")
    incomplete, blob = install(root, "anima", "partial", "3")
    blob.write_bytes(b"GGUF")
    bad, _ = install(root, "krea2", "bad", "4")
    bad.write_text(bad.read_text().replace("4" * 64, "../../../test"))
    _, blob = install(root, "anima", "missing", "5")
    blob.unlink()
    _, blob = install(root, "anima", "invalid", "6")
    blob.write_bytes(b"not gguf")
    assert list(store.inventory()) == ["[MOSS] ok:Q8_0"]


def test_profile_guard_device_and_retarget_cache(root, monkeypatch):
    install(root, "moss_image", "tuned")
    label = "[MOSS] tuned:Q8_0"
    loader = OnekoOllamaCLIPLoader()
    before = loader.IS_CHANGED("auto", label, "cpu")
    with pytest.raises(ValueError, match="passt zu MOSS"):
        loader.load_clip("anima", label, "cpu")
    install(root, "moss_image", "tuned", "2")
    assert loader.IS_CHANGED("auto", label, "cpu") != before
    def load(entry, device):
        assert entry.blob.name == "sha256-" + "2" * 64 and device == "cpu"
        return type("Clip", (), {"patcher": type("Patcher", (), {"load_device": torch.device("cpu")})})
    monkeypatch.setattr(backend, "load_encoder", load)
    assert "tuned:Q8_0" in loader.load_clip("auto", label, "cpu")[1]


def test_moss_head_interleaving_and_output_projection():
    # The GGUF layout groups first heads, then second heads from each pair.
    heads = torch.arange(32)
    assert backend._group_values(heads).tolist() == [v for i in range(16) for v in (i, i + 16)]
    x = torch.linspace(-1, 1, 4096).view(1, 1, -1)
    w = torch.arange(3 * 4096).reshape(3, -1).float() / 1000
    tiled = backend._tile_output_input(None, (x,))[0]
    grouped = w.reshape(3, 2, 16, 128).transpose(1, 2).reshape_as(w)
    torch.testing.assert_close(tiled @ w.T, x @ grouped.T)


def test_wrong_tensor_shapes_fail_before_sampling():
    with pytest.raises(ValueError, match="Form"):
        backend._assign(torch.nn.Linear(8, 4), "weight", torch.zeros(4, 7))


def test_gguf_inventory_without_ollama_metadata(root):
    gguf = pytest.importorskip("gguf")
    import numpy as np
    _, blob = install(root, "anima", "minimal")
    (root / "metadata" / (blob.name + ".json")).unlink()
    writer = gguf.GGUFWriter(blob, "qwen3")
    writer.add_block_count(28)
    writer.add_embedding_length(1024)
    writer.add_token_list(["a", "b", "c"])
    writer.add_token_types([1, 2, 3])
    writer.add_tensor("probe.weight", np.array([3, 7], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    manifest = root / "manifests-v2/ollama.com/library/minimal/Q8_0"
    doc = json.loads(manifest.read_bytes())
    doc["layers"][1]["size"] = blob.stat().st_size
    manifest.write_text(json.dumps(doc))
    assert list(store.inventory()) == ["[Anima] minimal:Q8_0"]
    assert store.read_weights(blob).tensors[0].data.tolist() == [3, 7]
