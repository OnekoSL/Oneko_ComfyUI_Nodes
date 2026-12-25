from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import pytest
import torch

from Oneko_ComfyUI_Nodes.nodes import save_image as saver


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.setattr(saver.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(saver.args, "disable_metadata", False)
    monkeypatch.setattr(saver.OnekoSaveImage, "hidden", SimpleNamespace(
        prompt={"1": {"class_type": "EmptyImage"}},
        extra_pnginfo={"workflow": {"id": "test", "nodes": [{"title": "Grün"}]}},
    ))
    return saver.OnekoSaveImage


@pytest.mark.parametrize("format,ext", [("PNG", "png"), ("WebP", "webp"), ("JPEG", "jpg")])
def test_verified_batch_and_metadata(node, tmp_path, format, ext):
    images = torch.stack([torch.zeros(9, 15, 3), torch.ones(9, 15, 3)])
    output = node.execute(images, "test/farbe", format)
    assert output.result[0] is images
    assert len(output.ui["images"]) == 2
    for index, item in enumerate(output.ui["images"]):
        assert item["filename"] == f"farbe_{index + 1:05}_.{ext}"
        path = tmp_path / item["subfolder"] / item["filename"]
        assert item["oneko"]["bytes"] == path.stat().st_size
        assert item["oneko"]["attempt"] == 1
        assert item["metadata"] == {"kind": "image", "width": 15, "height": 9}
        with Image.open(path) as image:
            image.load()
            assert image.getpixel((0, 0)) == (255 * index,) * 3
            if format == "PNG":
                assert json.loads(image.info["workflow"]) == node.hidden.extra_pnginfo["workflow"]
                assert json.loads(image.info["prompt"]) == node.hidden.prompt
            else:
                exif = image.getexif()
                assert json.loads(exif[0x010F].removeprefix("workflow:")) == node.hidden.extra_pnginfo["workflow"]
                assert json.loads(exif[0x0110].removeprefix("prompt:")) == node.hidden.prompt
        if format == "JPEG":
            assert json.loads(path.with_suffix(".workflow.json").read_text("utf-8")) == node.hidden.extra_pnginfo["workflow"]


def test_series_continues_past_fifty_across_batches(node, tmp_path):
    images = torch.zeros(51, 4, 5, 3)
    saved = node.execute(images, "serie").ui["images"]
    saved += node.execute(images[:2], "serie").ui["images"]
    expected = [f"serie_{i:05}_.png" for i in range(1, 54)]
    assert [item["filename"] for item in saved] == expected
    assert sorted(path.name for path in tmp_path.iterdir()) == expected


def test_parallel_saves_with_identical_counter_never_overwrite(node, tmp_path):
    original = tmp_path / "test_00001_.png"
    original.write_bytes(b"untouched")
    images = torch.ones(1, 8, 8, 3)
    with patch.object(saver.folder_paths, "get_save_image_path", return_value=(str(tmp_path), "test", 1, "", "test")):
        with ThreadPoolExecutor(max_workers=6) as pool:
            outputs = list(pool.map(lambda _: node.execute(images, "test"), range(12)))
    assert original.read_bytes() == b"untouched"
    assert len({result.ui["images"][0]["filename"] for result in outputs}) == 12
    assert len(list(tmp_path.iterdir())) == 13


def test_invalid_file_is_decoded_before_publication_and_retried(node, tmp_path, monkeypatch):
    save = Image.Image.save
    calls = []

    def interrupted(image, fp, **kwargs):
        calls.append(fp.name)
        assert not list(tmp_path.glob("*.png"))
        if len(calls) < 3:
            fp.write(b"truncated")
        else:
            save(image, fp, **kwargs)

    monkeypatch.setattr(Image.Image, "save", interrupted)
    with patch.object(saver.time, "sleep"):
        item = node.execute(torch.ones(1, 4, 5, 3), "test").ui["images"][0]
    assert item["oneko"]["attempt"] == 3
    assert list(tmp_path.iterdir()) == [tmp_path / "test_00001_.png"]


def test_write_failure_is_not_reported_as_success(node, tmp_path):
    with patch.object(saver.os, "fsync", side_effect=OSError("disk full")) as sync, patch.object(saver.time, "sleep"):
        with pytest.raises(OSError, match="disk full"):
            node.execute(torch.ones(1, 5, 4, 3), "test")
    assert sync.call_count == 3
    assert not list(tmp_path.iterdir())


def test_large_jpeg_preserves_workflow_and_respects_existing_json(node, tmp_path):
    node.hidden.extra_pnginfo["workflow"]["extra"] = "x" * 80000
    original = tmp_path / "test_00001_.workflow.json"
    original.write_text("untouched", encoding="utf-8")
    with patch.object(saver.folder_paths, "get_save_image_path", return_value=(str(tmp_path), "test", 1, "", "test")):
        output = node.execute(torch.zeros(1, 8, 8, 4), "test", "JPEG")
    assert original.read_text() == "untouched"
    path = tmp_path / output.ui["images"][0]["filename"]
    assert path.name == "test_00002_.jpg"
    with Image.open(path) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)
    assert json.loads(path.with_suffix(".workflow.json").read_text("utf-8")) == node.hidden.extra_pnginfo["workflow"]
    assert json.loads(path.with_suffix(".metadata.json").read_text("utf-8"))["prompt"] == node.hidden.prompt


@pytest.mark.parametrize("format", ["PNG", "WebP", "JPEG"])
def test_disable_metadata(node, tmp_path, monkeypatch, format):
    monkeypatch.setattr(saver.args, "disable_metadata", True)
    node.execute(torch.ones(1, 4, 6, 3), "test", format)
    path, = tmp_path.iterdir()
    with Image.open(path) as image:
        assert not image.getexif()
        assert "workflow" not in image.info and "prompt" not in image.info


@pytest.mark.parametrize("prefix", ["", "../out", r"..\out", "/absolute", "x:/out", "a/../b", "//server/share"])
def test_unsafe_prefix(node, prefix, tmp_path):
    with pytest.raises(ValueError):
        node.execute(torch.ones(1, 5, 4, 3), prefix)
    assert not list(tmp_path.iterdir())


def test_lossless_webp_and_batch_placeholders(node, tmp_path):
    images = torch.tensor([[[[1., 0., 0., 1.]]], [[[0., 0., 1., 1.]]]])
    items = node.execute(images, "bild/%batch_num%_%width%", "WebP", 100).ui["images"]
    for i, item in enumerate(items):
        assert item["filename"].startswith(f"{i}_1_")
        with Image.open(tmp_path / "bild" / item["filename"]) as image:
            assert image.convert("RGB").getpixel((0, 0)) == ((255, 0, 0) if not i else (0, 0, 255))
