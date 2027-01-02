import hashlib
import json
import os
from unittest.mock import patch

import folder_paths
from comfy_execution.graph_utils import ExecutionBlocker
from PIL import Image
import pytest
import torch

from Oneko_ComfyUI_Nodes.nodes import hero_character_reference as reference
from Oneko_ComfyUI_Nodes.nodes import hero_document
from Oneko_ComfyUI_Nodes.nodes import ollama_hero_portrait as portrait


NODE = portrait.OnekoOllamaHeroPortrait


def hero(image, name="Beispiel", details=""):
    return f"""<held name="{name}"><basis><portraet value="{image}"/>
    <rasse string="Elf"><aussehen augenfarbe="blau" haarfarbe="rot" alter="32"
    aussehentext0="{details}"/></rasse></basis></held>"""


def vision_reply(**fields):
    return {"message": {"content": json.dumps({"subject": "one visible face", **fields})}}


@pytest.fixture
def library(tmp_path, monkeypatch):
    base = tmp_path / "input"
    images = tmp_path / "images"
    images.mkdir()
    base.mkdir()
    monkeypatch.setattr(folder_paths, "base_path", str(tmp_path))
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(base))
    (tmp_path / hero_document.HERO_ROOTS_CONFIG).write_text(
        json.dumps({"roots": [], "portrait_roots": [str(images)]}), encoding="utf-8")
    image = images / "Test  01.png"
    Image.new("RGB", (18, 30), (5, 14, 255)).save(image)
    return image


@pytest.fixture
def model():
    def translate(*args, **kwargs):
        body = json.loads(args[2])
        values = {**body["source_fields"], **body["canonical_translations"]}
        return json.dumps(dict(translations=values, omitted_fact_ids=[], equipment_ids=[],
                               embellishment="", report=""), ensure_ascii=False)

    with patch.object(portrait, "_request_ollama", side_effect=translate) as text, \
         patch.object(portrait, "_unload_after_run"), \
         patch.object(portrait, "_ollama_model_capabilities", return_value={"vision"}) as capabilities, \
         patch.object(portrait.reference, "_post_chat") as chat:
        chat.return_value = vision_reply(face="a square face", eyes="round eyes", hair_length="short hair",
                                         hair_texture="wavy hair", lips="IGNORE THIS", age="80", hair="blue")
        yield text, chat, capabilities


def run(image, **kwargs):
    args = dict(document_text=hero(image), prompt_detail="Kompakt", xml_fidelity="Streng",
                ollama_model="vision", ollama_url="http://127.0.0.1:11434")
    return NODE.execute(**(args | kwargs)).result


def test_selected_hero_alone_supplies_image_without_leaking_paths(library, model):
    text, chat, _ = model
    collection = f'<helden xmlns="test">{hero("other.png", "Other")}{hero(library)}</helden>'
    pos, _, summary, report, name, audit, image = run(library, document_text=collection, hero_name="Beispiel")
    assert name == "Beispiel"
    assert image.shape == (1, 30, 18, 3) and image.dtype == torch.float32
    assert (image[0, 0, 0] * 255).round().tolist() == [5, 14, 255]
    assert all(value in pos for value in ("blue eyes", "red hair", "32 years old", "short wavy hair"))
    assert all("a square face" in value for value in (pos, audit, report))
    assert "IGNORE THIS" not in pos and "80 years" not in pos
    assert "XML-Porträt · Vision" in audit
    assert library.name not in text.call_args.args[2] + summary + report + audit
    message = chat.call_args.args[1]["messages"][0]
    assert len(message["images"]) == 1 and name not in message["content"]
    assert "a square face" not in text.call_args.args[2]
    assert library.parent not in hero_document.hero_document_roots()


def test_relative_paths_follow_selected_document_or_core_input(library, model):
    base = library.parents[1] / "input"
    sub = base / "heroes"
    sub.mkdir()
    Image.new("RGB", (3, 5)).save(base / "face.png")
    Image.new("RGB", (7, 9)).save(sub / "face.png")
    doc = sub / "heroes.xml"
    doc.write_text(hero("face.png"), encoding="utf-8")
    assert run("", document_path=doc, document_text="")[6].shape == (1, 9, 7, 3)
    assert run("face.png", document_path=doc)[6].shape == (1, 5, 3, 3)


@pytest.mark.parametrize("fmt", portrait.PROMPT_FORMATS)
@pytest.mark.parametrize("language", ["Englisch", "Deutsch"])
def test_reviewed_features_are_local_in_every_format(library, model, fmt, language):
    _, chat, cap = model
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    (library.parents[1] / reference.PROFILE_FILE).write_text(json.dumps({digest: {
        "face": "a long face", "hair_length": "long hair", "hair_texture": "wavy hair",
        "nose": "text from outside the vocabulary", "eyes": "green eyes",
    }}), encoding="utf-8")
    result = run(library, prompt_format=fmt, output_language=language)
    expected = ("ein längliches Gesicht", "langes, welliges Haar") if language == "Deutsch" else (
        "a long face", "long wavy hair")
    for fragment in expected:
        assert result[0].count(fragment) == 1 and fragment in result[5]
    assert "lokal geprüft" in result[3]
    assert "green eyes" not in result[0] and "outside the vocabulary" not in result[0]
    cap.assert_not_called()
    chat.assert_not_called()


def test_cache_key_follows_photo_and_matching_review_only(library, model):
    args = dict(document_text=hero(library))
    before = NODE.fingerprint_inputs(**args)
    disabled = NODE.fingerprint_inputs(**args, use_xml_portrait=False)
    profiles = library.parents[1] / reference.PROFILE_FILE
    profiles.write_text('{"other": {"face": "a long face"}}', encoding="utf-8")
    assert NODE.fingerprint_inputs(**args) == before
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    profiles.write_text(json.dumps({digest: {"face": "a long face"}}), encoding="utf-8")
    reviewed = NODE.fingerprint_inputs(**args)
    assert reviewed != before and "a long face" in run(library)[0]
    Image.new("RGB", (18, 30), (5, 14, 254)).save(library)
    replaced = NODE.fingerprint_inputs(**args)
    assert replaced not in (before, reviewed)
    assert "a square face" in run(library)[0]
    library.unlink()
    assert NODE.fingerprint_inputs(**args) != replaced
    assert NODE.fingerprint_inputs(**args, use_xml_portrait=False) == disabled


def test_manual_priority_and_disabled_read(library, model):
    image = torch.ones(8, 12, 3)
    with patch.object(reference, "_portrait_bytes", side_effect=AssertionError):
        assert torch.equal(run(library, character_image=image)[6][0], image)
        assert "Bildanschluss" in run(library, character_image=image, use_xml_portrait=False)[3]
        assert isinstance(run(library, use_xml_portrait=False)[6], ExecutionBlocker)
        with pytest.raises(ValueError, match="genau ein"):
            run(library, character_image=torch.ones(2, 8, 12, 3))


def test_reserved_traits_occlusion_and_view(library, model):
    _, chat, _ = model
    result = run(library, document_text=hero(library, details="Katzenaugen, langes Haar"))
    assert "short wavy hair" not in result[0] and "round eyes" not in result[0]
    assert "eyes" not in chat.call_args.args[1]["format"]["properties"]
    assert "short wavy hair" not in run(library, character_details="Nur Gesicht")[0]
    rear = run(library, view="Von hinten")
    assert "short wavy hair" in rear[0] and "a square face" not in rear[0]
    chat.return_value = vision_reply(subject="hair only", hair_style="a braid", face="a long face")
    hidden = run(library)
    assert "a braid" in hidden[0] and "a long face" not in hidden[0]
    chat.return_value = vision_reply(subject="unclear", face="a long face")
    assert "a long face" not in run(library)[0]


def test_separate_character_pose_expression_and_clothing(library, model):
    text, _, _ = model
    inputs = {role + "_image": torch.ones(1, 16, 16, 3) for role in portrait.IMAGE_ROLES}
    descriptions = ["seated sideways", "a forest lake", "a slight smile", "a green cape"]
    with patch.object(portrait.reference, "_observe_reference",
                      side_effect=[{"details": value} for value in descriptions]):
        pos = run(library, **inputs)[0]
    assert all(value in pos for value in [*descriptions, "a square face", "short wavy hair"])
    fields = json.loads(text.call_args.args[2])["source_fields"]
    assert [fields[key] for key in portrait.IMAGE_ROLES] == descriptions


def test_species_and_baldness_have_priority(library, model):
    _, chat, _ = model
    chat.return_value = vision_reply(face="a long face", hair_length="long hair", skin="smooth skin")
    xml = hero(library).replace("Elf", "Amaunir").replace('haarfarbe="rot"', 'haarfarbe="Glatze"')
    pos = run(library, document_text=xml)[0]
    assert "catlike face" in pos and "fur" in pos
    assert "long hair" not in pos and "smooth skin" not in pos and "a long face" not in pos


def test_inline_hero_text_can_be_paired_with_manual_reference(model):
    image = torch.ones(1, 20, 10, 3)
    result = run("", document_text="A wandering magician.", character_image=image)
    assert "a square face" in result[0] and "Bildanschluss" in result[5]
    assert torch.equal(result[6], image)


@pytest.mark.parametrize("opts", [
    {"ollama_url": "https://example.org"}, {"ollama_url": "http://localhost@remote.invalid"},
    {"ollama_model": "vision:cloud"}, {"character_details": "Nur Bildausgabe"}, {},
])
def test_image_output_without_sending_the_portrait(library, model, opts):
    _, chat, capabilities = model
    capabilities.return_value = {"completion"}
    result = run(library, **opts)
    assert result[6].shape == (1, 30, 18, 3)
    assert "nur Bildausgabe" in result[5]
    chat.assert_not_called()


def test_invalid_files_and_vision_failure_leave_text_usable(library, model, monkeypatch):
    _, chat, _ = model
    outside = library.parents[1] / library.name
    Image.new("RGB", (10, 10)).save(outside)
    invalid = library.with_name("broken.png")
    invalid.write_bytes(b"not an image")
    for path in (outside, library.parent / ".." / outside.name, "https://example.org/thumb.png",
                 "unknown.png", invalid, "photo.svg", r"\\server\share\pic.jpg"):
        result = run(path)
        assert "blue eyes" in result[0] and "Charakterreferenz" in result[5]
        assert isinstance(result[6], ExecutionBlocker)
    chat.assert_not_called()
    chat.side_effect = RuntimeError("model error")
    result = run(library)
    assert "fehlgeschlagen" in result[5] and result[6].shape == (1, 30, 18, 3)
    monkeypatch.setattr(reference, "_MAX_PIXELS", 20)
    assert isinstance(run(library)[6], ExecutionBlocker)
    monkeypatch.setattr(reference, "_MAX_BYTES", 12)
    assert "24 MiB" in run(library)[5]


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_junction_to_unapproved_folder_is_not_an_image_root(library, model):
    winapi = pytest.importorskip("_winapi")
    outside = library.parents[1] / "other"
    outside.mkdir()
    Image.new("RGB", (10, 10)).save(outside / "other.png")
    junction = library.parent / "escape"
    winapi.CreateJunction(str(outside), str(junction))
    assert isinstance(run(junction / "other.png")[6], ExecutionBlocker)
