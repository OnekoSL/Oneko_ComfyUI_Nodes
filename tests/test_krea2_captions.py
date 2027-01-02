import json
from unittest.mock import patch

import pytest

from Oneko_ComfyUI_Nodes.nodes import krea2_prompt as krea
from Oneko_ComfyUI_Nodes.nodes import ollama_prompt_refiner as ref
from Oneko_ComfyUI_Nodes.nodes import ollama_reference_prompt as scene
from Oneko_ComfyUI_Nodes.nodes import ollama_vision_captioner as vision


SOURCE = 'Two red foxes stand on the left. On the right a white sign reads "WALD_07".'


def answer(foreground=SOURCE, background="", base="", negative="extra people"):
    return dict(foreground_prompt=foreground, background_prompt=background,
                base_prompt=base, negative=negative, report="Krea 2")


def refine(responses, **settings):
    with patch.object(ref, "_prepare_language_inputs",
                      return_value=(ref._language_source_values(SOURCE), "english", False)), \
            patch.object(ref, "_request_ollama", side_effect=[json.dumps(r) for r in responses]) as request:
        result = ref.OnekoOllamaPromptRefiner().refine(
            SOURCE, ref.DEFAULT_OLLAMA_URL, "qwen3:8b", "krea2", 7, 0.45, 0.9, 430, 90,
            unload_after_run=False, **settings,
        )
    return result, request


@pytest.mark.parametrize("detail", krea.DETAILS)
def test_detail_variant_schema_and_isolation(detail):
    result, calls = refine([answer()], krea2_detail=detail)
    options = calls.call_args.kwargs
    assert result[:2] == (SOURCE, "")
    assert options["reasoning"] is False
    assert krea.DETAILS[detail] in options["system_instructions"]
    assert "anime and illustration" not in options["system_instructions"]
    assert options["output_schema"]["properties"]["negative"]["enum"] == [""]
    raw, calls = refine([answer()], krea2_variant="RAW", krea2_thinking=True)
    assert raw[1] == "extra people"
    assert calls.call_args.kwargs["reasoning"]
    assert "enum" not in calls.call_args.kwargs["output_schema"]["properties"]["negative"]
    assert ref.OUTPUT_SCHEMA["properties"]["base_prompt"]["minLength"] == 1


def test_krea_settings_change_cache_only_for_krea():
    def key(profile, **settings):
        return ref.OnekoOllamaPromptRefiner.IS_CHANGED(
            SOURCE, ref.DEFAULT_OLLAMA_URL, "qwen3:8b", profile, 7, 0.45, 0.9, 430, 90, **settings)

    for settings in (dict(krea2_detail="Normal"), dict(krea2_variant="RAW"), dict(krea2_thinking=True)):
        assert key("krea2", **settings) != key("krea2")
        assert key("moss_image", **settings) == key("moss_image")


@pytest.mark.parametrize("incorrect", [
    SOURCE.replace("Two red foxes", "One red fox"),
    SOURCE.replace("on the left", "on the right"),
    SOURCE.replace("on the left", "left and right"),
    SOURCE.replace("WALD_07", "WALD_08"),
    SOURCE.replace('"WALD_07"', ""),
])
def test_failed_checks_trigger_repair_for_both_nodes(incorrect):
    result, calls = refine([answer(incorrect), answer()])
    assert result[0] == SOURCE and calls.call_count == 2
    assert [call.args[3] for call in calls.call_args_list] == [7, 8]
    assert "stage=repair" in result[2]
    with pytest.raises(ValueError):
        scene._finish_scene(incorrect, "krea2", SOURCE, False)


def test_two_color_palette_respects_quoted_text():
    for source in ("A two-colored print.", "Print in two colours.", "Zweifarbiger Siebdruck."):
        with pytest.raises(ValueError, match="two-color"):
            krea.validate("A monochrome print.", source)
        krea.validate('Two colors. A sign reads "MONOCHROME".', source)


def test_krea2_reference_observes_whole_scene_before_composition():
    with patch.object(scene, "_image_to_base64_jpeg", return_value=("jpeg", 640, 384)), \
            patch.object(scene, "_chat_text", return_value=SOURCE) as chat:
        for role in ("Szene", "Motiv"):
            note = scene._observe_reference("image_1", role, None, "", "url", "model", {}, krea_scene=True)
            assert note["details"] == SOURCE and note["role"] == role
            message = chat.call_args.args[2]["content"]
            assert ("entire visible scene" in message) == (role == "Szene")
            assert "left" in message and "right" in message


def test_preserve_exact_multiline_anchors_and_deduplicate():
    assert krea.normalize("None of the windows are lit.") == "None of the windows are lit."
    assert krea.normalize("(none)") == ""
    text = 'A sign reads "GRÜN_07\nBEST QUALITY".'
    anchor = "<lora:ink_v2:0.6> brush_style"
    result = ref._postprocess_result(
        answer(text, text, anchor + ", Screen print."), "krea2", text, anchor,
    )
    assert result[0] == text + "\n\n" + anchor + ", Screen print."
    assert result[5] == ""
    assert scene._finish_scene("A sign reads 'WALD 07'.", "krea2", 'Sign: "WALD_07"', False) == 'A sign reads "WALD_07".'


def test_preserve_short_sections_and_fallback_input():
    result = ref._postprocess_result(answer("A red square.", "White ground.", "Screen print."),
                                     "krea2", "A red square.", "")
    assert result[0] == "A red square.\n\nWhite ground. Screen print."
    for mode in ("adaptive", "continue"):
        result, calls = refine([answer("A green box.")] * 3, fallback_mode=mode)
        assert result[0] == SOURCE
        assert calls.call_count == 3
    with pytest.raises(RuntimeError, match="visible text"):
        refine([answer("A green box.")] * 3, fallback_mode="strict")


def test_vision_captioner_repair_wraps_seed_without_reencoding_the_image():
    fields = dict(caption=SOURCE, text_seed=SOURCE, tags="fox", report="ok", hiresfix_text="Flat ink.")
    with patch.object(vision, "_image_to_base64_jpeg", return_value=("jpeg", (640, 384), (640, 384))) as encode, \
            patch.object(vision, "_request_ollama_caption", side_effect=["not JSON", json.dumps(fields)]) as post:
        result = vision.OnekoOllamaVisionCaptioner().caption(
            None, ref.DEFAULT_OLLAMA_URL, "vision", "krea2", 0xFFFFFFFFFFFFFFFF, 0.25, 0.9, 30,
            unload_after_run=False,
        )
    assert result[0] == SOURCE
    assert [call.args[4] for call in post.call_args_list] == [0xFFFFFFFFFFFFFFFF, 0]
    encode.assert_called_once()


def test_krea2_captioner_preserves_quoted_seed_and_details():
    fields = dict(caption=SOURCE, text_seed="WALD 07", tags="fox", report="ok", hiresfix_text="Flat ink.")
    result = vision._postprocess_result(fields, "krea2", 1, (640, 384), (640, 384))
    assert result[0] == result[2] == SOURCE
    assert result[4] == "Flat ink."
    assert "krea2" in vision.CAPTION_MODES


def test_reference_preprompt_checks_all_fields_together():
    fields = dict(word_salad="Two red foxes stand on the left.", style_anchor="LoRA_Style",
                  left="", right="A white sign reads 'WALD_07'.", top="", bottom="")
    result = scene._finish_scene(fields, "krea2", SOURCE, False)
    assert result["right"] == 'A white sign reads "WALD_07".'
    assert result["style_anchor"] == "LoRA_Style"
    with pytest.raises(ValueError, match="count"):
        scene._finish_scene("One woman poses.", "krea2", "Two women pose.", False)
