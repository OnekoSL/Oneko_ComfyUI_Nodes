import pytest

from Oneko_ComfyUI_Nodes.nodes.moss_tags import compile_tags
from tests.test_moss_tags import draft


PINK = ("A cinematic fashion photograph featuring a single elegant adult woman, captured in a full-body "
        "composition from a slightly low camera angle. She wears matching thigh-high winter boots.")
MARGIN = ("Her entire figure occupies about four fifths of the image height. Open space surrounds her head, "
          "and a broad stretch of snow fills the foreground below the tips of both boots.")
FRAME = ("wide shot, negative space, figure occupying only the middle half of the image height, "
         "full body, generous headroom, feet in frame, wide margins above and below, ample ground below both feet")


def test_moss_pink_winter_real_generated_tags_keep_one_person_and_one_pair():
    tags = draft("cinematic fashion photograph, full-body composition, slightly low camera angle, "
                 "elegant adult woman, thigh-high winter boots, satin gloves",
                 quality=["best quality", "highres"], character=["adult woman"])
    result = compile_tags(tags, PINK, PINK + " " + MARGIN)
    assert result == (f"best quality, highres, 1girl, solo, {FRAME}, "
                      "cinematic fashion photograph, slightly low camera angle, elegant adult woman, "
                      "thigh-high winter boots, tall shafts covering thighs, satin gloves")
    assert compile_tags(draft(result), PINK, PINK + " " + MARGIN) == result


def test_moss_tags_replace_tight_crops_and_old_margin_tags_once_across_groups():
    label = 'a sign reading "Wide shot, space above head"'
    tags = draft(f"adult woman on the left, full-body shot, long_shot, space above head, "
                 f"visible ground below both feet, zoomed-out, {label}, winter boots",
                 quality=["best quality", "wide_shot", "cropped_legs"],
                 meta=["highres", "headroom", "generous_headroom", "feet-in-frame", "wide framing"])
    result = compile_tags(tags, PINK + " " + label, PINK)
    assert result == (f"best quality, highres, 1girl, solo, {FRAME}, adult woman on the left, {label}, "
                      "thigh-high winter boots, tall shafts covering thighs")
    assert compile_tags(draft(result), PINK + " " + label, PINK) == result


def test_moss_tags_preserve_a_requested_scale_and_leave_special_poses_alone():
    for instruction in ("occupying 40% of image height", "kneeling", "in the distance"):
        source = f"Full body, one adult woman {instruction}."
        assert compile_tags(draft(f"full body, {instruction}, red coat"), source, source) == (
            f"1girl, solo, adult woman, full body, {instruction}, red coat"
        )


@pytest.mark.parametrize("source", [
    "One woman stands in the foreground. Full body.",
    "One woman, full body, no wide shot.",
    "Eine Frau steht im Vordergrund. Ganzkörperaufnahme.",
])
def test_explicit_foreground_placement_keeps_head_and_foot_room_without_forcing_distance(source):
    out = compile_tags(draft("full body, woman in the foreground, zoomed out, coat"), source, source)
    assert "generous headroom, feet in frame" in out
    assert "woman in the foreground" in out
    assert "zoomed out" not in out
    assert "wide shot" not in out
    assert "middle half" not in out


def test_foreground_detail_or_quoted_text_does_not_override_camera_distance():
    source = PINK + ' Footprints cover the foreground. A sign reads "no wide shot".'
    assert FRAME in compile_tags(draft('footprints, sign reading "no wide shot"'), source, source)


def test_moss_live_character_array_recovers_hair_and_places_features_after_count():
    source = PINK + " She has long flowing platinum-blonde hair, delicate facial features, bright blue eyes and glossy pink lips."
    tags = draft("cinematic fashion photograph, full-body composition, slightly low camera angle, thigh-high winter boots",
                 quality=["best quality", "highres"], character=[
                     "single elegant adult woman with long flowing platinum-blonde hair",
                     "delicate facial features", "bright blue eyes", "glossy pink lips",
                 ])
    assert compile_tags(tags, source, source + " " + MARGIN) == (
        f"best quality, highres, 1girl, solo, {FRAME}, elegant adult woman, "
        "long flowing platinum-blonde hair, delicate facial features, bright blue eyes, glossy pink lips, "
        "cinematic fashion photograph, slightly low camera angle, thigh-high winter boots, tall shafts covering thighs"
    )


def test_moss_character_recovery_keeps_names_and_rejects_unrequested_or_quoted_features():
    source = 'One woman named Mira from Winter Tales has bright blue eyes. Her sign reads "red hair".'
    tags = draft('bright blue eyes, sign reading "red hair", pine trees',
                 character=["mira", "one woman with red hair", "bright blue eyes", "freckled skin"],
                 series=["winter tales"])
    out = compile_tags(tags, source, 'One woman has red hair, bright blue eyes and freckled skin.')
    assert out == 'mira, winter tales, 1girl, solo, woman, bright blue eyes, sign reading "red hair", pine trees'


def test_moss_character_recovery_does_not_duplicate_a_positioned_person():
    source = "One elegant adult woman named Bright Eyes is on the left. She has long red hair."
    tags = draft("adult woman on the left, snow", character=["bright eyes", "one elegant adult woman with long red hair"])
    assert compile_tags(tags, source, source) == "bright eyes, 1girl, solo, long red hair, adult woman on the left, snow"


def test_moss_full_body_filters_conflicting_crop_tags_and_preserves_placement_and_lettering():
    source = PINK + ' On the right a sign reads "close-up, ankle boots".'
    tags = draft('single adult woman on the left, close-up, upper body, feet out of frame, long shot, '
                 'feet in frame, full-body shot, sign reading "close-up, ankle boots" on the right, '
                 'knee-high boots, boots, satin gloves, <lora:custom:0.9>')
    result = compile_tags(tags, source, source)
    assert result == (f'single adult woman on the left, {FRAME}, '
                      'sign reading "close-up, ankle boots" on the right, thigh-high winter boots, tall shafts covering thighs, '
                      'satin gloves, <lora:custom:0.9>')


@pytest.mark.parametrize("requested, generated, wanted", [
    ("thigh-high boots", "snow", "thighhigh boots"),
    ("thigh-high winter boots", "knee-high boots, winter boots", "thigh-high winter boots"),
    ("ankle boots", "black knee-high boots, boots", "ankle black boots"),
    ("thigh-high leather boots", "snow", "thigh-high leather boots"),
    ("knee-high boots", "boots on the left", "knee-high boots on the left"),
    ("over-the-knee boots", "ankle boots, thigh-high stockings", "over-the-knee boots, thigh-high stockings"),
    ("mid-calf boots", "matching knee-high suede boots", "matching mid-calf suede boots"),
])
def test_moss_recovers_or_corrects_one_boot_tag(requested, generated, wanted):
    source = f"One woman stands on the left wearing {requested}. Full body."
    out = compile_tags(draft(generated), source, source)
    assert wanted in out
    assert out.count("boots") == 1


@pytest.mark.parametrize("source", [
    "Two women pose in knee-high boots. Full body.",
    "A woman sits on a wall wearing thigh-high boots. Full body.",
    "One woman in a full-length coat and ankle boots.",
    'One woman near a sign reading "full body, knee-high boots".',
    "One woman in ankle boots. Not a full-body shot.",
    "One man in a wide landscape. Full body, 25% of image height.",
])
def test_moss_keeps_special_and_unclear_framing_unchanged(source):
    out = compile_tags(draft("boots, winter scene"), source, source)
    assert "feet in frame" not in out
    assert "generous headroom" not in out
    assert "zoomed out" not in out
    assert out.endswith("boots, winter scene")


def test_moss_does_not_transfer_stocking_height_to_plain_boots():
    source = "One woman in thigh-high stockings and boots. Full body."
    out = compile_tags(draft("thigh-high stockings, boots"), source, source)
    assert out.endswith("thigh-high stockings, boots")


def test_moss_frame_and_boot_cleanup_accepts_misclassified_meta_tags():
    tags = draft("full body, winter boots, boot prints", meta=["highres", "close-up", "feet in frame", "ankle boots"])
    out = compile_tags(tags, PINK, PINK)
    assert out == (f"highres, 1girl, solo, {FRAME}, adult woman, thigh-high winter boots, "
                   "tall shafts covering thighs, boot prints")


def test_moss_keeps_each_margin_and_shaft_tag_once_and_drops_incorrect_shaft_details():
    tags = draft("open space around head, wide framing, visible ground below both feet, "
                 "tall shafts covering most of her thighs, winter boots, snow")
    assert compile_tags(tags, PINK, PINK).endswith(
        f"{FRAME}, adult woman, thigh-high winter boots, tall shafts covering thighs, snow")
    short = PINK.replace("thigh-high", "knee-high")
    assert compile_tags(tags, short, short).endswith(f"{FRAME}, adult woman, knee-high winter boots, snow")


def test_moss_held_boots_do_not_get_worn_shaft_description():
    source = "One woman holds thigh-high boots. Full body."
    out = compile_tags(draft("holding thigh-high boots, sandals"), source, source)
    assert out.endswith("holding thigh-high boots, sandals")
    assert "tall shafts" not in out


def test_moss_anchored_and_literal_boot_tokens_are_not_extra_footwear():
    source = 'One woman, full body, <lora:thigh-boots:0.9>, sign reading "knee-high boots".'
    out = compile_tags(draft('<lora:thigh-boots:0.9>, sign reading "knee-high boots"'), source, source)
    assert out.endswith('<lora:thigh-boots:0.9>, sign reading "knee-high boots"')
    assert out.count("boots") == 2
    weighted = compile_tags(draft("(thigh-high winter boots:1.2), snow"), PINK, PINK)
    assert weighted.endswith("(thigh-high winter boots:1.2), snow")
    assert weighted.count("boots") == 1
