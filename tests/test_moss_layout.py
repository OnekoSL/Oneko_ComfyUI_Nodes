import json

import pytest

from Oneko_ComfyUI_Nodes.nodes.moss_layout import compile_layout, full_body_frame, layout_instructions, upright_full_body


def draft_item(**changes):
    return {"label": "person", "caption": "An adult in a pink coat.", "text": "",
            "bbox": [176, 224, 800, 864], **changes}


def test_moss_layout_converts_guide_example_and_keeps_original_scene_and_lettering():
    text = "Grüße:  Café_7\n明日 20%"
    scene = f'One person by a sign reading "{text}".\n\nSnow falls.'
    person = draft_item()
    sign = draft_item(label="text", caption="Handwritten sign.", text=text, bbox=[900, 0, 1536, 512])
    prompt = compile_layout({"items": [person, person, sign]}, scene, 1536, 1024, [text])
    assert json.loads(prompt) == {
        "summary": {"caption": scene},
        "items": [
            {"label": "person", "caption": person["caption"], "bbox": [-288, -592, 352, 32]},
            {"label": "text", "caption": sign["caption"], "text": text, "bbox": [-512, 132, 0, 768]},
        ],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    assert person["bbox"] == [176, 224, 800, 864]


def test_moss_layout_keeps_distinct_instances_and_handles_portrait_edges():
    trees = [draft_item(label="tree", caption="Pine.", bbox=box)
             for box in ([0, 0, 512, 1536], [512, 0, 1024, 1536])]
    prompt = compile_layout({"items": trees}, "Two pine trees.", 1024, 1536)
    assert [item["bbox"] for item in json.loads(prompt)["items"]] == [
        [-768, -512, 768, 0], [-768, 0, 768, 512],
    ]


@pytest.mark.parametrize("size", [(0, 512), (512, -16), (513, 512), (512, 513), ("512", 512)])
def test_moss_layout_rejects_bad_dimensions_before_planning_and_compilation(size):
    with pytest.raises(ValueError, match="multiples of 16"):
        layout_instructions(*size)
    with pytest.raises(ValueError, match="multiples of 16"):
        compile_layout({"items": [draft_item()]}, "Portrait.", *size)


@pytest.mark.parametrize("box", [
    None, [0, 20, 50], [0, 20, 50, 60, 70], [-1, 0, 10, 10], [0, 0, 1537, 1024],
    [0, 0, 1536, 1025], [0, 10, 100, 10], [3, 0, 2, 1], [True, 1, 2, 3], [0, 0, 1.5, 2],
])
def test_moss_layout_rejects_bad_boxes_instead_of_changing_positions(box):
    with pytest.raises(ValueError, match="bbox"):
        compile_layout({"items": [draft_item(bbox=box)]}, "Portrait.", 1536, 1024)


@pytest.mark.parametrize("items", [
    [], {}, [None], [{}], [draft_item(label=" ")], [draft_item(caption=2)],
    [draft_item(text=None)], [draft_item(label="text")], [draft_item(extra="unsupported")],
])
def test_moss_layout_rejects_invalid_items(items):
    with pytest.raises(ValueError):
        compile_layout({"items": items}, "Portrait.", 1536, 1024)


@pytest.mark.parametrize("text,allowed", [
    ("", ["OPEN"]), ("open", ["OPEN"]), ("A B", ["A\nB"]), ("OPEN", []), ("OPEN", ["OPEN", "STOP"]),
])
def test_moss_layout_rejects_missing_changed_or_extra_lettering(text, allowed):
    with pytest.raises(ValueError, match="visible text"):
        compile_layout({"items": [draft_item(text=text)]}, "Sign.", 1536, 1024, allowed)


def test_pink_winter_repairs_landscape_box_and_groups_outfit_without_echoing_it():
    parts = ("A full-body fashion photograph.",
             "A single elegant adult woman stands wearing a pink coat, rose dress and winter boots.",
             "Footprints in fresh snow. A pine forest behind her.")
    scene = "\n\n".join(parts)
    original = draft_item(bbox=[250, 300, 1400, 980])
    clothing = draft_item(label="clothing", caption="Rose dress worn by the person.")
    footwear = draft_item(label="footwear", caption="Winter boots.")
    coat = draft_item(label="pink coat", caption="Pink coat.")
    sky = draft_item(label="footprints", caption="Fresh footprints.", bbox=[924, 61, 1000, 450])
    tree = draft_item(label="tree", caption="Tall pine.", bbox=[0, 0, 410, 924])
    notes = []
    data = {"items": [original, clothing, footwear, coat, sky, tree]}
    prompt = json.loads(compile_layout(data, scene, 1536, 1024, parts=parts, notes=notes))
    assert prompt["summary"]["caption"] == parts[0] + "\n\n" + parts[2]
    person, pine = prompt["items"]
    assert person["caption"] == parts[1]
    assert person["bbox"] == [-430, -225, 410, 225]
    assert pine["bbox"] == [-512, -768, 412, -358]
    assert original["bbox"] == [250, 300, 1400, 980]
    assert any("adjusted" in note for note in notes)
    assert any("grouped 3" in note for note in notes)


@pytest.mark.parametrize("size", [(1536, 1024), (1024, 1536), (1024, 1024), (512, 2048), (16, 16)])
@pytest.mark.parametrize("position", ["on the left", "on the right", "in the center"])
def test_adjusted_figure_stays_in_frame_and_on_its_side(size, position):
    w, h = size
    scene = f"A full-length photo. One woman stands {position}."
    raw = draft_item(bbox=[0, 0, w, h])
    y0, x0, y1, x1 = json.loads(compile_layout({"items": [raw]}, scene, w, h))["items"][0]["bbox"]
    assert -h // 2 < y0 < y1 < h // 2
    assert -w // 2 <= x0 < x1 <= w // 2
    assert x1 - x0 < y1 - y0
    if "left" in position:
        assert x0 + x1 < 0
    elif "right" in position:
        assert x0 + x1 > 0
    else:
        assert x0 == -x1


@pytest.mark.parametrize("scene", [
    "One woman sits on a sofa, full body.", "One man lying on a rug, full body.",
    "A woman in the distance, full body.", "A close-up of one woman.",
    'A portrait of one person holding a sign reading "full body".',
    "Two men in full-length coats.", "A full-body photograph of one woman and one man.",
    "Eine Frau sitzt im Schnee, Ganzkörperaufnahme.",
    "A woman in a bust portrait wearing a full-length coat.",
    "Portrait of one woman. No full-body shot.",
    "A woman in a full-length dress.",
    "One woman wearing a full-body suit.", "Eine Frau im Ganzkörperanzug.",
    "One woman, no full body.", "One woman, long shot, full body.",
    "One man fills the frame, full body.", "One woman, full body, 50% of the image height.",
    "Full body, one man swimming.", "Full body, one woman on each side.",
    "One woman, long shot.", "One woman holds a sign marked 'full body'.",
])
def test_other_compositions_do_not_force_a_tall_box(scene):
    assert not upright_full_body(scene, scene)
    assert full_body_frame(scene, scene, 1536, 1024) is None


def test_valid_full_body_box_and_printed_clothing_are_unchanged():
    scene = 'A full-body portrait of one woman wearing a shirt reading "WINTER".'
    person = draft_item(bbox=[518, 90, 1018, 930])
    shirt = draft_item(label="shirt", text="WINTER", caption="White T-shirt.")
    result = json.loads(compile_layout({"items": [person, shirt]}, scene, 1536, 1024, ["WINTER"]))
    assert result["items"][0]["bbox"] == [-422, -250, 418, 250]
    assert result["items"][1]["text"] == "WINTER"


def test_separate_clothing_and_multiple_people_are_not_merged():
    coat = draft_item(label="coat", caption="A coat on a hanger.")
    woman = draft_item()
    man = draft_item(label="man", caption="A man in blue.", bbox=[920, 30, 1400, 985])
    for people, caption in [([woman], "One woman wearing a dress beside a coat on a hanger."),
                            ([woman, man], "One woman and one man wearing coats. Full body.")]:
        data = {"items": [*people, coat]}
        result = json.loads(compile_layout(data, caption, 1536, 1024))
        assert len(result["items"]) == len(data["items"])
        assert result["items"][0]["bbox"] == [-288, -592, 352, 32]


def test_incomplete_or_duplicate_single_person_layout_needs_a_retry():
    scene = "One woman, full body."
    for items in [[draft_item(label="coat")], [draft_item(), draft_item(label="woman", caption="Another.")]]:
        with pytest.raises(ValueError, match="Subject count changed"):
            compile_layout({"items": items}, scene, 1536, 1024)


def test_leading_placement_and_independent_objects_survive_person_repair():
    parts = ("Full-body photo.", "On the left, one woman wears a coat. A red car rests beside her.", "Snow.")
    scene = "\n\n".join(parts)
    person = draft_item(bbox=[0, 0, 1536, 1024])
    car = draft_item(label="car", caption="A red car.", bbox=[792, 300, 1500, 876])
    separate = draft_item(label="boots", caption="Blue boots.", bbox=[1300, 900, 1480, 1010])
    data = {"items": [person, car, separate]}
    result = json.loads(compile_layout(data, scene, 1536, 1024, parts=parts))
    assert result["summary"]["caption"] == scene
    assert result["items"][0]["bbox"][3] < 0
    assert [item["label"] for item in result["items"]] == ["person", "car", "boots"]


def test_full_height_footprints_stay_in_the_summary_and_low_ground_details_keep_their_box():
    scene = "One woman stands in snow, full body. Footprints and ice crystals in the foreground."
    person = draft_item()
    tall = draft_item(label="footprints", caption="Scattered tracks.", bbox=[290, 0, 1536, 1024])
    low = draft_item(label="ice crystals", caption="Ice on the ground.", bbox=[10, 810, 1500, 1010])
    result = json.loads(compile_layout({"items": [person, tall, low]}, scene, 1536, 1024))
    assert [item["label"] for item in result["items"]] == ["person", "ice crystals"]
    assert "Footprints" in result["summary"]["caption"]


def test_full_body_margins_survive_caption_reinforcement_and_repair_tight_edges():
    source = "Full body, one woman stands on the left. No close-up."
    caption = "Her entire figure occupies three quarters of the image height."
    frame = full_body_frame(source, caption, 1536, 1024)
    assert upright_full_body(source, caption)
    assert frame == [159, 82, 609, 922]
    for box in ([159, 62, 609, 992], frame):
        data = {"items": [draft_item(bbox=box)]}
        result = json.loads(compile_layout(data, caption, 1536, 1024, source=source))
        assert result["items"][0]["bbox"] == [-430, -609, 410, -159]


@pytest.mark.parametrize("boots", ["ankle boots", "boots", "thigh-high boots with tall shafts covering most of her thighs"])
def test_moss_layout_restores_single_pair_of_worn_boots_without_echoing_height(boots):
    source = "A full-body photo of one woman wearing thigh-high boots."
    person = draft_item(caption=f"One woman wears {boots}.", bbox=[518, 90, 1018, 930])
    extra = draft_item(label="boots", caption="Knee-high boots.", bbox=[650, 625, 925, 900])
    result = json.loads(compile_layout({"items": [person, extra]}, source, 1536, 1024))
    assert len(result["items"]) == 1
    assert result["items"][0]["caption"] == "One woman wears thigh-high boots with tall shafts covering most of her thighs."


def test_pink_winter_keeps_reinforced_foreground_and_foot_room_on_one_person():
    source = "A full-body photograph of one woman wearing thigh-high winter boots in pink snow."
    foreground = (
        "One woman wears a pink coat and thigh-high winter boots with tall shafts covering most of her thighs. "
        "Her entire figure occupies about four fifths of the image height. Open space surrounds her head, "
        "and a broad stretch of snow fills the foreground below the tips of both boots."
    )
    parts = ("A full-body fashion photograph.", foreground, "Pine trees frame the winter road.")
    person = draft_item(bbox=[150, 45, 1360, 1000])
    extra = draft_item(label="boots", caption="Knee-high boots on her feet.", bbox=[650, 625, 925, 900])
    data = {"items": [person, extra]}
    result = json.loads(compile_layout(data, "\n\n".join(parts), 1536, 1024, source=source, parts=parts))
    assert result["summary"]["caption"] == parts[0] + "\n\n" + parts[2]
    assert result["items"] == [{"label": "person", "caption": foreground, "bbox": [-430, -225, 410, 225]}]


@pytest.mark.parametrize("surface", ["snow", "ground"])
def test_framing_only_surface_and_road_boxes_do_not_duplicate_the_woman(surface):
    source = "A full-body photograph of one woman wearing boots."
    foreground = (
        "One woman stands wearing winter boots. Open space surrounds her head, "
        f"and a broad stretch of {surface} fills the foreground below the tips of both boots."
    )
    parts = ("A fashion photograph.", foreground, "A winding road runs between pine trees.")
    items = [
        draft_item(bbox=[543, 82, 993, 922]),
        draft_item(label=surface, caption="Footprints.", bbox=[0, 758, 1536, 1024]),
        draft_item(label="road", caption="Winding road.", bbox=[390, 400, 1536, 750]),
        draft_item(label="pine trees", caption="Dense pines.", bbox=[280, 0, 1536, 400]),
    ]
    result = json.loads(compile_layout({"items": items}, "\n\n".join(parts), 1536, 1024, source=source, parts=parts))
    assert result["summary"]["caption"] == parts[0] + "\n\n" + parts[2]
    assert result["items"][0]["caption"] == foreground
    assert [item["label"] for item in result["items"]] == ["person", surface, "road", "pine trees"]


@pytest.mark.parametrize("scenery", [
    "Snowy mountain peaks rise in the distance.", "Trees recede in the distance.",
    "In the distance, mountains rise above a valley.", "In der Ferne stehen Bäume.",
])
def test_distant_scenery_does_not_change_foreground_scale(scenery):
    source = "A full-body photograph of one woman wearing boots."
    assert upright_full_body(source, source + " " + scenery)
    assert not upright_full_body("One woman stands in the distance, full body.", scenery)


def test_garment_boxes_preserve_unique_color_and_fabric_without_repeating_clothes():
    source = "A full-body photograph of one woman wearing a coat and thigh-high boots."
    person = draft_item(caption="One woman wears a pink coat and boots.", bbox=[518, 90, 1018, 930])
    boots = draft_item(label="boots", caption="Black knee-high leather boots.", bbox=[650, 625, 925, 900])
    coat = draft_item(label="coat", caption="A pink wool coat.", bbox=[640, 200, 980, 600])
    result = json.loads(compile_layout({"items": [person, boots, coat]}, source, 1536, 1024))
    assert len(result["items"]) == 1
    assert result["items"][0]["caption"] == (
        "One woman wears a pink wool coat and black thigh-high leather boots with tall shafts covering most of her thighs."
    )
