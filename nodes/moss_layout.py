"""Compile Ollama's top-left pixel boxes into MOSS-Image layout prompts.

https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental
"""

import json
import re

from .anima_boots import _MARGIN, _MATERIAL, _masked, reinforce_boot_height
from .anima_details import _EXCLUSION, _full_figure
from .anima_tags import _plain
from .moss_subject import MOSS_QUOTED_PATTERN, single_person


_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "minLength": 1},
        "caption": {"type": "string", "minLength": 1},
        "text": {"type": "string"},
        "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
    },
    "required": ["label", "caption", "text", "bbox"],
    "additionalProperties": False,
}
LAYOUT_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": _ITEM_SCHEMA, "minItems": 1}},
    "required": ["items"],
    "additionalProperties": False,
}


def _validate_canvas(width, height):
    if any(type(n) is not int or n <= 0 or n % 16 for n in (width, height)):
        raise ValueError("MOSS layout width and height must be positive multiples of 16")


def layout_instructions(width, height):
    _validate_canvas(width, height)
    return f"""Return one JSON object with a nonempty items array for a {width} x {height} pixel canvas.
Plan a single scene. Preserve the subject count, identity, attributes and relative positions.
Give each main subject one box. Label each human as "person". Include other distinct objects essential to the composition.
Describe the entire outfit, shoes, gloves, hair and pose in that person's caption. Never split worn pieces or body parts into separate items.
Use any supplied full_body_person_bbox exactly. It includes the head and both feet, with space above and below.
Keep ambient light, weather and the general backdrop in the scene description. Box only distinct objects.
Each item needs a short category label, a concise English caption for that item, text and bbox.
Use text="" except for requested lettering. Copy each allowed string exactly, preserving case,
spaces, punctuation and line breaks. Never invent lettering or repeat it in the item caption.
Use integer pixel edges [x_min, y_min, x_max, y_max] from the top left. X increases rightward,
Y downward. Keep 0 <= x_min < x_max <= {width} and 0 <= y_min < y_max <= {height}."""


def _validate_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
        raise ValueError("MOSS layout bbox must contain four integer pixel edges")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"MOSS layout bbox {box} is empty, inverted or outside {width} x {height}")


def _centered_box(box, width, height):
    x0, y0, x1, y1 = box
    cx, cy = width // 2, height // 2
    return [y0 - cy, x0 - cx, y1 - cy, x1 - cx]


_FULL_BODY_SYNONYM = re.compile(
    r"\b(?:full[ -]figure|whole figure|head[ -]to[ -](?:toes|feet|boots)|full[ -]length illustration)\b"
)
_DISTANCE = r"(?:(?:in|from) the distance|in der ferne)"
_SCENERY = r"(?:mountains?|peaks?|ranges?|hills?|trees?|pines?|forests?|woods|buildings?|city|skyline|roads?|berge?|gipfel|bäume|wald)"
_DISTANT_SCENERY = re.compile(
    rf"\b{_SCENERY}(?: [\w-]+){{0,3}} {_DISTANCE}\b|"
    rf"(?:^|[.\n,;!?] *){_DISTANCE},?(?: [\w-]+){{0,3}} {_SCENERY}\b"
)
_SPECIAL_FRAMING = re.compile(
    r"\b(?:crouch\w*|squat\w*|horizontal pose|arms (?:outstretched|spread)|jumping|"
    rf"(?:distant|tiny|small) (?:figure|person|woman|man)|{_DISTANCE}|"
    r"(?:tiny|small) in (?:the )?frame|extreme wide|long[ -]shot|bust portrait|headshot|"
    r"liegend\w*|kniend\w*|hockend\w*|nahaufnahme|totale)\b"
)
_USER_SCALE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?\s*(?:%|percent|prozent)(?!\s+(?:cotton|wool|leather|silk|linen)\b)|"
    r"(?:half|(?:one|two|three|four|a)[ -](?:thirds?|quarters?|fifths?)|\d+/\d+)"
    r" (?:of )?(?:the )?(?:frame|image|picture|canvas)|(?:hälfte|drittel|viertel) des bildes)"
)
_PERSON = re.compile(
    r"(?:(?:adult|young|elderly|female|male)[ _-])?(?:person|woman|man|girl|boy|human|model|figure)"
    r"(?:[ _#-]*\d+)?", re.I
)
_PIECE = r"(?:jacket|dress|coat|gloves?|shoes?|boots?|skirt|trousers|shirt|pants|hat|scarf|sweater)"
_GARMENT = re.compile(rf"(?:clothing|outfit|garments?|footwear|apparel|(?:[\w-]+ )*{_PIECE})", re.I)
_ATTRIBUTES = re.compile(rf"\b(?:{_MATERIAL}|silk|wool|denim|cotton|lace)\b", re.I)
_COLORS = set("black white grey gray blue red pink rose brown tan green gold silver".split())
_WORN = re.compile(
    r"\b(?:wears?|wearing|dressed in|clad in|outfit|trägt|bekleidet|gekleidet|"
    r"in (?:[\w-]+ ){0,5}(?:boots|shoes|gloves|dress|coat|shirt))\b", re.I,
)
_FOOT_ROOM = re.compile(
    r"\ba broad stretch of (?:snow|ground) (?:fills the foreground )?below (?:the tips of )?both (?:feet|boots)\b", re.I
)
_GROUND_DETAIL = re.compile(r"(?:footprints|tracks|footsteps|ground shadows)", re.I)
_SEPARATE = re.compile(
    r"\b(?:hanger|mannequin|display|rack|shop window|spare|unworn|carrying|holding|hanging|"
    r"beside (?:her|him)|on (?:a|the) (?:ground|floor|bed|chair|table|shelf|bench)|kleiderbügel|schaufenster)\b", re.I
)


def normalize_figure_source(source):
    """Keep earlier MOSS framing synonyms available to the shared Anima helpers."""
    return _FULL_BODY_SYNONYM.sub("full body", _plain(source))


def upright_full_body(source, caption):
    """Share Anima's pose and framing checks, respecting user-specified scale."""
    scene = normalize_figure_source(source)
    prose = _plain(caption)
    if not _full_figure(scene, prose):
        return False
    framing = _EXCLUSION.sub(" ", scene + "\n" + prose)
    return not (_SPECIAL_FRAMING.search(_DISTANT_SCENERY.sub(" ", framing))
                or _USER_SCALE.search(_EXCLUSION.sub(" ", scene)))


def full_body_frame(source, caption, width, height):
    """Return a suggestion only for a clear, upright, single-person full-body scene."""
    if not upright_full_body(source, caption):
        return None
    scene = _plain(source + "\n" + caption)
    # Keep enough room around the entire figure, independent of canvas aspect.
    top, bottom = max(1, round(.08 * height)), min(height - 1, round(.90 * height))
    half = max(1, round(min(.268 * (bottom - top), .42 * width)))
    center = width // 2
    placement = re.search(
        r"\b(?:woman|man|person|girl|boy|figure|frau|mann|she|he)\s+"
        r"(?:(?:stands?|standing|is|positioned|steht)\s+)?(?:(?:on|at|to|in) (?:the )?)?"
        r"(left|right|links|rechts)\b", scene, re.I,
    ) or re.search(
        r"\b(?:on the |at the |im bild )?(left|right|links|rechts)(?: side)?\s*[:,]\s*"
        r"(?:[\w-]+\s+){0,5}(?:woman|man|person|girl|boy|frau|mann)\b", scene, re.I,
    )
    if placement:
        center = round(width * (.25 if placement[1].casefold() in ("left", "links") else .75))
        center = max(half, min(width - half, center))
    return [center - half, top, center + half, bottom]


def _fit_person(person, frame, width, height):
    x0, y0, x1, y1 = person["bbox"]
    # Retain plausible drafts, including off-centre compositions.
    positioned = frame[0] + frame[2] != width
    if (round(.06 * height) <= y0 and y1 <= round(.93 * height) and y1 - y0 >= .72 * height
            and .25 * (y1 - y0) <= x1 - x0 <= .67 * (y1 - y0)
            and (not positioned or abs(x0 + x1 - frame[0] - frame[2]) < width * .25)):
        return
    left, top, right, bottom = frame
    if not positioned and abs(x0 + x1 - width) > width * .25:
        # A bad aspect ratio does not invalidate a deliberate left/right position.
        dx = max(-left, min(width - right, (x0 + x1 - width) // 2))
        left, right = left + dx, right + dx
    person["bbox"] = [left, top, right, bottom]


def _on_person(garment, person):
    """Do not pull a separately positioned garment into the outfit."""
    detail = garment["caption"].strip(" .")
    if re.search(r"\b(?:worn by|on (?:her|his|their) (?:feet|hands|head))\b", detail, re.I):
        return True
    x0, y0, x1, y1 = garment["bbox"]
    left, top, right, bottom = person["bbox"]
    overlap = max(0, min(x1, right) - max(x0, left)) * max(0, min(y1, bottom) - max(y0, top))
    return overlap >= .4 * (x1 - x0) * (y1 - y0)


def _ground_detail(item, caption, height):
    """Keep the text but omit overhead or canvas-sized boxes for scattered ground details."""
    _, top, _, bottom = item["bbox"]
    if "text" in item or (bottom > height // 2 and bottom - top < .9 * height):
        return False
    label = item["label"]
    if label.casefold() not in caption.casefold():
        return False
    return _GROUND_DETAIL.fullmatch(label) or (
        re.fullmatch(r"ice crystals|snowflakes|dust|leaves|petals", label, re.I)
        and re.search(r"\b(?:on|across) the ground\b", item["caption"], re.I)
    )


def _merge_garment(caption, detail):
    """Keep new color and fabric details on the existing garment, away from the framing sentence."""
    if not detail or detail.casefold() in caption.casefold():
        return caption
    pieces = list(re.finditer(rf"\b{_PIECE}\b", detail, re.I))
    if len(pieces) == 1:
        piece = pieces[0]
        text = _masked(caption)
        for matched in re.finditer(rf"\b{piece[0]}\b", text, re.I):
            prefix = text[:matched.start()]
            if _MARGIN.search(prefix):
                continue
            phrase = re.split(r"\b(?:and|over|with|wears?|wearing)\b|[.,;]", prefix, flags=re.I)[-1]
            existing = set(_ATTRIBUTES.findall(phrase.casefold()))
            attrs = _ATTRIBUTES.findall(detail[:piece.start()].casefold())
            # Shaft height is resolved separately from the request, never from a second boot box.
            new = [word for word in dict.fromkeys(attrs) if word not in existing and word != "high"
                   and not (word in _COLORS and existing & _COLORS)]
            if not new:
                return caption
            offset = matched.start()
            return caption[:offset] + " ".join(new) + " " + caption[offset:]
    return caption.rstrip(" .") + ". " + detail + "."


def _plan_single(items, caption, source, parts, width, height, notes):
    people = [item for item in items if _PERSON.fullmatch(item["label"])]
    if len(people) != 1:
        raise ValueError(f"Subject count changed: expected exactly one person box, got {len(people)}")
    person = people[0]
    person["label"] = "person"
    # Check outfit relationships against the original draft before changing any edges.
    scene = MOSS_QUOTED_PATTERN.sub(" ", source + "\n" + caption)
    garments = []
    if _WORN.search(scene) and not _SEPARATE.search(scene):
        garments = [item for item in items if _GARMENT.fullmatch(item["label"]) and "text" not in item
                    and not _SEPARATE.search(item["caption"]) and _on_person(item, person)]
    frame = full_body_frame(source, caption, width, height)
    if frame:
        before = person["bbox"]
        _fit_person(person, frame, width, height)
        if before != person["bbox"]:
            notes.append(f"full-body box adjusted from {before} to {person['bbox']}")
    # The validated foreground already binds the pose and worn details together.
    # Move it intact into the person item instead of introducing the person twice.
    if frame and parts:
        base, foreground, background = parts
        summary = "\n\n".join(filter(None, (base, background)))
        # Snow or ground below the feet is framing guidance. A road is not mentioned by "broad".
        content = _FOOT_ROOM.sub(" ", foreground)
        other_object = any(
            item.get("text") or re.search(rf"(?<!\w){re.escape(item['label'])}(?!\w)", content, re.I)
            for item in items if item is not person and item not in garments
        )
        if (summary and not other_object and single_person(foreground) and not single_person(summary)
                and all(part in caption for part in parts)):
            caption = summary
            person["caption"] = foreground
    if frame:
        for item in list(items):
            if _ground_detail(item, caption, height):
                items.remove(item)
                notes.append("kept misplaced ground detail in scene")
    for garment in garments:
        detail = re.sub(r"\s+(?:worn by (?:the )?(?:person|woman|man|model)|on (?:her|his|their) (?:feet|hands))$",
                        "", garment["caption"].strip(" ."), flags=re.I)
        person["caption"] = _merge_garment(person["caption"], detail)
        items.remove(garment)
    if garments:
        notes.append(f"grouped {len(garments)} worn items with person")
    if not _SEPARATE.search(scene):
        person["caption"] = reinforce_boot_height(source, person["caption"])
    return caption


def fallback_layout(caption, width, height, literals, foreground, frame):
    """Keep the scene intact when no model-proposed object positions can be trusted."""
    canvas = [0, 0, width, height]
    detail = foreground if foreground and foreground in caption else caption
    items = [{
        "label": "person" if frame else "scene",
        "caption": detail,
        "text": "",
        "bbox": frame or canvas,
    }]
    items.extend(
        {"label": "text", "caption": "Visible lettering.", "text": literal, "bbox": canvas}
        for literal in literals
    )
    # The only specific placement here is the locally computed full-body frame.
    # Keep the complete caption and skip the model-draft person regrouping.
    return compile_layout({"items": items}, caption, width, height, literals, source="")


def compile_layout(data, caption, width, height, literals=(), *, source=None, parts=(), notes=None):
    """Validate all draft boxes before applying single-person framing and encoding."""
    _validate_canvas(width, height)
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("MOSS layout needs a scene caption")
    if not isinstance(data, dict) or data.keys() != {"items"} or not isinstance(data["items"], list) or not data["items"]:
        raise ValueError("MOSS layout requires a nonempty items array")

    items = []
    for index, raw in enumerate(data["items"]):
        if not isinstance(raw, dict) or raw.keys() != _ITEM_SCHEMA["properties"].keys():
            raise ValueError(f"MOSS layout item {index} requires label, caption, text and bbox")
        if any(not isinstance(raw[key], str) or not raw[key].strip() for key in ("label", "caption")):
            raise ValueError(f"MOSS layout item {index} needs a nonempty label and caption")
        label = raw["label"].strip()
        text = raw["text"]
        if not isinstance(text, str) or (label.casefold() == "text" and not text):
            raise ValueError(f"MOSS layout item {index} has invalid text")
        item = {"label": label, "caption": raw["caption"].strip()}
        if text:
            item["text"] = text
        _validate_box(raw["bbox"], width, height)
        item["bbox"] = raw["bbox"]
        if item not in items:
            items.append(item)

    if {item["text"] for item in items if "text" in item} != set(literals):
        raise ValueError("MOSS layout visible text is missing, changed or unrequested")
    source = caption if source is None else source
    if single_person(source):
        caption = _plan_single(items, caption, source, parts, width, height, notes if notes is not None else [])
    for item in items:
        item["bbox"] = _centered_box(item["bbox"], width, height)
    return json.dumps({
        "summary": {"caption": caption},
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }, ensure_ascii=False, separators=(",", ":"))
