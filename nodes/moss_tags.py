"""Model-facing tag and negative conventions for MOSS-Image-Base."""

import re

from .anima_boots import _BEFORE, _MARGIN, _MATERIAL, _after_boot, _masked, boot_height
from .moss_caption import _SEPARATE_PAIR
from .moss_layout import upright_full_body
from .moss_subject import MOSS_QUOTED_PATTERN, person_counts, single_person


GUIDE_NEGATIVE = ("nsfw", "worst quality", "bad anatomy", "watermark", "jpeg artifact")
TAG_GROUPS = ("quality", "score", "meta", "year", "character", "series", "artist", "general")
TAG_SCHEMA = {
    "type": "object",
    "properties": {
        group: (
            {"type": "string"} if group == "general"
            else {"type": "array", "items": {"type": "string", "minLength": 1}}
        )
        for group in TAG_GROUPS
    },
    "required": list(TAG_GROUPS),
    "additionalProperties": False,
}
TAG_INSTRUCTIONS = """Convert the given scene into compact English image tags.
Return a JSON object. Use arrays for quality, score, meta, year, character, series
and artist. The general field is ONE comma-separated tag string, not a sentence.
Use [] for absent categories. Use best quality and
highres when appropriate. Keep score, year, named character, series and artist empty
unless provided in the source. Prefix artist names with @. Keep fixed triggers intact.
Only proper names belong in character and series. In general, include the exact subject
counts, attributes, actions, placements, setting, light and colors. Attach each required
side (left or right) directly to the corresponding subject tag. Describe each subject
only once. Never append separate left: or right: fields. Separate every short tag with
a comma. Split subject, action, pose, clothing, expression, objects, setting and
lighting into individual tags, usually 1-4 words each. Keep each inscription in double
quotes, preserving spelling, punctuation and line breaks. No headings or prose."""

# Redirect recognizable tags even if the model puts them in the wrong array.
_SPECIAL_TAGS = {
    "quality": re.compile(r"(?:masterpiece|(?:best|great|good|normal|low|worst)[ _]quality)", re.I),
    "score": re.compile(r"score[ _]\d+(?:[ _]up)?", re.I),
    "meta": re.compile(r"(?:highres|absurdres|official art|anime screenshot)", re.I),
    "year": re.compile(r"year[ _]\d{4}", re.I),
    "artist": re.compile(r"@.+"),
}


def guide_negative(negative):
    terms = list(GUIDE_NEGATIVE)
    seen = set(terms)
    # Keep commas inside user-specified, quoted exclusions intact.
    for term in re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', negative):
        term = term.strip()
        if term and term.casefold() not in seen:
            terms.append(term)
            seen.add(term.casefold())
    return ", ".join(terms)


_REGION_LABEL = re.compile(r"^(left|right|top|bottom)(?: side)?\s*:\s*(.+)$", re.I | re.S)
_TAG_PART = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|“[^”]*”|„[^“]*“|,', re.S)


def _general_tags(value):
    """Split CSV-style model output without splitting any inscription."""
    start = 0
    for match in _TAG_PART.finditer(value):
        if match.group() == ",":
            yield value[start:match.start()]
            start = match.end()
    if value[start:].strip():
        yield value[start:]


def _merge_region_echoes(tags):
    """Some models repeat an already positioned subject under a direction label."""
    output = [tag for tag in tags if not _REGION_LABEL.match(tag)]
    for tag in tags:
        if match := _REGION_LABEL.match(tag):
            side, detail = match.groups()
            direction = re.compile(rf"\b{side}\b", re.I)
            if any(direction.search(item) and detail.casefold() in item.casefold() for item in output):
                continue
            output.append(detail if direction.search(detail) else f"{detail} on the {side}")
    return output


_SINGLE_TAG = {"woman": "1girl", "girl": "1girl", "man": "1boy", "boy": "1boy", "person": "one person"}
_GENERAL_PERSON_TAGS = {*_SINGLE_TAG, *_SINGLE_TAG.values(), "solo", "adult woman", "adult man"}
_ADULT = re.compile(r"\b(?:adult[ _](?:woman|man)|erwachsene[rn]? (?:frau|mann))\b", re.I)
_APPEARANCE = re.compile(r"(?:[\w-]+ ){1,6}(?:hair|facial features|eyes|lips|eyebrows|eyelashes|skin)")


def _character_details(tag, subject, scene):
    """Gemma sometimes joins a generic subject and hair from separate sentences."""
    person, _, detail = tag.casefold().replace("_", " ").rpartition(" with ")
    if not subject or not _APPEARANCE.fullmatch(detail):
        return None
    if person:
        person = re.sub(r"^(?:(?:an?|one|single) )+", "", person)
        if not re.fullmatch(rf"(?:[\w-]+ ){{0,3}}{subject}", person):
            return None
    elif re.search(rf"\b(?:named|called|character|name)\s*[:=]?\s*{re.escape(detail)}\b", scene):
        return None
    # Check each fragment against unquoted user input. An invented attribute
    # in the generated caption is not evidence for a new tag.
    return [part for part in (person, detail) if part and re.search(rf"\b{re.escape(part)}\b", scene)]


def _single_person_tags(tags, source, caption):
    """Keep the original count explicit without splitting a positioned subject."""
    subject = single_person(source)
    if not subject:
        return tags
    count = _SINGLE_TAG[subject]
    if caption and _SINGLE_TAG.get(single_person(caption)) != count:
        return tags

    # Check before inserting a count. Otherwise e.g. "1girl, ... 2girls" could
    # hide a bad model response from the refiner's count check and repair pass.
    for kind, counts in person_counts(*tags).items():
        if any(n != 1 for n in counts):
            raise ValueError("Subject count changed: expected one person")
        if (kind, count) in {("male", "1girl"), ("female", "1boy")}:
            raise ValueError("Keep the requested person in the general tags")

    # Gemma can supply "adult woman" as a character and "elegant adult
    # woman" in general. Keep the more specific tag, including any placement.
    plain_tags = [MOSS_QUOTED_PATTERN.sub(" ", tag).casefold().replace("_", " ") for tag in tags]
    opposite = {"1girl": r"(?:man|boy|male)", "1boy": r"(?:woman|girl|female)"}.get(count)
    if opposite and any(re.fullmatch(r"(?:(?:young|adult|elderly|single) )?" + opposite, tag)
                        for tag in plain_tags):
        raise ValueError("Keep the requested person in the general tags")
    redundant = {
        label for label in (subject, f"adult {subject}")
        if label in plain_tags and any(tag != label and re.search(rf"\b{label}\b", tag) for tag in plain_tags)
    }
    tags = [tag for tag, plain in zip(tags, plain_tags) if plain not in redundant]

    # 1girl/1boy are count tags. Retain the requested adult descriptor, even
    # if Ollama omitted it or put it only in the caption.
    if _ADULT.search(MOSS_QUOTED_PATTERN.sub(" ", source)) and not any(
        re.search(r"\badult\b", tag) for tag in plain_tags
    ):
        tags = [tag for tag in tags if tag.casefold() != subject]
        described = any(tag != subject and re.search(rf"\b{subject}\b", tag) for tag in plain_tags)
        tags.insert(0, "adult" if described else f"adult {subject}")

    details = [tag for tag in tags if tag.casefold() not in {count, "solo"}]
    if person_counts(*details):
        # e.g. "single adult woman on the left" already carries the count.
        return tags

    if subject == "person":
        details = [tag for tag in details if tag.casefold() != "person"]
    return [count, "solo", *details]


# Use distance cues only when the brief leaves camera distance open. A mention
# of snow, footprints or other foreground detail does not position the person.
_WIDE_VIEW = ("wide shot", "negative space", "figure occupying only the middle half of the image height")
_FRAME_TAGS = ("full body", "generous headroom", "feet in frame", "wide margins above and below",
               "ample ground below both feet")
_NEAR_CAMERA = re.compile(
    r"\b(?:(?:woman|man|person|girl|boy|figure|subject|she|he|frau|mann|figur) "
    r"(?:(?:stands?|standing|is|poses?|steht|ist) )?(?:in the foreground|im vordergrund)|"
    r"(?:near|close to) (?:the )?camera|nah an der kamera|large in (?:the )?frame|"
    r"(?:no|not|avoid|kein\w*|nicht) (?:an? )?(?:extreme )?(?:wide shot|zoomed out|totale))\b"
)
_OTHER_FRAMING = re.compile(
    r"full ?(?:body|length|figure)(?: (?:shot|composition|view|framing))?|long shot|zoomed out|"
    r"wide framing|headroom|(?:open )?space (?:above|around) (?:the )?head|visible ground below both feet|"
    r"close ?up|upper body|waist up|(?:medium|cowboy) shot|"
    r"cropped(?: (?:legs|feet|head))?|(?:feet|head) out of frame"
)
_BOOT_MODIFIERS = re.compile(rf"(?:\b(?:matching|{_MATERIAL})[ -])*$", re.I)
_BOOT = re.compile(r"\bboots?\b(?![ -](?:prints?|tracks?|marks?|laces?|soles?|tips?|heels?|shafts?)\b)", re.I)
_TALL_SHAFTS = re.compile(r"tall shafts covering (?:most of )?(?:(?:her|his|their) )?thighs", re.I)


def _boot_tags(tags, source):
    """Keep the color and material while combining tags for the same pair."""
    scene = _masked(re.sub(r"<[^>]*>", " ", source))
    height = boot_height(scene)
    if not height or _SEPARATE_PAIR.search(scene):
        return tags
    if any(tag.startswith(("(", "[")) and _BOOT.search(_masked(tag)) for tag in tags):
        return tags
    result, modifiers, index = [], [], None
    left = right = ""
    for tag in tags:
        if _TALL_SHAFTS.fullmatch(tag):
            continue
        plain = _masked(tag)
        boot = _BOOT.search(plain)
        if not boot or _MARGIN.search(plain[:boot.start()]) or tag.startswith(("<", "(", "[")):
            result.append(tag)
            continue
        prefix = plain[:boot.start()]
        if before := _BEFORE.search(prefix):
            start, end = before.span(before.lastgroup)
            prefix = prefix[:start] + prefix[end:].lstrip(" -")
        # Leave attached directions, actions and lettering in their original tag.
        words = _BOOT_MODIFIERS.search(prefix)
        after = _after_boot(plain, boot.end())
        stop = after.end() if after else boot.end()
        if words.start() or stop < len(tag):
            if left or right:
                raise ValueError("Combine repeated descriptions of the same boots into one tag")
            left, right = tag[:words.start()], tag[stop:]
            index = len(result)
        elif index is None:
            index = len(result)
        modifiers.extend(words[0].strip().split())
    if re.search(r"\bwinter[ -]?boots?\b|\bwinterstiefeln?\b", scene, re.I):
        modifiers.append("winter")
    if index is None:
        # Ollama omitted the garment. Recover only descriptors tied directly to it.
        for boot in _BOOT.finditer(scene):
            if marker := _BEFORE.search(scene[:boot.start()]):
                modifiers.extend(scene[marker.end(marker.lastgroup):boot.start()].strip(" -").split())
                break
    words = list(dict.fromkeys(word.casefold() for word in modifiers))
    label = "thighhigh" if height == "thigh-high" and not words else height
    if "matching" in words:
        words.remove("matching")
        label = "matching " + label
    garment = " ".join((label, *words, "boots"))
    position = index if index is not None else len(result)
    result.insert(position, left + garment + right)
    if height == "thigh-high" and not left and not right:
        result.insert(position + 1, "tall shafts covering thighs")
    return result


def _is_framing(tag):
    """Recognize whole framing tags, leaving named subjects and lettering intact."""
    plain = re.sub(r"[\s_-]+", " ", tag.casefold())
    return plain in _FRAME_TAGS or plain in _WIDE_VIEW or bool(_OTHER_FRAMING.fullmatch(plain))


def _frame_tags(tags, source):
    details = [tag for tag in tags if not _is_framing(tag)]
    details = _boot_tags(details, source)
    insert = details.index("solo") + 1 if "solo" in details else 1
    wide = () if _NEAR_CAMERA.search(MOSS_QUOTED_PATTERN.sub(" ", source.casefold())) else _WIDE_VIEW
    details[insert:insert] = wide + _FRAME_TAGS
    return details


def compile_tags(data, source, caption=""):
    if not isinstance(data, dict) or data.keys() != TAG_SCHEMA["properties"].keys():
        raise ValueError("MOSS tags require all eight category arrays")
    groups = {key: [] for key in TAG_GROUPS}
    seen = set()
    normalized_source = source.casefold().replace("_", " ")
    scene = MOSS_QUOTED_PATTERN.sub(" ", normalized_source)
    subject = single_person(scene)
    recovered = []
    frame = upright_full_body(source, caption)
    for key in TAG_GROUPS:
        tags = data[key]
        if key == "general" and isinstance(tags, str):
            tags = list(_general_tags(tags))
        if not isinstance(tags, list):
            raise ValueError(f"MOSS tag category {key} must be an array")
        if key == "general" and recovered:
            # Keep the original subject and its placement if already supplied.
            if any(re.search(rf"\b{subject}\b", MOSS_QUOTED_PATTERN.sub(" ", str(tag)), re.I) for tag in tags):
                recovered = [part for part in recovered if not part.endswith(subject)]
            tags = [*recovered, *tags]
        for value in tags:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"MOSS tag category {key} contains an empty or invalid tag")
            tag = value.strip()
            unquoted = MOSS_QUOTED_PATTERN.sub("", tag)
            # A long phrase can describe a single spatial relationship. Reject
            # prose in place of the entire tag list, not an individual relation.
            if "," in unquoted or (key == "general" and len(tags) == 1 and len(unquoted.split()) > 12):
                raise ValueError("Split the general scene into short tags separated by commas. Use one tag per concept.")
            group = next((name for name, rx in _SPECIAL_TAGS.items() if rx.fullmatch(tag)), key)
            if group == "character":
                details = _character_details(tag, subject, scene)
                if details is not None:
                    recovered.extend(details)
                    continue
            if frame and group in ("quality", "meta") and (_is_framing(tag) or _BOOT.search(unquoted)):
                group = "general"
            if group in ("character", "series") and tag.casefold().replace("_", " ") not in normalized_source:
                # Generic people and locations belong to the scene. The model
                # sometimes echoes them here as if they were proper names.
                continue
            if group != "artist" and tag.casefold().replace("_", " ") in _GENERAL_PERSON_TAGS:
                # Count markers can arrive in meta/character. Normalize before
                # deduplication so the general list gets exactly one copy.
                group = "general"
            if group == "artist":
                tag = "@" + tag.lstrip("@").strip()
            if group in ("artist", "year", "score"):
                token = tag.lstrip("@").casefold().replace("_", " ")
                if not token or not re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", normalized_source):
                    continue
            identity = tag if '"' in tag else tag.casefold()
            if identity not in seen:
                groups[group].append(tag)
                seen.add(identity)
    groups["general"] = _merge_region_echoes(groups["general"])
    if not groups["general"]:
        raise ValueError("MOSS tags are missing the general scene tags")
    groups["general"] = _single_person_tags(groups["general"], source, caption)
    if frame:
        groups["general"] = _frame_tags(groups["general"], source)
    return ", ".join(tag for key in TAG_GROUPS for tag in groups[key])
