"""Resolve the shaft height of boots without borrowing a nearby garment's length."""

import re

from .anima_tags import _LITERAL, _describes_separately
from .moss_subject import has_uncounted_people, person_counts, single_person


_EXCLUDED = re.compile(
    r"\b(?:no|not|without|avoid|exclude|instead of|rather than|kein\w*|nicht|ohne|statt|anstatt)\b"
    r"(?:(?!\b(?:but|sondern|aber|stattdessen)\b)[^,;.!?\n])*", re.I,
)
_BOOT = re.compile(r"\bboots?\b|stiefeln?\b|stiefeletten?\b", re.I)
_MARGIN = re.compile(
    r"\b(?:below|beneath|under) (?:(?:the )?(?:tips|toes|soles) of )?(?:both |the |her |his |their )*$", re.I,
)
_CHOICE = re.compile(r"(?:\s+(?:and|or|und|oder)\s+|\s*[/,]\s*)$", re.I)
_MATERIAL = (
    r"winter|snow|leather|patent|suede|rubber|satin|velvet|faux|fur|lined|heeled|platform|high|"
    r"black|white|grey|gray|blue|red|pink|rose|brown|tan|green|gold|silver|dark|light|"
    r"(?:wild|lack)?leder|gummi|fell|schnee|(?:schwarz|weiß|rot|braun|rosa|pink)e?[nr]?"
)


def _alternatives(**patterns):
    return "|".join(f"(?P<{key}>{pattern})" for key, pattern in patterns.items())


_HEIGHT = _alternatives(
    thigh_high=r"(?:mid[ -]?)?thigh(?:[ -]?(?:high|length))?|(?:ober)?schenkel[ -]?(?:hoch|hohe[rns]?|$)",
    over_the_knee=r"(?:over|above)[ -]?(?:the[ -]?)?knees?|otk|(?:über|ueber)[ -]?knie",
    knee_high=r"knee[ -]?(?:high|length)|knie[ -]?(?:hoch|hohe[rns]?|lang\w*|$)",
    mid_calf=r"mid[ -]?calf|calf[ -]?(?:high|length)|waden[ -]?(?:hoch|hohe[rns]?|lang\w*)",
    ankle=r"ankle(?:[ -]?(?:high|length))?|kn(?:ö|oe)chel[ -]?(?:hoch|hohe[rns]?|$)",
)
# A whitelist keeps "thigh-high stockings and boots" from assigning the
# stockings' height to the boots. German compound nouns can end in -stiefel.
_BEFORE = re.compile(rf"\b(?:{_HEIGHT})(?:[ -](?:{_MATERIAL})){{0,5}}[ -]?$", re.I)
_FABRIC = re.compile(r"(?:\b(?:winter|snow|suede|leather|patent|rubber) ){1,3}$", re.I)
_ENDPOINT = _alternatives(
    thigh_high=r"(?:mid[ -]?)?thighs?(?:, well above the knees)?|(?:mitte (?:des |der )?)?oberschenkel[ns]?",
    over_the_knee=r"(?:well |just )?(?:above|over|über) (?:(?:the|her|his|their|die|dem) )?kn(?:ees?|ie)",
    knee_high=r"knees?|knie(?:n)?",
    mid_calf=r"mid[ -]?calf|wadenmitte|mitte der waden?",
    ankle=r"ankles?|kn(?:ö|oe)cheln?",
)
_AFTER = re.compile(
    r",? +(?:(?:that|which|die) )?(?=(?:reach|extend|end|ris|up to|to |at |bis |über |above |over |well above))"
    r"(?:(?:reach(?:ing)?|extend(?:ing)?|end(?:ing)?|rise|rising) )?"
    r"(?:(?:up )?(?:to|at|bis(?: zu[rm]?)?) )?(?:(?:the|her|his|their|den) )?"
    rf"(?:{_ENDPOINT})\b(?: reichen)?", re.I,
)
_PREDICATE = re.compile(rf" (?:are|sind) (?:{_HEIGHT})\b", re.I)
_TALL_SHAFTS = re.compile(r" with tall shafts covering most of (?:her|his|their) thighs\b", re.I)
_CLARIFY = {
    "thigh-high": "reaching to mid-thigh, well above the knees",
    "over-the-knee": "reaching above the knees",
    "knee-high": "reaching to the knees",
    "mid-calf": "reaching to mid-calf",
    "ankle": "ending at the ankles",
}


def _masked(text):
    """Keep offsets into the original for editing without touching lettering."""
    text = re.sub(r"[‐‑–—]", "-", str(text)).replace("_", " ")
    for pattern in (_LITERAL, _EXCLUDED):
        text = pattern.sub(lambda m: "#" * len(m[0]), text)
    return text


def _label(match):
    return match.lastgroup.replace("_", "-")


def _after_boot(text, position):
    return _AFTER.match(text, position) or _PREDICATE.match(text, position)


def boot_height(text):
    """Return one unambiguous English height label or an empty string."""
    text = _masked(text)
    heights = set()
    for boot in _BOOT.finditer(text):
        if before := _BEFORE.search(text[:boot.start()]):
            heights.add(_label(before))
            if join := _CHOICE.search(text[:before.start()]):
                if alternative := _BEFORE.search(text[:join.start()]):
                    heights.add(_label(alternative))
        if after := _after_boot(text, boot.end()):
            heights.add(_label(after))
        if boot[0].lower().startswith("stiefelette"):
            heights.add("ankle")
    return heights.pop() if len(heights) == 1 else ""


def reinforce_boot_height(source, prose):
    """Clarify one pair already present in English prose. Never add a new pair."""
    height = boot_height(source)
    if not height or not prose:
        return prose
    scene, text = _masked(source), _masked(prose)
    # A definite reference ("the woman") is safe when it points back to the
    # single person from the request. Any other people make attribution unsafe.
    person = single_person(scene)
    body = re.sub(rf"\bthe {person}\b", f"one {person}", text, flags=re.I) if person else text
    for value in (scene, body):
        if _describes_separately(value.casefold()):
            return prose
        if not single_person(value) and (has_uncounted_people(value) or person_counts(value)):
            return prose
    boots = [b for b in _BOOT.finditer(text) if b[0].lower() == "boots" and not _MARGIN.search(text[:b.start()])]
    if len(boots) != 1:
        return prose
    boot = boots[0]
    before = _BEFORE.search(text[:boot.start()])
    after = _after_boot(text, boot.end())
    shafts = _TALL_SHAFTS.match(text, boot.end())
    if shafts and height == "thigh-high" and (not before or _label(before) == height):
        return prose
    if after and _label(after) == height and (not before or _label(before) == height) and (
        height != "thigh-high" or "well above the knees" in after[0].lower()
    ):
        return prose

    if before:
        start, end = before.span(before.lastgroup)
        descriptor = prose[start:end] if _label(before) == height else height
    else:
        material = _FABRIC.search(text[:boot.start()])
        start = end = material.start() if material else boot.start()
        descriptor = height + " "
    tail = prose[(after or shafts or boot).end():]
    clarification = _CLARIFY[height]
    comma = ""
    if after and re.match(r" (?:are|reach|extend|end|rise) ", after[0], re.I):
        clarification = clarification.replace("reaching", "reach").replace("ending", "end")
    elif height == "thigh-high" and person:
        pronoun = {"woman": "her", "girl": "her", "man": "his", "boy": "his"}.get(person, "their")
        clarification = f"with tall shafts covering most of {pronoun} thighs"
    elif height == "thigh-high" and tail.lstrip()[:1].isalpha():
        comma = ","
    return prose[:start] + descriptor + prose[end:boot.end()] + " " + clarification + comma + tail
