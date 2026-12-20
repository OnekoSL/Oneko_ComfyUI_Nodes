"""Preserve a single MOSS subject's framing, outfit and introduction."""

import re

from .anima_boots import boot_height, reinforce_boot_height
from .anima_details import frame_full_body
from .moss_layout import normalize_figure_source, upright_full_body
from .moss_subject import MOSS_QUOTED_PATTERN, single_person


_QUOTED = re.compile(MOSS_QUOTED_PATTERN.pattern + r"|(?<!\w)'[^']*'(?!\w)|‘[^’]*’", re.S)
_REPEAT = re.compile(
    r"\b(?P<phrase>(?:an?|one|single)(?: +(?!(?:an?|of|and|with|for|in)\b)[\w-]+){0,3}?"
    r" +(?P<who>woman|man|girl|boy|person))\b(?!['’])"
    r"(?P<tail>[^.!?\r\n]*)(?:[.!?]\s+|\r?\n\s*)(?P<again>(?P=phrase))\b(?!['’])", re.I,
)
_MEDIA = re.compile(
    r"\b(?:photo(?:graph)?|portrait|shot|image|illustration|painting|render(?:ing)?|scene)"
    r"(?P<link> +(?:featuring|of|showing|depicting) +)$", re.I,
)
_CAMERA = re.compile(r"(?:,? +(?:captured|framed|photographed|shot|rendered)\b.*)?", re.I)
_ACTION = re.compile(r" +(?:is|has|wears|stands|walks|poses|sits|smiles|looks|holds|faces)\b", re.I)
_PRONOUN = {"woman": "She", "girl": "She", "man": "He", "boy": "He"}
_SEPARATE_PAIR = re.compile(
    r"\b(?:carrying|holding|carries|holds|spare|unworn|displayed|hält|abgestellt\w*)\b"
    r"(?:(?!\b(?:wears?|wearing|trägt)\b)[^.,;!?\n]){0,60}(?:\bboots?|stiefeln?)\b"
    r"|(?:\bboots?|stiefeln?)\s+(?:beside|on (?:a|the) (?:shelf|ground|floor|bench|table)|"
    r"(?:stehen )?(?:neben|auf dem))\b", re.I
)


def refine_figure(source, foreground, context=""):
    """Keep outfit details on the wearer and match MOSS's full-figure layout."""
    if not foreground:
        return foreground
    visible_source = _QUOTED.sub(" ", source)
    visible_caption = _QUOTED.sub(" ", foreground + "\n" + context)
    result = foreground
    separate = _SEPARATE_PAIR.search(visible_source + "\n" + visible_caption)
    if not separate:
        result = reinforce_boot_height(source, foreground)
    if upright_full_body(source, result + "\n" + context):
        if (not separate and (height := boot_height(visible_source))
                and re.search(r"\b(?:wears?|wearing|dressed in|trägt|in)\b", visible_source, re.I)
                and not re.search(r"\bboots?\b|stiefeln?\b|stiefeletten?\b", visible_caption, re.I)):
            raise ValueError(f"MOSS caption omitted requested {height} boots. Keep them on the person.")
        # MOSS has no per-section word cap. Its suggested box covers 82% of the canvas.
        result = frame_full_body(normalize_figure_source(source), result, context, limit=None,
                                 fraction="about four fifths", boots_worn=not separate)
    return result


def deduplicate_caption(caption, source):
    """Keep attributes intact and only coalesce two adjacent, identical noun phrases."""
    subject = single_person(source)
    if not subject:
        return caption
    # Keep offsets into the original, including whitespace inside inscriptions.
    masked = _QUOTED.sub(lambda match: "#" * len(match.group()), caption)
    repeat = _REPEAT.search(masked)
    if not repeat or repeat["who"].lower() != subject:
        return caption
    if re.search(r"\bleft\b", masked, re.I) and re.search(r"\bright\b", masked, re.I):
        return caption
    media = _MEDIA.search(masked[:repeat.start()])
    if media and _CAMERA.fullmatch(repeat["tail"]):
        # Leave the full introduction in the foreground and framing in the base.
        result = caption[:media.start("link")] + caption[repeat.end("phrase"):]
    elif subject in _PRONOUN and _ACTION.match(masked, repeat.end()):
        # Only substitute before a finite verb, never before "with ..." or a possessive.
        result = caption[:repeat.start("again")] + _PRONOUN[subject] + caption[repeat.end():]
    else:
        return caption
    return result if single_person(result) == subject else caption
