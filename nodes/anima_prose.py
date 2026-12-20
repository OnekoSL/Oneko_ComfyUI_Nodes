"""Recover a complete Anima caption from an already descriptive source."""

import re

from .moss_subject import MOSS_QUOTED_PATTERN


_QUOTED = re.compile(MOSS_QUOTED_PATTERN.pattern + r"|(?<!\w)'[^']*'(?!\w)|‘[^’]*’", re.S)
_WORD = re.compile(r"\b\w+\b")
_NON_PROSE = re.compile(
    r'[@_|{}<>\[\]"\u201c\u201d\u201e]|(?<!\w)[‘\x27]'
    r"|\b(?:score\s*\d+|year\s*\d{4}|\d+(?:girls?|boys?|others?)|nsfw|guro)\b"
    r"|(?:^|[,;\n])\s*(?:masterpiece|best quality|highres|absurdres|solo|safe|sensitive|explicit)\s*[,;\n]"
    r"|(?:^|[.!?]\s+)\s*(?:please|generate|create|draw|rewrite|include|avoid|do not|"
    r"make|write|replace|change|turn|use|remove|add|translate|keep|convert)\b"
    r"|\b(?:new|clean|positive|negative|english|image|short) prompt\b"
    r"|(?:^|[.!?]\s+)\s*(?:prompt|positive|negative|style|foreground|background|artist|report)\s*:",
    re.I | re.M,
)
_ENGLISH = re.compile(
    r"\b(?:a|an|the|she|he|it|they|her|his|their|and|with|on|of|from|through|"
    r"is|are|has|have|stands|sits|wears|holds|walks|falls|shines)\b", re.I
)
_ABBREVIATION = re.compile(r"\b(?:[a-z]|dr|mr|mrs|ms|prof|st|e\.g|i\.e)\.$", re.I)
_SETTING = re.compile(r"(?:behind\b|beyond\b|in the (?:background|distance)\b|the background\b)", re.I)


def _mask_lettering(match):
    # Keep offsets into the original, including whitespace within an inscription.
    literal = match.group()
    if literal[-2] in ".!?" and (match.end() == len(match.string) or re.match(r"\s+[A-Z]", match.string[match.end():])):
        return "x" * (len(literal) - 1) + literal[-2]
    return "x" * len(literal)


def split_source_prose(source, foreground_limit=140, background_limit=90):
    """Split at a complete sentence without paraphrasing or discarding overflow.

    This is a conservative fallback for English descriptions. If the source looks
    like tags or instructions, leave it to the caller's existing vocabulary path.
    """
    if not isinstance(source, str):
        return None
    source = source.strip()
    total = len(_WORD.findall(source))
    if total < 6 or total > foreground_limit + background_limit:
        return None
    masked = _QUOTED.sub(_mask_lettering, source)
    if _NON_PROSE.search(masked) or not _ENGLISH.search(masked) or masked[-1] not in ".!?":
        return None

    candidates = []
    start = used = 0
    for stop in re.finditer(r"[.!?](?=\s|$)", masked):
        end = stop.end()
        sentence = masked[start:end].strip()
        if _ABBREVIATION.search(sentence):
            continue
        words = len(_WORD.findall(sentence))
        if words < 3 or sentence.count(",") > words // 4 or sentence.endswith("..."):
            return None
        used += len(_WORD.findall(source[start:end]))
        start = end
        if end == len(source) or used > foreground_limit or total - used > background_limit:
            continue
        # Prefer paragraph breaks, then a transition into the surroundings.
        # Otherwise keep the two sections roughly balanced, favoring the subject.
        tail = masked[end:]
        paragraph = bool(re.match(r"\s*\n\s*\n", tail))
        setting = bool(_SETTING.match(tail.lstrip()))
        candidates.append((not paragraph, not setting, abs(used / total - 0.55), end))

    if start != len(source) or not candidates:
        return None
    split = min(candidates)[-1]
    return source[:split], source[split:].lstrip()
