"""Conservative subject checks shared by the MOSS formats."""

import re


MOSS_QUOTED_PATTERN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|“[^”]*”|„[^“]*“', re.DOTALL)

_COUNT_WORDS = {
    "single": 1, "one": 1, "a": 1, "an": 1, "ein": 1, "eine": 1, "einen": 1, "einzige": 1, "einziger": 1,
    "two": 2, "zwei": 2, "three": 3, "drei": 3, "four": 4, "vier": 4, "five": 5, "fünf": 5,
}
_PERSON_COUNT = re.compile(
    rf"\b(?P<count>(?:{'|'.join(_COUNT_WORDS)})\b|[1-9]\d?)"
    r"(?:\s+(?:single|adult|young|elderly|older|elegant|junge|junger|erwachsene|erwachsener|"
    r"elegante|eleganter|einzige|einziger|[a-z]+-haired)){0,3}\s*"
    r"(?:(?P<female>wom[ae]n|girls?|frau(?:en)?|mädchen)|(?P<male>m[ae]n|boys?|mann|männer|jungen?)|"
    r"(?P<people>people|persons?|personen|figures?|figuren|characters?|menschen|elf(?:en?)?|elves))\b", re.IGNORECASE,
)


def person_counts(*values):
    counts = {}
    for value in values:
        text = MOSS_QUOTED_PATTERN.sub(" ", str(value)).casefold()
        for match in _PERSON_COUNT.finditer(text):
            if re.search(r"\b(?:not|no|avoid|without|instead of|nicht|keine?|ohne|statt)\s+$", text[:match.start()]):
                continue
            token = match["count"]
            counts.setdefault(match.lastgroup, []).append(int(token) if token.isdigit() else _COUNT_WORDS[token])
    return counts


_SINGULAR = {
    "woman": "woman", "frau": "woman", "girl": "girl", "mädchen": "girl",
    "man": "man", "mann": "man", "boy": "boy", "junge": "boy",
    "person": "person", "mensch": "person", "human": "person",
}
_HUMAN = re.compile(rf"(?:\b|\d)({'|'.join(_SINGULAR)})\b")
_MULTIPLE = re.compile(
    r"(?:\b|\d)(?:women|men|girls|boys|persons|people|humans|figures|characters|child|children|"
    r"frauen|männer|jungen|personen|menschen|figuren|kinder|crowd|couple|couples|paar|gruppe|"
    r"twins|duo|group|another|someone else|jemand anderes|kind|friends?|companions?|parents?|"
    r"husband|wife|partner|daughter|son|family|familie|freund(?:in)?|tochter|sohn|baby|"
    r"(?:grand)?(?:mother|father)|brother|sister|sibling|bride|groom|offspring|"
    r"(?:groß)?(?:mutter|vater)|eltern|bruder|schwester|bräutigam|braut|"
    r"photographers?|fotograf(?:in|en)?|passers?[- ]by|pedestrians?|bystanders?|dancers?|"
    r"assistants?|audience|zuschauer|passanten|tänzer(?:in)?)\b"
)


def has_uncounted_people(text):
    """A number for one category is not a total if other people are mentioned."""
    plain = MOSS_QUOTED_PATTERN.sub(" ", str(text)).casefold()
    remaining = _PERSON_COUNT.sub(" ", plain)
    return bool(_HUMAN.search(remaining) or _MULTIPLE.search(remaining))


def single_person(source):
    """Recognize one stated person. Ignore lettering and decline ambiguous scenes."""
    text = MOSS_QUOTED_PATTERN.sub(" ", str(source)).casefold().replace("_", " ")
    # "junge" is an adjective before a noun, but can otherwise mean "boy".
    humans = _HUMAN.findall(re.sub(r"\bjunge (?=(?:erwachsene )?(?:frau|person)\b)", "", text))
    if not humans or _MULTIPLE.search(text):
        return None
    if len(humans) != 1:
        # Count prefix and the age descriptor can refer to the same person in tags.
        if humans in (["girl", "woman"], ["boy", "man"]) and re.search(
            r"\b1(?:girl|boy)\s*,\s*(?:solo\s*,\s*)?adult (?:woman|man)\b", text
        ):
            return _SINGULAR[humans[1]]
        return None
    if re.search(r"\b(?:no|without|avoid|kein\w*|ohne)\s+(?:\w+\s+){0,3}" + humans[0] + r"\b", text):
        return None
    counts = person_counts(text)
    if list(counts.values()) == [[1]] or (not counts and re.search(r"\bsolo\b", text)):
        return _SINGULAR[humans[0]]
    return None
