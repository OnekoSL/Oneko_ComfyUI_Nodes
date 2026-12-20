"""Check Anima's short tag line independently of its scene description."""

import re

from .moss_subject import MOSS_QUOTED_PATTERN, has_uncounted_people, person_counts, single_person


_NEGATION = re.compile(
    r"\b(?:not|no|without|avoid|never|exclude|kein\w*|nicht|ohne|vermeide)"
    r"(?:\s+(?:an?|the|any|ein\w*|die|den|das|showing|using|additional|extra))?\s*$"
)
_FULL_BODY = re.compile(
    r"\b(?:full[ -]?body(?![ -](?:suit|armor|armour|costume|clothing|tattoo)\b)"
    r"|full[ -]length(?=$|[.,;:!]|\s+(?:shot|photo(?:graph)?|portrait|view|composition|image|framing|figure)\b)"
    r"|head[ -]to[ -]toe|entire (?:body|figure)|whole body"
    r"|ganzk(?:ö|oe)rper(?:aufnahme|foto|ansicht|bild|portr(?:ä|ae|ai)t)?"
    r"|von kopf bis (?:fu(?:ß|ss)|zu den füßen))\b"
)
_LOW_ANGLE = re.compile(r"\b(?:low[ -](?:camera[ -])?angle|from below|untersicht|froschperspektive)\b")
_ADDITIONAL = re.compile(
    r"\b(?:another|second|the other|additional|extra|zweite[rsn]?|weitere[rsn]?)"
    r"(?:\s+(?:adult|young|elderly|elegant|blonde?|[\w-]+-haired|erwachsene[rn]?)){0,3}"
    r"\s+(?:woman|man|girl|boy|person|human|figure|character|frau|mann|mädchen|junge|figur)\b"
)
_DISTRIBUTED = re.compile(
    r"\b(?:each side|each end|each other|the other(?! (?:hand|arm|leg|foot|eye|ear)\b)"
    r"|remaining (?:women|men|people)|(?:her|his|their) twin|jeweils|die andere|der andere)\b"
)
_PAIRED_LIMBS = re.compile(
    r"\bone (?:hand|arm|leg|foot|eye|ear)\b[^.!?\n]*?\bthe other\b"
    r"|\beine hand\b[^.!?\n]*?\bdie andere\b"
)
_LITERAL = re.compile(MOSS_QUOTED_PATTERN.pattern + r"|(?<!\w)'[^']*'(?!\w)|‘[^’]*’|(?<!\w)@[\w.-]+")


def _plain(value):
    return _LITERAL.sub(" ", str(value)).casefold().replace("_", " ")


def _affirmative(pattern, text):
    return any(not _NEGATION.search(text[:m.start()]) for m in pattern.finditer(text))


def _describes_separately(text):
    # "One hand ... the other adjusts her collar" still describes one person.
    return bool(_DISTRIBUTED.search(_PAIRED_LIMBS.sub("", text)))


def wants_full_body(source):
    """Distinguish a framing request from lettering, exclusions and full-length clothing."""
    return _affirmative(_FULL_BODY, _plain(source))


def _count_bounds(text, *, header=False):
    """Return a lower bound and an exact count only for clear scene totals."""
    counts = person_counts(text)
    minimum = max((max(values) for values in counts.values()), default=0)
    if "female" in counts and "male" in counts:
        minimum = max(minimum, max(counts["female"]) + max(counts["male"]))
    tags = {tag.strip() for tag in text.split(",")} if header else set()
    if tags & {"group", "group shot", "duo", "multiple girls", "multiple boys"} or _affirmative(_ADDITIONAL, text):
        minimum = max(minimum, 2)
    if "solo" in tags:
        return minimum, 1
    if _describes_separately(text):
        return minimum, None
    if single_person(text):
        return minimum, 1
    # "One woman with her son", or separate descriptions of each character,
    # give category counts, not necessarily a scene total.
    if len(counts) == 1 and not has_uncounted_people(text):
        values = next(iter(counts.values()))
        if len(values) == 1 and values[0] >= minimum:
            return minimum, values[0]
    return minimum, None


def validate_anima_counts(tags, foreground, background, source):
    """Do not let a correct count in the prose mask conflicting generated tags."""
    header = _plain(tags if isinstance(tags, str) else ", ".join(tags))
    body = _plain(f"{foreground}\n{background}")
    source = _plain(source)
    tag_minimum, tag_total = _count_bounds(header, header=True)
    # A gendered count alone says nothing about companions of another gender.
    if ({"female", "male"} <= person_counts(source, body).keys()
            and not re.search(r"\bsolo\b", header) and "people" not in person_counts(header)):
        tag_total = None
    source_minimum, expected = _count_bounds(source)
    bounds = ((source_minimum, expected), (tag_minimum, tag_total), _count_bounds(body))
    totals = [total for _, total in bounds if total is not None]
    if totals and (len(set(totals)) > 1 or max(low for low, _ in bounds) > totals[0]):
        detail = f"expected {expected}" if expected else "inconsistent character counts"
        raise ValueError(f"Subject count changed: {detail}. Match the count in tags and prose.")


_QUALITY = re.compile(r"^(masterpiece|best[ _]quality)\b[\s:.-]*", re.I)
_FASHION = re.compile(r"\b(?:a )?(?:cinematic )?fashion photo(?:graphy|graph)?\b")
_PERSON_COUNT = {"woman": "1girl", "girl": "1girl", "man": "1boy", "boy": "1boy"}
_FRAMING_TAG = re.compile(
    r"full[ -](?:body|length)(?: (?:shot|composition|view))?|(?:slightly )?low[ -](?:camera[ -])?angle"
    r"|(?:1|one|single) (?:person|figure|character)"
)
_META_TAG = re.compile(r"(?:(?:medium|general) (?:or )?)?style tags?|medium tags?|quality tags?|artist name")


def _repeated_subject(scene, prose):
    """Only trim a generated subject that is securely present in the body."""
    subject = single_person(scene)
    if not subject or _describes_separately(scene):
        return None
    if re.search(rf"\b{subject}\b", prose):
        return subject
    # A numerical count such as 1girl can describe a woman of any age.
    alias = {"girl": "woman", "boy": "man"}.get(subject)
    if alias and re.search(rf"\b1{subject}\b", scene) and re.search(rf"\b{alias}\b", prose):
        return alias
    return None


def clean_generated_tags(tags, source, foreground):
    """Clean model output only. Style anchors and user controls are handled by the caller."""
    if not tags and not foreground:
        return []
    scene = _plain(source)
    prose = _plain(foreground)
    subject = _repeated_subject(scene, prose)
    full = subject and wants_full_body(scene)
    quality, details = [], []
    for tag in tags:
        tag = tag.strip()
        while match := _QUALITY.match(tag):
            quality.append(match[1].casefold().replace("_", " "))
            tag = tag[match.end():]
        if not tag or _META_TAG.fullmatch(tag):
            continue
        if re.match(r"^artist\s*[:=]", tag, re.I) and not re.search(
            rf"(?<!\w){re.escape(tag.casefold())}(?=\s*(?:$|[.,;|]))", scene
        ):
            continue
        if subject and re.search(rf"\b{subject}\b", _plain(tag)) and not _affirmative(_ADDITIONAL, _plain(tag)):
            # Keep the medium from "watercolor of a single woman". The
            # foreground already carries the person's identity and outfit.
            parts = re.split(r"\s+(?:of|featuring|depicting|showing)\s+", tag, maxsplit=1, flags=re.I)
            if len(parts) == 2 and re.search(rf"\b{subject}\b", _plain(parts[1])):
                tag = parts[0]
            elif full or tag.endswith(subject):
                continue
        if full:
            if _FRAMING_TAG.fullmatch(_plain(tag)):
                continue
            if _FASHION.fullmatch(tag):
                tag = "fashion photography"
            elif len(tag.split()) >= 3 and re.search(rf"\b{re.escape(_plain(tag))}\b", prose):
                # The model sometimes repeats the complete wardrobe as tags.
                continue
        details.append(tag)

    framing = []
    if full:
        if subject in _PERSON_COUNT:
            framing.append(_PERSON_COUNT[subject])
        framing.extend(("solo", "full body"))
        if _affirmative(_LOW_ANGLE, scene):
            framing.append("low angle")
        if _affirmative(_FASHION, scene):
            framing.append("fashion photography")
    return list(dict.fromkeys([*quality, *framing, *details]))
