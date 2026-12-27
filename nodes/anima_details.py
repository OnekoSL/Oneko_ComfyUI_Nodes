"""Check Anima details and describe full-body framing for Anima and MOSS."""

import re

from .anima_boots import boot_height, reinforce_boot_height
from .anima_tags import _describes_separately, _plain, wants_full_body
from .moss_subject import single_person


_DETAILS = re.compile(
    r"\b(?:boots?|gloves?|shoes?|sneakers?|sandals?|mittens?|coats?|jackets?|skirts?|"
    r"dress(?:es)?|pants|trousers|jeans|shirts?|hats?|scar(?:f|ves)|stockings?|tights|"
    r"leather|satin|silk|denim|velvet|wool(?:en|len)?|cotton|lace|(?:faux |fake )?fur|"
    r"pink|red|blue|green|purple|violet|lavender|yellow|orange|white|black|brown|gr[ae]y|"
    r"platinum|blonde?|silver|gold(?:en)?|rose[ -]colou?red|"
    r"(?:thigh|knee)[ -]high|(?:low|high)[ -](?:camera[ -])?angle|from (?:below|above))\b"
)
_ALIASES = {
    "dresses": "dress", "scarves": "scarf", "trousers": "pants", "grey": "gray",
    "blonde": "blond", "golden": "gold", "fake fur": "faux fur", "woolen": "wool",
    "woollen": "wool", "rose coloured": "rose colored", "from below": "low angle",
    "from above": "high angle",
}
_EXCLUSION = re.compile(r"\b(?:no|not|without|avoid|exclude|kein\w*|nicht|ohne)\b[^.,;!?\n]*")
_GERMAN = re.compile(r"\b(?:ein(?:e[nrms]?)?|die|der|das|frau|mann|trägt|mit|auf|und)\b")
# German "mitten im Wald" is a location. Keep English "a mitten in the snow"
# and explicit clothing tags, including in otherwise German prompts.
_GERMAN_MITTEN = re.compile(
    r"\bmitten(?=\s+(?:im|ins|am|ans|auf|aufs|aus|durch|zwischen|unter|über|vor|hinter|neben|"
    r"in\s+(?:ein(?:e[nrms]?)?|de[mnr]|die|das|meinem|meiner|seinem|seiner|ihrem|ihrer))\b)"
)
_GERMAN_TERMS = {
    "stiefel": "boot", "stiefeln": "boot", "handschuhe": "glove", "handschuhen": "glove",
    "mantel": "coat", "kleid": "dress", "leder": "leather", "seide": "silk",
    "untersicht": "low angle", "froschperspektive": "low angle", "aufsicht": "high angle",
}
_UNSUITABLE = re.compile(
    r"\b(?:seated|sit(?:s|ting)?|lying|lies|reclining|kneel(?:s|ing)?|floating|flying|"
    r"swimming|underwater|close[ -]?up|waist[ -]up|cropped|sitz\w*|liegend|schweb\w*|"
    r"fills? the frame|tight framing|edge[ -]to[ -]edge|bildfüllend|formatfüllend)\b"
)
_TOP = re.compile(r"\b(?:headroom|above (?:the |her |his |their )?(?:head|hair)|space surrounds (?:her|his|their) head)\b")
_BOTTOM = re.compile(
    r"\b(?:below|beneath|under) (?:the tips of )?(?:both |the |her |his |their )*(?:feet|boots|shoes|soles)\b"
)
_HEIGHT_TAGS = {
    "thigh-high": "thighhigh boots", "over-the-knee": "over-the-knee boots", "knee-high": "knee-high boots",
    "mid-calf": "mid-calf boots", "ankle": "ankle boots",
}
_CROP_TAGS = frozenset({
    "upper body", "close-up", "close up", "cowboy shot", "waist up", "cropped legs", "cropped feet",
    "feet out of frame", "head out of frame", "cropped",
})


def _mentioned(text):
    visible = _EXCLUSION.sub(" ", _plain(text))
    visible = _GERMAN_MITTEN.sub(" ", visible)
    if _GERMAN.search(visible):
        # German 'hat' is a verb and 'Boot' means boat. Both are common in briefs.
        visible = re.sub(r"\b(?:hat|boot)\b", " ", visible)
        for word in re.findall(r"\b\w+\b", visible):
            if word in _GERMAN_TERMS:
                yield _GERMAN_TERMS[word]
    for match in _DETAILS.finditer(visible):
        term = match.group().replace("-", " ").replace(" camera ", " ")
        if term.endswith("s") and term not in ("dress", "pants", "jeans", "tights", "trousers", "dresses", "scarves"):
            term = term[:-1]
        yield _ALIASES.get(term, term)
        if term in ("faux fur", "fake fur"):
            yield "fur"


def missing_details(source, caption):
    """Compare explicit visual words, leaving lettering and exclusions alone."""
    return sorted(set(_mentioned(source)) - set(_mentioned(caption)))


def _full_figure(source, prose):
    scene = _plain(source)
    if not wants_full_body(source) or _describes_separately(scene) or _describes_separately(prose):
        return None
    if _UNSUITABLE.search(_EXCLUSION.sub(" ", scene + "\n" + prose)):
        return None
    return single_person(scene)


def full_body_tags(source, header, foreground, background=""):
    """Keep framing and boot length beside the count in an existing Anima header."""
    tags = [part.strip() for part in header.split(",")]
    if "full body" not in tags or not _full_figure(source, _plain(f"{foreground} {background}")):
        return header
    tags = [tag for tag in tags if tag not in _CROP_TAGS]
    extra = ["long shot", "feet in frame"]
    height = boot_height(source)
    if height and "boot" in _mentioned(foreground):
        extra.append(_HEIGHT_TAGS[height])
        # Drop a conflicting length even if Ollama assigned it to a colored
        # boot tag. Keep additional material or color details for the right pair.
        tags = [tag for tag in tags if not (length := boot_height(tag))
                or (length == height and missing_details(tag, foreground))]
    tags = [tag for tag in tags if tag not in extra]
    insert = tags.index("full body") + 1
    return ", ".join(tags[:insert] + extra + tags[insert:])


def _fits(text, limit):
    return len(re.findall(r"\b\w+\b", text)) <= limit


def clarify_boot_height(source, prose, limit=140):
    """Keep accepted model prose intact if the clarification would push it over budget."""
    clarified = reinforce_boot_height(source, prose)
    return clarified if _fits(clarified, limit) else prose


def frame_full_body(source, foreground, background="", limit=140, *, fraction="three quarters", boots_worn=True):
    """Keep both ends of a requested full figure in frame without cutting prose."""
    if not foreground:
        return foreground
    scene = _plain(source)
    prose = _plain(f"{foreground} {background}")
    person = _full_figure(source, prose)
    if not person:
        return foreground
    above, below = _TOP.search(prose), _BOTTOM.search(prose)
    if above and below:
        return foreground
    use_boots = boots_worn and (boot_height(source) or "boot" in _mentioned(source)) and "boot" in _mentioned(prose)
    shoes = "boots" if use_boots else "feet"
    surface = "snow" if re.search(r"\b(?:in|on|through) (?:[\w-]+ ){0,3}snow\b", scene) else "ground"
    margin = f"a broad stretch of {surface} below both {shoes}"
    if above:
        sentence = f"The frame includes {margin}."
    elif below:
        sentence = "The frame leaves space above the head."
    else:
        pronoun = {"woman": "her", "girl": "her", "man": "his", "boy": "his"}.get(person, "their")
        bottom = "the tips of both boots" if shoes == "boots" else "both feet"
        sentence = (f"{pronoun.title()} entire figure occupies {fraction} of the image height. "
                    f"Open space surrounds {pronoun} head, and a broad stretch of {surface} "
                    f"fills the foreground below {bottom}.")
    stop = "" if foreground.endswith((".", "!", "?")) else "."
    result = f"{foreground}{stop} {sentence}"
    if limit is None or _fits(result, limit):
        return result
    short = f"{foreground}{stop} Space remains above the head and below both {shoes}."
    return short if _fits(short, limit) else foreground
