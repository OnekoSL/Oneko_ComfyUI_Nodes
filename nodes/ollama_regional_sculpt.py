"""Optional CLIP Sculpt at the native text-encoding boundary of the regional node."""

import re
from itertools import groupby

from comfy_api.latest import io

from .clip_sculpt_core import NORMALIZATION_MODES, SCULPT_METHODS, sculpt_clip_token_sets
from .conditioning_context import attach_conditioning_context, capture_conditioning_context
from .regional_prompt_encoder import _encode_text


OFF, PERSONAL, MANUAL = "Aus", "Mein Preset · 3 / 1", "Manuell"
OUTFIT, CLOTHING, ACCESSORIES = "Kleidung und Accessoires", "Nur Kleidung", "Nur Accessoires"
LOCAL, BODY, DETAIL, SCENE, ALL = "Regionen und Details", "Nur Regionen", "Nur Details", "Nur Szene", "Alles"
TARGETS = (OUTFIT, CLOTHING, ACCESSORIES, LOCAL, BODY, DETAIL, SCENE, ALL)
PRESET = {
    "positive": (3.0, "backward", "mean * attention"),
    "negative": (1.0, "forward", "mean"),
}
TOP_K = 64


def _controls(manual):
    fields = []
    for branch, label in (("positive", "Positiv"), ("negative", "Negativ")):
        intensity, method, normalization = PRESET[branch]
        fields.append(io.Boolean.Input(
            branch + "_enabled", display_name=label + " · Sculpt", optional=True, default=True,
            tooltip="Aus lässt den gesamten positiven Zweig unverändert." if branch == "positive" else
                    "Wirkt auf den gesamten Negativprompt. Ein leerer Text bleibt unverändert. "
                    "Bei CFG 1 hat der negative Zweig üblicherweise keine Wirkung.",
        ))
        if branch == "positive":
            fields.append(io.Combo.Input(
                "positive_target", display_name="Positiv · Auswahl", optional=True, options=list(TARGETS), default=OUTFIT,
                tooltip="Kleidung und Accessoires sucht passende Begriffe nur in Regional- und Detailtexten. "
                        "Der Bericht zeigt die Treffer. Nur Regionen und Nur Details trennen auch zusammengefügte Texte. "
                        "Alles umfasst zusätzlich die gemeinsame Szene.",
            ))
        if manual:
            fields.extend([
                io.Float.Input(branch + "_intensity", display_name=label + " · Intensität", optional=True,
                               default=intensity, min=0.0, max=5.0, step=0.01,
                               tooltip="Bei 0 bleibt die Normalisierung aktiv. Für einen unveränderten Zweig Sculpt ausschalten."),
                io.Combo.Input(branch + "_method", display_name=label + " · Methode", optional=True,
                               options=list(SCULPT_METHODS), default=method),
                io.Combo.Input(branch + "_normalization", display_name=label + " · Normalisierung", optional=True,
                               options=list(NORMALIZATION_MODES), default=normalization),
            ])
    if manual:
        fields.append(io.Int.Input("top_k", display_name="Sculpt · Top K", optional=True, default=TOP_K,
                                   min=1, max=512, step=1, tooltip="Anzahl der Nachbarvektoren für beide Zweige."))
    return fields


def sculpt_input():
    return io.DynamicCombo.Input(
        "sculpt", display_name="CLIP Sculpt", optional=True,
        options=[io.DynamicCombo.Option(OFF, []), io.DynamicCombo.Option(PERSONAL, _controls(False)),
                 io.DynamicCombo.Option(MANUAL, _controls(True))],
        tooltip="Mein Preset und Startwerte für Manuell · positiv 3,00 / backward / mean * attention, "
                "negativ 1,00 / forward / mean, Top K 64. Beide Zweige sind getrennt abschaltbar.",
    )


# Restrict selection to named pieces and their immediate modifiers. Avoid changing
# the wearer, position, hair, pose or the same color elsewhere in the sentence.
_COLOR = (r"black|white|grey|gray|silver|red|maroon|brown|orange|yellow|olive|green|lime|teal|cyan|blue|navy|"
          r"indigo|purple|magenta|pink|golden|gold|scarlet|crimson|beige|cream|ivory|violet|turquoise|ochre|"
          r"burgundy|emerald|ruby|sapphire|copper|bronze|charcoal|coral|khaki|tan|light|dark|bright|pale|deep")
_MODIFIER = (
    rf"(?:{_COLOR})(?:[- ](?:and[- ])?(?:{_COLOR}))?|"
    r"solid(?:-colored)?|striped|checked|checkered|plaid|floral|polka[- ]dot|dotted|patterned|plain|"
    r"horizontally|vertically|horizontal|vertical|wide|narrow|"
    r"embroidered|knit(?:ted)?|ribbed|woven|cotton|silk|satin|velvet|linen|leather|wool(?:en)?|denim|"
    r"ruffled|frilled|pleated|lace(?:[- ]trimmed)?|metallic|polished|ornate|plate|chainmail|"
    r"long(?:[- ]sleeved?)?|short(?:[- ]sleeved?)?|sleeveless|oversized|fitted|hooded|button[- ]down|"
    r"thin|thick|round|square|oval|rectangular|rimless|(?:black|gold|wire)[- ]rimmed|mirrored|ski|"
    r"small|large|tiny|single|two|matching|shiny|star(?:-shaped)?|heart(?:-shaped)?|pearl|diamond|"
    r"(?:rot|blau|weiß|schwarz|braun|gelb|grün)-(?:rot|blau|weiß|schwarz|braun|gelb|grün)|"
    r"(?:rot|blau|weiß|schwarz|braun|gelb|grün|golden|silbern|rund|gestreift|einfarbig|langärmelig|"
    r"gestrickt|kurz|lang|klein|groß|einzeln)(?:e[nmrs]?)?"
)


def _pieces(nouns):
    return re.compile(rf"(?<![\w-])(?:(?:{_MODIFIER})\s+){{0,10}}(?P<piece>{nouns})(?![\w-])", re.I)


_CLOTHES = _pieces(
    r"t[- ]?shirts?|shirts?|blouses?|tops?|sweaters?|sweatshirts?|hoodies?|cardigans?|coats?|parkas?|jackets?|"
    r"blazers?|vests?|tunics?|dresses|dress|skirts?|gowns?|robes?|capes?|cloaks?|suits?|uniforms?|armor|armour|"
    r"aprons?|pinafores?|stockings?|chainmail|breastplates?|greaves|pauldrons?|gauntlets?|corsets?|"
    r"jeans|trousers|pants|shorts|leggings|tights|socks?|boots?|shoes?|sneakers?|sandals?|gloves?|"
    r"outfits?|clothes|clothing|sleeves?|cuffs?|collars?|buttons?|"
    r"langarmshirts?|hemd(?:en)?|blusen?|(?:strick)?jacken?|pullover|mantel|mäntel|kleid(?:er)?|hosen?|"
    r"(?-i:Rock)|röcke|schuhe?|stiefel|ärmeln?|(?:gold)?knöpfen?|schürzen?|rüstung(?:en)?|umhang|umhänge"
)
_EXTRAS = _pieces(
    r"eyeglasses|glasses|sunglasses|spectacles|goggles|hair[- ]?(?:clips?|pins?|bands?|bows?|ties?)|barrettes?|"
    r"pins?|brooch(?:es)?|beanies?|hats?|caps?|headbands?|crowns?|tiaras?|helmets?|earrings?|necklaces?|"
    r"bonnets?|headpieces?|headdresses|headdress|headscarves|headscarf|veils?|chokers?|clasps?|buckles?|"
    r"pendants?|bracelets?|rings?|watch|scarves|scarf|belts?|bow ties?|ties?|ribbons?|bows?|"
    r"handbags?|bags?|backpacks?|(?:sonnen)?brillen?|(?:stern|haar)?spangen?|haarnadeln?|(?-i:Hut)|mützen?|"
    r"ohrringe?|halsketten?|armband|schal|gürtel|taschen?|hauben?|helme?|broschen?|kopfschmuck"
)
_TRIM = re.compile(r"\s+(?:with|mit)\s+(?:(?:stripes|checks|dots)\s+(?:down|on|along)\s+(?:both\s+)?)?$", re.I)
_ATTRIBUTES = re.compile(
    rf"\s+(?:with\s+(?:(?:{_MODIFIER})\s+){{0,5}}(?:stripes|checks|dots|trim|edging|edge)|"
    rf"(?:is|are)\s+(?:solid\s+)?(?:{_COLOR})(?:\s+and\s+(?:{_COLOR}))?)(?![\w-])", re.I,
)


def _outfit_spans(text, target):
    spans = []
    if target != ACCESSORIES:
        for item in _CLOTHES.finditer(text):
            if item[0].lower() == "top" and re.search(r"\b(?:the|on|at)\s+$", text[:item.start()], re.I):
                continue
            if spans and _TRIM.fullmatch(text[spans[-1][1]:item.start()]):
                spans[-1] = (spans[-1][0], item.end())
            else:
                spans.append(item.span())
        for i, (start, end) in enumerate(spans):
            attributes = _ATTRIBUTES.match(text, end)
            if attributes and (i + 1 == len(spans) or attributes.end() <= spans[i + 1][0]):
                spans[i] = (start, attributes.end())
    if target != CLOTHING:
        spans.extend(item.span() for item in _EXTRAS.finditer(text))
    return sorted(spans)


def _decoded_parts(tokenizer, run):
    """Keep byte fallback tokens together when one Unicode character spans several IDs."""
    i = 0
    while i < len(run):
        end = i + 1
        part = tokenizer.decode([run[i][2]])
        while part.endswith("\ufffd") and end < min(len(run), i + 4):
            end += 1
            part = tokenizer.decode([coord[2] for coord in run[i:end]])
        yield run[i:end], part
        i = end


def _select(tokenizer, coords, text, detail_start, target, hits):
    """Keep whole BPE tokens only. Never bridge a chat header, embedding or other protected entry."""
    selected = []
    for _, group in groupby(enumerate(coords), lambda item: (item[1][0], item[1][1] - item[0])):
        run = [coord for _, coord in group]
        parts = list(_decoded_parts(tokenizer, run))
        decoded = "".join(part for _, part in parts)
        if target in (BODY, DETAIL):
            # A merged body/detail has one native encoding. If attention markup
            # changed the boundary, skip it instead of touching the wrong half.
            if decoded != text:
                continue
            spans = [(0, detail_start)] if target == BODY else [(detail_start, len(text))]
        else:
            spans = _outfit_spans(decoded, target)
        offset = 0
        span_index = 0
        matched = set()
        for entries, part in parts:
            end = offset + len(part)
            start = end - len(part.lstrip())
            while span_index < len(spans) and spans[span_index][1] <= start:
                span_index += 1
            if span_index == len(spans):
                break
            a, b = spans[span_index]
            if a <= start < end <= b:
                selected.extend(entries)
                if span_index not in matched:
                    hits.append(decoded[a:b].strip())
                    matched.add(span_index)
            offset = end
    return selected


def _select_xl(tokenizer, coords, text, detail_start, target, hits):
    """Map original character offsets on both CLIP streams, including weighted text and 77-token chunks."""
    from comfy.sd1_clip import escape_important, token_weights, unescape_important

    def segments(source):
        return [unescape_important(part) for part, _ in token_weights(escape_important(source), 1.0)]

    # Decoding each CLIP token separately drops word boundaries. Replay the native
    # weight segments and require an exact ID match before using the offsets.
    parts = segments(text)
    offsets, ids = [], []
    start = 0
    for part in parts:
        encoding = tokenizer.encode(part, add_special_tokens=False)
        ids.extend(encoding.ids)
        offsets.extend((start + a, start + b) for a, b in encoding.offsets)
        start += len(part)
    if ids != [token_id for _, _, token_id in coords]:
        return []
    plain = "".join(parts)
    if target in (BODY, DETAIL):
        prefix = "".join(segments(text[:detail_start]))
        if not plain.startswith(prefix):
            return []
        spans = [(0, len(prefix))] if target == BODY else [(len(prefix), len(plain))]
    else:
        spans = _outfit_spans(plain.replace("_", " "), target)
    selected = []
    for a, b in spans:
        matches = [coord for coord, (left, right) in zip(coords, offsets) if a <= left < right <= b]
        if matches:
            hits.append(plain[a:b].strip(" ,"))
            selected.extend(matches)
    return selected


def _positive_target(label, detail_start, target):
    if label == "Szene":
        return ALL if target in (SCENE, ALL) else None
    if target == SCENE:
        return None
    if target in (BODY, DETAIL) and detail_start in (None, 0):
        return ALL if (target == DETAIL) == (detail_start == 0) else None
    return target


def encode_prompts(clip, scene, negative, regions, sculpt, warnings):
    """Share the search per branch, normalize per text and encode in the original order."""
    prompts = [("Szene", scene, None), ("Negativ", negative, None), *regions]
    # Comfy's dynamic inputs can supply None for an omitted optional child.
    options = {k: v for k, v in (sculpt or {}).items() if v is not None}
    mode = options.get("sculpt", OFF)
    if mode not in (OFF, PERSONAL, MANUAL):
        raise ValueError(f"Unbekannter CLIP-Sculpt-Modus: {mode}")
    custom = options if mode == MANUAL else {}
    top_k = custom.get("top_k", TOP_K)
    report = []
    prepared = {}

    def prepare(branch, name):
        if not options.get(branch + "_enabled", True):
            report.append(f"{name} · aus")
            return
        intensity, method, norm = (custom.get(f"{branch}_{key}", default) for key, default in
                                   zip(("intensity", "method", "normalization"), PRESET[branch]))
        if not intensity and norm == "none":
            report.append(f"{name} · aus (0 ohne Normalisierung)")
            return
        if branch == "negative":
            if not negative.strip():
                warnings.append("CLIP Sculpt · Negativprompt leer, negativer Zweig unverändert.")
                return
            target = "Negativprompt"
            jobs = [("Negativ", negative, None, ALL)]
        else:
            target = options.get("positive_target", OUTFIT)
            if target not in TARGETS:
                raise ValueError(f"Unbekannte CLIP-Sculpt-Auswahl: {target}")
            jobs = []
            for label, text, detail_start in [prompts[0], *regions]:
                selection = _positive_target(label, detail_start, target)
                if text and selection:
                    jobs.append((label, text, detail_start, selection))
        report.append(f"{name} · {target} · {intensity:.2f} · {method} · {norm}")
        if not jobs:
            report.append(f"{name} · keine aktiven Texte für diese Auswahl")
            return
        token_sets = [clip.tokenize(text) for _, text, _, _ in jobs]
        contexts = [capture_conditioning_context(clip, tokens) for tokens in token_sets]
        hits = [[] for _ in jobs]

        def restrict(index, stream, coords):
            is_xl = stream in ("l", "g")
            if not is_xl and not stream.startswith(("qwen3_", "qwen3vl_", "qwen35_")):
                return []
            _, text, detail_start, selection = jobs[index]
            if selection in (ALL, LOCAL):
                return coords
            if is_xl:
                tokenizer = getattr(clip.tokenizer, "clip_" + stream).tokenizer.tokenizer
                return _select_xl(tokenizer, coords, text, detail_start, selection, hits[index])
            tokenizer = getattr(clip.tokenizer, stream).tokenizer
            return _select(tokenizer, coords, text, detail_start, selection, hits[index])

        token_sets, stats = sculpt_clip_token_sets(
            clip, token_sets, intensity, method, norm, top_k, strict=False, entry_filter=restrict,
        )
        for (label, _, _, _), tokens, ctx, info, phrases in zip(jobs, token_sets, contexts, stats, hits):
            prepared[label] = (tokens, ctx)
            if not info["eligible"]:
                report.append(f"{label} · keine passenden Tokens, unverändert")
                continue
            description = " · ".join(dict.fromkeys(phrases))
            report.append(f"{label} · {info['eligible']} Tokens ausgewählt, {info['sculpted']} mit Sculpt"
                          + (f" · {description}" if description else ""))

    if mode != OFF:
        report.append(f"CLIP Sculpt · {mode} · Top K {top_k}")
        prepare("positive", "Positiv")
        prepare("negative", "Negativ")

    def encode(label, text):
        if label not in prepared:
            return _encode_text(clip, text) if text is not None else None
        tokens, ctx = prepared[label]
        return attach_conditioning_context(clip.encode_from_tokens_scheduled(tokens), ctx)

    positive, negative_cond, *local = (encode(label, text) for label, text, _ in prompts)
    return list(positive), negative_cond, local, report
