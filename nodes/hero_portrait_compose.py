"""Build a source-indexed portrait brief and compose its localized parts locally.

The language model localizes individual source facts; it does not decide whether
the user's background or the selected framing survives into the final prompt.
"""

import re
import unicodedata

from .hero_equipment import describe_hand, select_equipment, without_clothing
from .hero_portrait_fidelity import note_facts
from .hero_portrait_terms import parse_term_explanations, resolve_term
from .ollama_prompt_refiner import _anima_tag_text, _join_positive_parts


CAPTION_PROFILES = {"Anima": "anima", "MOSS-Image": "moss_image"}
_ANIMA_CROP = {
    "Nur Kopf": "face close-up", "Kopf und Schultern": "head and shoulders",
    "Bis zum Bauch": "upper body", "Dreiviertel (bis Knie)": "cowboy shot", "Ganzer Körper": "full body",
}
_ANIMA_VIEW = {
    "Dreiviertelansicht": "three-quarter view", "Frontal": "front view", "Profil": "profile",
    "Von hinten": "from behind", "Leichte Untersicht": "low angle", "Leichte Aufsicht": "high angle",
}

# Conservative anatomical descriptions, separate from the imported hero data.
# Amaunir: https://uhrwerk-verlag.de/myranor/
# Elves: https://dsa.ulisses-regelwiki.de/Spez_Elfen.html
_CAT_PERSON = {
    "English": "An anthropomorphic feline person with a clearly catlike face and fur",
    "German": "Eine anthropomorphe Katzenperson mit deutlich katzenartigem Gesicht und Fell",
}
_ELF = {
    "English": "An elf with distinctly pointed ears",
    "German": "Eine elfische Person mit deutlich spitzen Ohren",
}
_SPECIES_HINTS = {
    "amaunir": _CAT_PERSON,
    **{name: _ELF for name in ("elf", "elfe", "elfen", "firnelf", "firnelfe", "auelf", "auelfe", "waldelf", "waldelfe")},
}

# Exact source labels only: unfamiliar colors and items remain model-localized.
# No substring replacement is applied to free text, compound inventory names or
# appearance descriptions, so this table cannot silently add unrecorded details.
_COLORS_EN = {
    "schwarz": "black", "weiß": "white", "weiss": "white", "grau": "gray",
    "hellgrau": "light gray", "dunkelgrau": "dark gray", "eisgrau": "ice-gray",
    "silber": "silver", "silbern": "silver", "silberfarben": "silver-colored",
    "silberweiß": "silvery white", "silberweiss": "silvery white",
    "blau": "blue", "hellblau": "light blue", "dunkelblau": "dark blue",
    "eisblau": "ice-blue", "himmelblau": "sky blue", "graublau": "gray-blue",
    "blaugrau": "blue-gray", "grün": "green", "hellgrün": "light green",
    "dunkelgrün": "dark green", "graugrün": "gray-green", "grüngrau": "green-gray",
    "braun": "brown", "hellbraun": "light brown", "dunkelbraun": "dark brown",
    "schwarzbraun": "black-brown", "rotbraun": "reddish-brown", "kastanienbraun": "chestnut-brown",
    "blond": "blond", "hellblond": "light blond", "dunkelblond": "dark blond",
    "aschblond": "ash-blond", "platinblond": "platinum-blond", "goldblond": "golden blond",
    "rot": "red", "hellrot": "light red", "dunkelrot": "dark red", "kirschrot": "cherry-red",
    "rötlich": "reddish", "gelb": "yellow", "gold": "gold", "golden": "golden",
    "goldfarben": "gold-colored", "bernstein": "amber", "bernsteinfarben": "amber",
    "bronze": "bronze", "bronzefarben": "bronze-colored",
    "kupfer": "copper", "kupferfarben": "copper-colored", "kupferrot": "copper-red",
    "violett": "violet", "lila": "purple", "rosa": "pink", "türkis": "turquoise",
    "blauschwarz": "blue-black", "weißblond": "white blond", "weiß-blond": "white blond",
    "weissblond": "white blond", "weiss-blond": "white blond", "braun-rot": "reddish brown",
    "rotblond": "strawberry blond", "rot-blond": "strawberry blond", "blausilbern": "silvery blue",
    "glanzschwarz": "glossy black", "mittelbraun": "medium brown", "smaragdgrün": "emerald green",
    "saphirblau": "sapphire blue", "nachtblau": "midnight blue", "silbergrau": "silver gray",
}
_TRAITS_EN = {
    "krallen": "claws",
    "balanceschwanz": "balancing tail",
    "schwanz": "tail",
    "bemuskelter schwanz": "muscular tail", "springgelenke": "pronounced hocks",
    "zwergenwuchs": "short stature", "biss": "teeth adapted for biting", "flügel": "wings",
    "hörner": "horns", "kiemen": "gills", "hauer": "tusks", "schuppen": "scales",
    "einäugig": "one-eyed", "einarmig": "one-armed", "einbeinig": "one-legged",
    "gutaussehend": "good-looking", "unansehnlich": "plain-looking",
}
_EQUIPMENT_EN = {
    "armreif": "bracelet",
    "brotbeutel": "bread bag",
    "dolch": "dagger",
    "dolchscheide": "dagger sheath",
    "federhut": "feathered hat",
    "federhut mit breiter krempe": "wide-brimmed feathered hat",
    "gürteltasche": "belt pouch",
    "gürteltasche, leder": "leather belt pouch",
    "gürteltasche, hartleder": "hard-leather belt pouch",
    "hose": "trousers",
    "ledergürtel": "leather belt",
    "ohrring": "earring",
    "hemd": "shirt",
    "halskette": "necklace",
    "kleid": "dress",
    "lederweste": "leather vest",
    "rock": "skirt",
    "wolldecke": "wool blanket",
    "ring": "ring",
    "tunika, leinen": "linen tunic",
    "leinentunika": "linen tunic",
    "leichte stiefel": "light boots",
    "steinmesser": "stone knife",
    "wurfspeer": "javelin",
    "messer": "knife", "jagdmesser": "hunting knife", "kampfstab": "quarterstaff",
    "speer": "spear", "holzspeer": "wooden spear", "kurzschwert": "short sword",
    "(lang-)schwert": "longsword", "schwert": "sword", "zweihänder": "two-handed sword",
    "säbel": "saber", "turnierlanze": "jousting lance", "turnierschwert": "tournament sword",
    "keule": "club", "knüppel": "cudgel", "hakendolch": "hooked dagger",
    "großschild".casefold(): "large shield", "schild": "shield", "buckler": "buckler",
    "linkhand": "parrying dagger", "lederhose": "leather trousers", "lederharnisch": "leather cuirass",
    "lederhelm, verstärkt": "reinforced leather helmet", "lederweste, dick": "thick leather vest",
    "armschienen (paar), leder": "leather bracers", "beinschienen (paar), leder": "leather greaves",
    "garether platte": "Garether plate armor", "hohe stiefel": "tall boots",
    "kürass": "cuirass", "topfhelm": "great helm", "stechhelm / visierhelm": "visored jousting helmet",
    "gambeson": "gambeson", "wattierte kappe": "padded cap", "magierstab als stab": "mage's staff",
    "weste": "vest", "bluse": "blouse", "kapuzenumhang, lang": "long hooded cloak",
    "schlagring aus steineiche": "holm oak knuckle duster", "bogen": "bow", "kurzbogen": "short bow",
    "jagdspieß".casefold(): "hunting spear", "jagdmesser (elfisches)": "elven hunting knife",
    "haumesser": "machete", "panzerstecher": "estoc", "skraja": "Skraja",
    "khunchomer": "Khunchomer", "kriegslanze": "war lance", "degen": "rapier",
    "amazonensäbel": "Amazon saber", "magierstab (sehr kurz)": "very short mage's staff",
    "magierstab (kurz)": "short mage's staff", "magierstab mit kristallk.": "crystal-tipped mage's staff",
    "peitsche": "whip", "schwerer dolch": "heavy dagger", "magierdegen": "mage's rapier",
    "stockdegen": "sword cane", "vulkanglasdolch": "volcanic glass dagger", "fackel": "torch",
    "kusliker säbel": "Kuslik saber", "meucheldolch": "assassin's dagger",
    "iryanrüstung": "Iryan armor", "amazonenrüstung (kompl)": "full Amazon armor",
    "krötenhaut": "Krötenhaut armor", "eisenmantel": "iron coat armor", "tellerhelm": "kettle helmet",
    "gestechrüstung": "jousting armor", "schlagring": "brass knuckles", "helm": "helmet",
    "stiefel": "boots", "lederrüstung": "leather armor", "kettenhemd": "chain mail",
    "mantel": "coat", "umhang": "cloak", "lederhandschuhe": "leather gloves", "langschwert": "longsword",
}

# These are descriptive prompt fragments, not instructions sent to a model.
_FRAMING = {
    "Nur Kopf": (
        "Head-only close-up, with the entire head, ears and headwear visible, cropped at the neck",
        "Kopfporträt als Nahaufnahme mit vollständig sichtbarem Kopf, Ohren und Kopfbedeckung, Bildausschnitt bis zum Hals",
    ),
    "Kopf und Schultern": (
        "Head-and-shoulders portrait, with the entire head, ears and headwear visible, cropped at the upper chest",
        "Kopf-Schulter-Porträt mit vollständig sichtbarem Kopf, Ohren und Kopfbedeckung, Bildausschnitt bis zur oberen Brust",
    ),
    "Bis zum Bauch": (
        "Waist-up portrait, framed from the entire head to the belly and waist",
        "Porträt bis zum Bauch, Bildausschnitt vom vollständigen Kopf bis zu Bauch und Taille",
    ),
    "Dreiviertel (bis Knie)": (
        "Three-quarter-length portrait, framed from the entire head to the knees",
        "Dreiviertelporträt, Bildausschnitt vom vollständigen Kopf bis zu den Knien",
    ),
    "Ganzer Körper": (
        "Full-body portrait, the entire head and both feet fully visible, with space around the silhouette",
        "Ganzkörperporträt mit vollständig sichtbarem Kopf und beiden Füßen sowie Abstand um die Silhouette",
    ),
}
_VIEW = {
    "Dreiviertelansicht": ("Three-quarter view at eye level", "Dreiviertelansicht auf Augenhöhe"),
    "Frontal": ("Frontal view at eye level", "Frontalansicht auf Augenhöhe"),
    "Profil": ("Side profile at eye level", "Seitenprofil auf Augenhöhe"),
    "Von hinten": ("Rear view of the character", "Rückansicht der Figur"),
    "Leichte Untersicht": ("Subtle low-angle view", "Leichte Untersicht"),
    "Leichte Aufsicht": ("Subtle high-angle view", "Leichte Aufsicht"),
}
_ART_STYLE = {
    "Fantasy-Illustration": (
        "Painterly fantasy book illustration with visible brush texture, natural proportions and facial structure appropriate to the character's species and age, believable material textures and softly modeled volumes",
        "Malerische Fantasy-Buchillustration mit sichtbarer Pinselstruktur, natürlichen Proportionen und einer zur Spezies und zum Alter passenden Gesichtsstruktur, glaubwürdigen Materialtexturen und weich modellierten Formen",
    ),
    "Realistische Malerei": (
        "Realistic painted portrait with subtle brushwork, natural proportions appropriate to the character's species and age, lifelike material textures and carefully modeled light and shadow",
        "Realistisch gemaltes Porträt mit dezentem Pinselstrich, natürlichen zur Spezies und zum Alter passenden Proportionen, naturgetreuen Materialtexturen und sorgfältig modelliertem Licht und Schatten",
    ),
    "Fotorealistisch": (
        "Photorealistic portrait with photographic lighting, fine natural surface detail and physically plausible materials, preserving the character's stated species, anatomy and age",
        "Fotorealistisches Porträt mit fotografischer Lichtführung, feinen natürlichen Oberflächendetails und physikalisch glaubwürdigen Materialien unter Beibehaltung der angegebenen Spezies, Anatomie und des Alters",
    ),
    "Ölgemälde": (
        "Traditional oil painting with rich layered pigments, visible brushwork and canvas texture, naturally modeled forms appropriate to the character's species and age",
        "Traditionelles Ölgemälde mit satten geschichteten Pigmenten, sichtbarem Pinselstrich und Leinwandstruktur sowie natürlich modellierten, zur Spezies und zum Alter passenden Formen",
    ),
    "Aquarell": (
        "Watercolor portrait with translucent pigment washes, soft color bleeding, delicate painted edges and visible textured paper",
        "Aquarellporträt mit durchscheinenden Pigmentlasuren, sanft verlaufenden Farben, zarten gemalten Kanten und sichtbar strukturiertem Papier",
    ),
    "Anime": (
        "Anime character illustration with expressive stylized features, clean line art and cel shading, preserving the character's species and stated age",
        "Anime-Charakterillustration mit ausdrucksstarken stilisierten Gesichtszügen, klaren Konturlinien und Cel-Shading unter Beibehaltung der Spezies und des angegebenen Alters",
    ),
    "Comic": (
        "Comic illustration with expressive ink lines, deliberate flat color shapes and graphic shadows, preserving the character's species and stated age",
        "Comicillustration mit ausdrucksstarken Tuschelinien, gezielten flächigen Farbformen und grafischen Schatten unter Beibehaltung der Spezies und des angegebenen Alters",
    ),
    "Eigene Vorgabe": ("", ""),
}
# Share the actual output wording with the Ollama brief, rather than maintaining
# a second, more detailed style instruction which never reaches the encoder.
ART_STYLES = {name: phrases[0] for name, phrases in _ART_STYLE.items()}
ART_STYLES["Eigene Vorgabe"] = (
    "Use the medium and style from additional_details; if unspecified, use a neutral character illustration."
)
_PAINTED_STYLE_NEGATIVE = (
    "anime, manga, chibi, cel shading, oversized stylized eyes, cartoon, glossy 3D render, plastic skin, photograph",
    "Anime, Manga, Chibi, Cel-Shading, übergroße stilisierte Augen, Cartoon, glänzendes 3D-Rendering, Plastikhaut, Fotografie",
)
_ART_STYLE_NEGATIVE = {
    **{name: _PAINTED_STYLE_NEGATIVE for name in ("Fantasy-Illustration", "Realistische Malerei", "Ölgemälde", "Aquarell")},
    "Fotorealistisch": (
        "painting, illustration, anime, manga, cartoon, line art, cel shading, 3D render, plastic skin",
        "Malerei, Illustration, Anime, Manga, Cartoon, Konturzeichnung, Cel-Shading, 3D-Rendering, Plastikhaut",
    ),
    "Anime": ("photograph, live action, oil painting, 3D render", "Fotografie, Realfilm, Ölgemälde, 3D-Rendering"),
    "Comic": ("photograph, live action, oil painting, 3D render", "Fotografie, Realfilm, Ölgemälde, 3D-Rendering"),
    "Eigene Vorgabe": ("", ""),
}
_EXPRESSION = {
    "Aus Held und Pose": ("", ""),
    "Neutral": ("Calm neutral expression", "Ruhiger neutraler Gesichtsausdruck"),
    "Freundlich": ("Friendly warm expression", "Freundlicher warmer Gesichtsausdruck"),
    "Ernst": ("Serious composed expression", "Ernster gefasster Gesichtsausdruck"),
    "Entschlossen": ("Determined confident expression", "Entschlossener selbstbewusster Gesichtsausdruck"),
    "Neugierig": ("Curious alert expression", "Neugieriger aufmerksamer Gesichtsausdruck"),
    "Geheimnisvoll": ("Subtle enigmatic expression", "Dezent geheimnisvoller Gesichtsausdruck"),
}
_LIGHTING = {
    "Passend zur Szene": ("", ""),
    "Weiches Tageslicht": ("Soft diffuse daylight", "Weiches diffuses Tageslicht"),
    "Goldene Stunde": ("Warm golden-hour light", "Warmes Licht der goldenen Stunde"),
    "Dramatisches Seitenlicht": ("Dramatic side lighting with controlled shadows", "Dramatisches Seitenlicht mit gezielten Schatten"),
    "Kerzenlicht": ("Warm candlelight with soft falloff", "Warmes Kerzenlicht mit sanftem Lichtabfall"),
    "Mondlicht": ("Cool moonlight with gentle reflected fill", "Kühles Mondlicht mit sanftem reflektiertem Aufhelllicht"),
    "Studiolicht": ("Soft studio key light with subtle rim lighting", "Weiches Studio-Hauptlicht mit dezentem Konturlicht"),
}


def _selection(task, name, default):
    return task.get(name, {}).get("selection", default)


def _text(value):
    return str(value or "").strip()


def _trait_source(value, framing):
    value = _text(value)
    folded = value.casefold()
    # A numerical rule bonus does not tell us whether a body has fur or scales.
    if folded == "stigma" or re.fullmatch(r"natürlicher rüstungsschutz(?:\s*:\s*[+-]?\d+(?:[.,]\d+)?)?", folded):
        return ""
    close_crop = framing in ("Nur Kopf", "Kopf und Schultern", "Bis zum Bauch")
    if close_crop and ("schwanz" in folded or "springgelenk" in folded):
        return ""
    if framing in ("Nur Kopf", "Kopf und Schultern") and "krallen" in folded:
        return ""
    for prefix in ("natürliche waffen:", "zusätzliche gliedmaßen:", "natürlicher rüstungsschutz:"):
        if folded.startswith(prefix.casefold()):
            return value[len(prefix):].strip()
    return value


def build_portrait_plan(hero, task):
    """Index only source facts which are useful within the selected portrait crop."""
    fields = {}
    fixed_translations = {}
    character_ids = []
    equipment_ids = []
    term_notes = {}
    unresolved_terms = {}
    warnings = []
    equipment, hands, mandatory = select_equipment(hero, task, warnings)
    language = task.get("output_language", "English")
    prompt_format = _selection(task, "prompt_format", "")
    translate_colors = language == "English" and (prompt_format.startswith("Krea 2 ") or prompt_format in CAPTION_PROFILES)
    overrides = parse_term_explanations(task.get("term_explanations", ""))

    def resolve(identifier, value, kind):
        resolved = resolve_term(value, kind, language, overrides)
        if resolved["note"]:
            term_notes[identifier] = resolved["note"]
        if resolved["unresolved"]:
            unresolved_terms[identifier] = resolved["unresolved"]
        return resolved

    def add(identifier, value, target=None):
        clean = _text(value)
        if clean:
            fields[identifier] = clean
            if target is not None:
                target.append(identifier)

    def fix(identifier, raw_value, glossary, suffix=""):
        translated = glossary.get(_text(raw_value).casefold())
        if identifier in fields and translated:
            fixed_translations[identifier] = (
                fields[identifier] if task.get("output_language", "English") == "German"
                else translated + suffix
            )

    appearance = hero.get("appearance", {})
    species = _text(hero.get("species"))
    hint = _SPECIES_HINTS.get(species.casefold(), {})
    custom_species = " ".join(unicodedata.normalize("NFC", species).split()).casefold() in overrides
    if custom_species:
        hint = {}
    rear_view = _selection(task, "view", "Dreiviertelansicht") == "Von hinten"
    if rear_view and species.casefold() == "amaunir" and not custom_species:
        hint = {
            "English": "An anthropomorphic feline person with fur",
            "German": "Eine anthropomorphe Katzenperson mit Fell",
        }
    if hero.get("source_format") == "text":
        add("description", hero.get("description"), character_ids)
    else:
        species_term = resolve("identity", species, "species")
        gender = _text(hero.get("gender"))
        age = _text(appearance.get("age"))
        numeric_age = bool(re.fullmatch(r"\d+(?:[.,]\d+)?", age))
        identity = [value for value in (species_term["source"], gender) if value]
        if age and not numeric_age:
            identity.append(f"{age} Jahre alt")
        add("identity", "; ".join(identity) or "Eine einzelne Fantasy-Figur", character_ids)
        # Preserve known species/gender/age locally; the original setting label
        # stays in character_summary rather than confusing the image encoder.
        genders = {"männlich": "male", "weiblich": "female", "male": "male", "female": "female", "": ""}
        species_en = species_term["translation"]
        if not species_en and not custom_species and task.get("xml_fidelity") == "Streng":
            # Keep unfamiliar proper names instead of letting the model guess a different species.
            species_en = {"halbork": "half-orc", "zwergin": "dwarf", "zwerg": "dwarf"}.get(species.casefold(), species)
        if species_en and gender.casefold() in genders:
            if language == "German":
                fixed_translations["identity"] = fields["identity"]
            else:
                identity_en = ["A " + " ".join(value for value in (genders[gender.casefold()], species_en) if value)]
                if age and not numeric_age:
                    identity_en.append(f"{age} years old")
                fixed_translations["identity"] = ", ".join(value for value in identity_en if value)
        # Numeric age is already structured data. Keep it separate from unknown
        # species labels so a translation cannot omit it or spell it differently.
        if numeric_age:
            add("age", f"{age} Jahre alt", character_ids)
            fixed_translations["age"] = fields["age"] if language == "German" else f"{age} years old"
        for index, value in enumerate(hero.get("professions", [])):
            identifier = f"profession_{index}"
            resolved = resolve(identifier, value, "profession")
            add(identifier, resolved["source"], character_ids)
            if identifier in fields and resolved["translation"]:
                fixed_translations[identifier] = resolved["translation"]
        if not rear_view and _text(appearance.get("eye_color")):
            add("eyes", f"Augenfarbe: {appearance['eye_color']}", character_ids)
            fix("eyes", appearance["eye_color"], _COLORS_EN, " eyes")
        elif rear_view and _text(appearance.get("eye_color")):
            warnings.append("Augenfarbe bei Rückansicht ausgelassen.")
        if _text(appearance.get("hair_color")):
            # This is hair, even for species with fur. No fur color is invented.
            add("hair", f"Haarfarbe: {appearance['hair_color']}", character_ids)
            fix("hair", appearance["hair_color"], _COLORS_EN, " hair")
        size = []
        if _text(appearance.get("height_cm")):
            size.append(f"{appearance['height_cm']} cm groß")
        if _text(appearance.get("weight_kg")):
            size.append(f"{appearance['weight_kg']} kg schwer")
        add("build", "; ".join(size), character_ids)
        measurements = [(appearance.get("height_cm"), "cm tall"), (appearance.get("weight_kg"), "kg")]
        present_measurements = [(str(value), unit) for value, unit in measurements if _text(value)]
        if present_measurements and all(re.fullmatch(r"\d+(?:[.,]\d+)?", value) for value, _ in present_measurements):
            fixed_translations["build"] = fields["build"] if language == "German" else "; ".join(
                f"{value} {unit}" for value, unit in present_measurements
            )
        for index, value in enumerate(hero.get("appearance_text", [])):
            if re.match(r"^(?:ihr|sein)(?:e)? (?:großvater|großmutter|vater|mutter) war\b", value, re.I):
                continue
            if rear_view:
                value = ", ".join(part.strip() for part in re.split(r"[,;]", value)
                                  if not re.search(r"\b(?:augen?|gesichtszüge|blick|gesicht)\b", part, re.I))
            if "clothing" in task.get("image_fields", ()):
                value = without_clothing(value)
            add(f"appearance_{index}", value, character_ids)
        framing = _selection(task, "framing", "Bis zum Bauch")
        for index, value in enumerate(hero.get("visible_traits", [])):
            source = _trait_source(value, framing)
            if rear_view and source.casefold() in ("biss", "einäugig", "hauer"):
                continue
            add(f"trait_{index}", source, character_ids)
            fix(f"trait_{index}", source, _TRAITS_EN)
        for index, (source, translation) in enumerate(note_facts(hero, task, warnings)):
            identifier = f"note_{index}"
            add(identifier, source, character_ids)
            fixed_translations[identifier] = translation
        if equipment:
            for index, value in enumerate(equipment):
                identifier = f"equipment_{index}"
                resolved = resolve(identifier, value, "equipment")
                add(identifier, resolved["source"], equipment_ids)
                if identifier in fields and resolved["translation"]:
                    fixed_translations[identifier] = resolved["translation"]
                elif not resolved["note"]:
                    fix(identifier, value, _EQUIPMENT_EN)
                    if (translate_colors or mandatory and language == "English") and identifier not in fixed_translations:
                        color, _, item = _text(value).casefold().partition(" ")
                        garment = _EQUIPMENT_EN.get(item)
                        stem = re.sub(r"e[rnms]?$", "", color)
                        if garment and stem in _COLORS_EN:
                            fixed_translations[identifier] = f"{_COLORS_EN[stem]} {garment}"
                    if value in hero.get("custom_equipment", ()) and task.get("xml_fidelity") == "Streng":
                        fixed_translations.setdefault(identifier, value)
    if language == "German" and task.get("xml_fidelity") == "Streng":
        for key in character_ids + equipment_ids:
            if key != "description":
                fixed_translations.setdefault(key, fields[key])
    for name in ("pose", "background", "additional_details"):
        add(name, task.get(name))
    return {
        "fields": fields,
        "fixed_translations": fixed_translations,
        "character_ids": character_ids,
        "equipment_ids": equipment_ids,
        "equipment": equipment, "mandatory_equipment": mandatory,
        "hands": {key: hands[value] for key, value in zip(equipment_ids, equipment) if value in hands},
        "warnings": warnings,
        "known_species": bool(hint),
        "species_hint": dict(hint),
        "term_notes": term_notes,
        "unresolved_terms": unresolved_terms,
    }


def _join_fragments(parts, tags):
    parts = [_text(part).strip(" \t\r\n.,;") for part in parts if _text(part)]
    if tags:
        return ", ".join(parts)
    return " ".join(part if part.endswith(("!", "?")) else f"{part}." for part in parts)


def _caption_facts(facts, hint, german):
    """Keep local age and color anchors together in the portrait description."""
    parts = []
    identity = facts.pop("identity", "").rstrip(".").replace("; ", ", ")
    if identity:
        if german:
            identity = re.sub(r"^(Ein|Eine|Der|Die|Das) ", lambda m: m[0].lower(), identity)
            identity = re.sub(r"^([^,]+), (weiblich|männlich)$", r"eine \2e Figur der Spezies \1", identity)
        else:
            identity = re.sub(r"^([^,]+), (female|male)$", r"a \2 \1", identity)
            identity = re.sub(r"^(A|An|The) ", lambda m: m[0].lower(), identity)
        if hint:
            identity += ", " + hint[:1].lower() + hint[1:]
        parts.append(("Zu sehen ist " if german else "The subject is ") + identity)
    measurements = [facts.pop(key).replace("; ", ", ") for key in ("age", "build") if key in facts]
    description = ""
    if measurements:
        description = ("Die Figur ist " if german else "The figure is ") + (" und " if german else " and ").join(measurements)
    features = []
    for key in ("eyes", "hair"):
        if key in facts:
            value = facts.pop(key)
            if german:
                value = value.replace("Augenfarbe: ", "die Augen sind ").replace("Haarfarbe: ", "das Haar ist ")
            features.append(value)
    if features and not german:
        description += (", with " if description else "The figure has ") + " and ".join(features)
    if description:
        parts.append(description)
    if features and german:
        text = " und ".join(features)
        parts.append(text[:1].upper() + text[1:])
    parts.extend(facts.values())
    return parts


def _caption_equipment(items, german):
    if german:
        start = "Zur Ausrüstung gehört " if len(items) == 1 else "Zur Ausrüstung gehören "
        return start + " und ".join(items)
    phrases = []
    for item in items:
        if not re.match(r"(?:a|an|the|some|two|three|\d+)\b", item, re.I) and not re.search(
            r"(?<!s)s$|\b(?:armo[u]?r|clothing|jewel(?:ry|lery)|equipment)\b", item, re.I
        ):
            item = ("an " if item[:1].lower() in "aeiou" else "a ") + item
        phrases.append(item)
    return "Visible equipment includes " + " and ".join(phrases)


def _portrait_caption(profile, task, subject, setting, style, crop, view, german):
    framing = _FRAMING[crop][german]
    angle = _VIEW[view][german]
    medium = _ART_STYLE[style][german]
    style_tag = _ART_STYLE[style][0].partition(" with ")[0]
    if german:
        if style in ("Fantasy-Illustration", "Realistische Malerei", "Fotorealistisch", "Ölgemälde"):
            medium = medium[:1].lower() + medium[1:]
        style_text = f"Das Bild ist als {medium} gestaltet." if medium else ""
        angle = angle.replace("Leichte ", "leichter ")
        framing_text = f"Der Bildausschnitt zeigt ein {framing} in {angle}."
        opening = " ".join(filter(None, (style_text, framing_text)))
    else:
        article = "An " if style_tag.lower().startswith(("a", "e", "i", "o", "u")) else "A "
        technique = medium.partition(" with ")[2]
        angle = angle.lower().removesuffix(" of the character")
        style_text = f"The rendering uses {technique}." if technique else ""
        framing_text = f"The composition is a {framing.lower()}."
        medium_name = article + style_tag.lower() if medium else "The portrait"
        opening = f"{medium_name} shows a single figure in a {angle}. {framing_text} {style_text}".strip()
    if profile == "anima":
        crop_tag = "head close-up" if crop == "Nur Kopf" and view == "Von hinten" else _ANIMA_CROP[crop]
        tags = _anima_tag_text([
            *task.get("anima_controls", ()), "solo", crop_tag, _ANIMA_VIEW[view], style_tag,
        ])
        return tags + "\n" + " ".join(filter(None, (subject, framing_text, setting, style_text)))
    return _join_positive_parts(profile, opening, subject, setting)


def compile_portrait(plan, localized, selected_equipment, embellishment, task, omitted_fact_ids=(), *,
                     negative_prompt="", auto_negative=True):
    """Compose validated localized sources, plus local framing and style controls.

    Brief fields are always retained. Omissions affect only document facts, and
    the caller is responsible for validating that additional_details permits them.
    """
    language = task.get("output_language", "English")
    language_index = 1 if language == "German" else 0
    localized = {**localized, **plan.get("fixed_translations", {})}
    omitted = set(omitted_fact_ids)
    selected = set(selected_equipment)
    used_facts = [key for key in plan["character_ids"] if key not in omitted]
    used_equipment = [key for key in plan["equipment_ids"] if key in selected and key not in omitted]
    items = [describe_hand(localized[key], plan["hands"].get(key), language == "German") for key in used_equipment]
    style = _selection(task, "art_style", "Fantasy-Illustration")
    prompt_format = _selection(task, "prompt_format", "Natürliche Sprache")
    is_krea = prompt_format.startswith("Krea 2 ")
    profile = CAPTION_PROFILES.get(prompt_format)
    medium = _ART_STYLE[style][language_index]
    crop = _selection(task, "framing", "Bis zum Bauch")
    view = _selection(task, "view", "Dreiviertelansicht")
    hint = plan.get("species_hint", {}).get(language, "") if "identity" not in omitted else ""
    if profile:
        parts = _caption_facts({key: localized[key] for key in used_facts}, hint, language == "German")
    else:
        parts = [] if is_krea else [medium]
        for key in used_facts:
            parts.append(localized[key])
            if key == "identity" and hint:
                parts.append(hint)
    if plan.get("reference_traits"):
        parts.append(plan["reference_traits"])
    has_outfit = "clothing" in plan["fields"]
    if has_outfit:
        outfit = localized["clothing"]
        if profile:
            outfit = ("Die Figur trägt " if language == "German" else "The figure wears ") + outfit
        parts.append(outfit)
    if used_equipment and profile:
        parts.append(_caption_equipment(items, language == "German"))
    elif used_equipment:
        if is_krea:
            label = "Die Figur trägt " if language == "German" else "Visible attire and equipment include "
        elif has_outfit:
            label = "Ausrüstung: " if language == "German" else "Equipment: "
        else:
            label = "Kleidung und Ausrüstung: " if language == "German" else "Clothing and equipment: "
        parts.append(label + ", ".join(items))
    elif not has_outfit and _selection(task, "equipment_mode", "Sichtbare Ausrüstung") == "Ohne Ausrüstung":
        if profile:
            parts.append("Die Figur trägt schlichte Kleidung" if language == "German" else "The figure wears simple clothing")
        else:
            parts.append("Schlichte angemessene Kleidung" if language == "German" else "Simple appropriate clothing")
    if "pose" in plan["fields"]:
        parts.append(localized["pose"])
    if not profile:
        parts.extend((_FRAMING[crop][language_index], _VIEW[view][language_index]))
    if view != "Von hinten":
        expression = localized.get("expression") or _EXPRESSION[_selection(task, "expression", "Aus Held und Pose")][language_index]
        if profile and expression:
            if "expression" in plan["fields"]:
                expression = ("Das Gesicht zeigt " if language == "German" else "The face shows ") + expression
            elif language == "German":
                expression = "Ein " + expression[:1].lower() + expression[1:] + " ist zu erkennen"
            else:
                expression = f"The figure has a {expression.lower()}"
        parts.append(expression)
    if profile:
        subject = _join_fragments(parts, False)
        parts = []
    if "background" in plan["fields"]:
        parts.append(localized["background"])
    lighting = _LIGHTING[_selection(task, "lighting", "Passend zur Szene")][language_index]
    if profile and lighting:
        lighting += " prägt die Szene" if language == "German" else " fills the scene"
    parts.append(lighting)
    if "additional_details" in plan["fields"]:
        parts.append(localized["additional_details"])
    elif style == "Eigene Vorgabe":
        parts.append("Charakterillustration" if language == "German" else "Character illustration")
    parts.append(embellishment)
    if is_krea:
        parts.append(medium)
        parts = list(dict.fromkeys(part.strip().rstrip(".") for part in parts if part))
    positive = _join_fragments(parts, prompt_format == "Tags")
    if profile:
        positive = _portrait_caption(profile, task, subject, positive, style, crop, view, language == "German")
    style_negative = _ART_STYLE_NEGATIVE[style][language_index]
    report = f"{len(used_facts)} Charakterangaben und {len(used_equipment)} Inventareinträge übernommen. Bildausschnitt und Blickwinkel lokal festgelegt. Bildstil: {style} (lokal)."
    if profile == "anima":
        report += " Anima mit englischer Tagzeile und Porträtbeschreibung."
    elif profile == "moss_image":
        report += " MOSS-Image mit Bildaufbau, Figur und Umgebung."
    elif is_krea:
        report += f" {prompt_format}, Motiv zuerst."
    elif auto_negative and style_negative:
        report += " Stilbeschreibung am Promptanfang; passende Stilausschlüsse im Negativ-Prompt."
    negative = _text(negative_prompt)
    if prompt_format == "Krea 2 Turbo":
        if negative:
            report += " Krea 2 Turbo lässt den Negativprompt trotz Eingabe leer."
        negative = ""
    elif auto_negative:
        defaults = "mehrfach dargestellte Figur, Collage, Wasserzeichen" if language == "German" else "duplicate character, collage, watermark"
        if crop == "Ganzer Körper":
            defaults += ", abgeschnittene Füße" if language == "German" else ", cropped feet"
        if negative:
            report += " Eigener Negativprompt angehängt."
        negative = ", ".join(filter(None, (defaults, style_negative, negative)))
    else:
        report += " Nur eigener Negativprompt." if negative else " Negativprompt deaktiviert."
    if "pose" in plan["fields"] and "pose" not in task.get("image_fields", ()):
        report += " Pose übernommen."
    if "background" in plan["fields"] and "background" not in task.get("image_fields", ()):
        report += " Hintergrund übernommen."
    if hint:
        report += " Feste Speziesbeschreibung ergänzt."
    if omitted:
        report += f" {len(omitted)} Dokumentangaben gemäß Zusatzvorgaben ausgelassen."
    report += f" Ausführlichkeit: {_selection(task, 'prompt_detail', 'Ausführlich')}."
    used_ids = set(used_facts + used_equipment)
    term_notes = [note for key, note in plan.get("term_notes", {}).items() if key in used_ids]
    unresolved = [note for key, note in plan.get("unresolved_terms", {}).items() if key in used_ids]
    if term_notes:
        report += " Begriffe aufgelöst: " + "; ".join(dict.fromkeys(term_notes)) + "."
    if unresolved:
        report += " Ungeklärte Fachbegriffe: " + "; ".join(dict.fromkeys(unresolved)) + "."
    return positive, negative, report
