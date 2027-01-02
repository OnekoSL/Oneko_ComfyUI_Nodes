"""German portrait wording for the controlled facial cues, independent of the source prose."""

from .reference_expression import Movement


_EMOTIONS = {
    "fear": "Angst", "terror": "Entsetzen", "horror": "Grauen", "shock": "Schock", "surprise": "Überraschung",
    "amazement": "Staunen", "anger": "Wut", "rage": "Zorn", "sadness": "Traurigkeit", "sorrow": "Trauer",
    "worry": "Sorge", "concern": "Besorgnis", "joy": "Freude", "happiness": "Glück", "delight": "Entzücken",
    "disgust": "Ekel", "confusion": "Verwirrung", "embarrassment": "Verlegenheit", "contempt": "Verachtung",
    "determination": "Entschlossenheit", "suspicion": "Misstrauen", "boredom": "Langeweile",
    "disbelief": "Ungläubigkeit", "distress": "Verzweiflung", "excitement": "Aufregung", "relief": "Erleichterung",
    "curiosity": "Neugier", "pain": "Schmerz", "awe": "Ehrfurcht", "frustration": "Frustration",
    "amusement": "Belustigung", "anticipation": "Vorfreude", "contentment": "Zufriedenheit", "longing": "Sehnsucht",
    "shyness": "Schüchternheit", "shame": "Scham", "panic": "Panik", "dread": "Furcht", "doubt": "Zweifel",
    "exhaustion": "Erschöpfung", "envy": "Neid", "despair": "Verzweiflung", "dizziness": "Benommenheit",
    "annoyance": "Verärgerung",
}
_TONE = {
    "confident": "selbstbewusstes", "playful": "verspieltes", "mischievous": "verschmitztes",
    "sly": "verschlagenes", "cheeky": "freches", "warm": "warmes", "gentle": "sanftes",
    "nervous": "nervöses", "forced": "gezwungenes", "shy": "schüchternes",
}
_FEATURES = {
    "both eyes open": "beide Augen offen", "both eyes wide open": "beide Augen weit geöffnet",
    "both eyes narrowed": "beide Augen zusammengekniffen", "both eyes closed": "beide Augen geschlossen",
    "both eyes shut": "beide Augen geschlossen", "one raised": "eine angehobene Augenbraue",
    "raised": "hochgezogene Brauen", "lowered": "deutlich gesenkte Brauen", "relaxed": "entspannte Brauen",
    "inner ends raised": "innen angehobene Brauen", "furrowed": "zusammengezogene Brauen",
    "tongue sticking out": "eine herausgestreckte Zunge", "clenched teeth": "zusammengebissene Zähne",
    "downturned mouth corners": "herabgezogene Mundwinkel", "closed lips": "geschlossene Lippen",
    "downturned mouth corners with parted lips": "herabgezogene Mundwinkel bei leicht geöffneten Lippen",
    "parted lips showing teeth": "leicht geöffnete Lippen mit sichtbaren Zähnen", "parted lips": "leicht geöffnete Lippen",
    "an open mouth": "einen offenen Mund", "a wide open mouth": "einen weit geöffneten Mund",
    "pursed lips": "gespitzte Lippen", "lips pressed together": "zusammengepresste Lippen",
    "flushed cheeks": "gerötete Wangen", "tears": "Tränen", "sweat": "Schweiß", "sweat and tears": "Schweiß und Tränen",
    "heart-shaped eyes": "herzförmige Augen", "star-shaped pupils": "sternförmige Pupillen",
    "spiral eyes": "Spiralaugen", "dollar-sign eyes": "Dollarzeichen als Augen",
    "blank white circular eyes": "leere kreisrunde weiße Augen", "white triangular eyes": "weiße dreieckige Augen",
    "blank white eyes": "leere weiße Augen", "tiny dot pupils": "winzige punktförmige Pupillen",
    "balloon-like puffed cheeks": "ballonartig aufgeblasene Wangen", "tiny W-shaped cat mouth": "einen kleinen W-förmigen Katzenmund",
    "oversized jagged teeth": "übergroße gezackte Zähne", "huge gaping mouth": "einen riesigen aufgerissenen Mund",
    "oversized sweat drop at the temple": "einen übergroßen Schweißtropfen an der Schläfe",
    "twin waterfalls of tears": "zwei sturzbachartige Tränenströme",
    "blue forehead shading with vertical shock lines": "blau schattierte Stirn mit senkrechten Schocklinien",
    "red cross-shaped anger mark on the forehead": "ein rotes kreuzförmiges Wutzeichen auf der Stirn",
    "drawn whisker marks": "gezeichnete Schnurrhaare", "steam puffs beside the head": "Dampfwölkchen neben dem Kopf",
    "stars circling the head": "kreisende Sterne um den Kopf", "sparkles around the face": "Glitzerfunken um das Gesicht",
    "drool at the lip": "einen Speicheltropfen an der Lippe",
}


def describe(face: Movement):
    """Return one complete translation or defer the entire phrase to the usual translator."""
    parts = []
    modifier = ""
    if face.emotion:
        if face.emotion not in _EMOTIONS:
            return None
        prefix = {"subtle": "einen Anflug von ", "clear": "einen deutlichen Ausdruck von ",
                  "intense": "einen intensiven Ausdruck von "}.get(face.intensity, "")
        parts.append(prefix + _EMOTIONS[face.emotion])
    else:
        strength = {"subtle": "dezentes ", "clear": "deutliches ", "intense": "intensives "}
        modifier = strength.get(face.intensity, "") + (_TONE[face.tone] + " " if face.tone else "")
    wink = face.eyes.startswith("a wink")
    if wink:
        other = "weit geöffnet" if "wide open" in face.eyes else "natürlich geöffnet"
        parts.append(f"ein {modifier}Zwinkern mit einem fest geschlossenen Auge und einem {other}en Auge")
        modifier = ""
    if "smile" in face.mouth or "smirk" in face.mouth:
        smirk = "smirk" in face.mouth
        phrase = "ein " + modifier + ("Schmunzeln" if smirk else "Lächeln")
        features = [value for key, value in (("closed-lip", "geschlossenen Lippen"),
                    ("open-mouthed", "offenem Mund"), ("toothy", "sichtbaren Zähnen")) if key in face.mouth]
        if smirk:
            features.append("einem angehobenen Mundwinkel")
        parts.append(phrase + (" mit " + " und ".join(features) if features else ""))
    elif face.mouth:
        parts.append(_FEATURES.get(face.mouth))
    for cue in ("" if wink else face.eyes, face.brows, face.blush, face.marks):
        if cue:
            parts.append(_FEATURES.get(cue))
    if not parts or None in parts:
        return None
    return ", ".join(parts[:-1]) + " und " + parts[-1] if len(parts) > 1 else parts[0]
