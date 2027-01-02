"""Bind visible facial movement to a region without passing source identity to the caption writer."""

from . import reference_expression as expression
from . import reference_scene


_LOCATION = {"left": "On the left", "right": "On the right", "top": "At the top", "bottom": "At the bottom"}


class RegionalExpressions:
    """One execution only. Resolve ownership before the language model can swap the faces."""

    def __init__(self, sides, enabled, report):
        self.sides = sides
        self.enabled = enabled
        self.report = report
        self.cues = {}

    def take(self, notes, instruction):
        remaining = list(notes)
        clauses = list(reference_scene.placed_clauses(instruction))
        for i, side in enumerate(self.sides):
            matches = [n for n in notes if n["role"] == "Gesichtsausdruck" and n.get("placement") == side]
            if not matches:
                continue
            label = f"Mimik · Region {i + 1}"
            written = expression.written_for(clauses, side)
            if not self.enabled[i] or written:
                self.report.append(f"{label} · " + ("Szenentext hat Vorrang" if written else "Detailvorgabe oder inaktiv"))
                for note in matches:
                    remaining.remove(note)
                continue
            if len(matches) != 1:
                self.report.append(f"{label} · mehrere Vorlagen, keine zusätzliche Festlegung")
                continue
            note = matches[0]
            detail = note["details"]
            cue, eyes, mouth = expression.describe(detail)
            if not cue:
                self.report.append(f"{label} · keine eindeutigen Merkmale für die Absicherung")
                continue
            self.cues[side] = (cue, eyes, mouth)
            states = f" · Augen L/R {detail.get('eye_left', '?')} / {detail.get('eye_right', '?')}"
            self.report.append(f"{label} · {detail.get('intensity') or '–'}{states} · {cue}")
            remaining.remove(note)
        # Keep a subject for the writer when the only inputs are facial expressions.
        if not instruction.strip() and not any(n["role"] != "Style" for n in remaining):
            return notes
        return remaining

    def apply(self, prompt, details, profile):
        if not self.cues:
            return prompt, details
        details = list(details)
        shared = []
        wink = opened = None
        for i, side in enumerate(self.sides):
            if side not in self.cues:
                continue
            cue, eyes, mouth = self.cues[side]
            sentence = f"{_LOCATION[side]}, {cue}."
            details[i] = (sentence + " " + (details[i] or "")).rstrip()
            where = _LOCATION[side].lower()
            if "wink" in eyes:
                shared.insert(0, sentence)
                wink = f"Only the one {where} winks" + (f" with {mouth}" if mouth else "") + "."
            else:
                shared.append(sentence)
                if eyes in ("both eyes open", "both eyes wide open"):
                    opened = f"The one {where} keeps {eyes}" + (f", with {mouth}" if mouth else "") + "."
        # A pair of position labels at the start can turn one interaction into two panels.
        if profile == "anima" and wink and opened:
            self.report.append("Mimik · Anima · Zwinkern nur einer Figur zugeordnet")
            shared = [opened, wink]
        elif profile == "anima" and len(self.cues) == 2:
            first, second = self.sides
            shared = [f"The one {_LOCATION[first].lower()} shows {self.cues[first][0]}, "
                      f"while the other shows {self.cues[second][0]}."]
        scene = prompt.rstrip()
        if scene and not scene.endswith((".", "!", "?")):
            scene += "."
        return " ".join(filter(None, (scene, *shared))), details
