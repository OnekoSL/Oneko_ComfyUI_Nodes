"""Local Ollama models as native text encoders for Oneko image workflows."""

from .ollama_clip_store import LABELS, inventory


EMPTY = "Keine passenden lokalen Ollama-Modelle gefunden"
PROFILES = ("auto", *LABELS)
DEVICES = ("auto", "cpu", "gpu")


def _resolve(profile, model):
    entry = inventory().get(model)
    if entry is None:
        raise ValueError("Ollama-Modell nicht gefunden. Modellverzeichnis prüfen und die Modellliste aktualisieren.")
    if profile != "auto" and entry.profile != profile:
        raise ValueError(f"{entry.tag} passt zu {LABELS[entry.profile]}, nicht zu {profile}. Bitte Modell wechseln.")
    return entry


class OnekoOllamaCLIPLoader:
    CATEGORY = "Oneko/01 Loaders"
    FUNCTION = "load_clip"
    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("CLIP", "info")
    DESCRIPTION = (
        "Lädt lokale Ollama-GGUFs für Text-Conditioning. Anima nutzt Qwen3 0.6B, "
        "MOSS Qwen3.5 9B und Krea 2 Qwen3-VL 4B. Benötigt ComfyUI-GGUF."
    )

    @classmethod
    def INPUT_TYPES(cls):
        choices = list(inventory()) or [EMPTY]
        return {"required": {
            "profile": (list(PROFILES), {"tooltip": "auto übernimmt das Profil des gewählten Modells."}),
            "model": (choices, {"tooltip": "Lokaler Ollama-Tag mit passendem Bildmodell. Kein Download."}),
            "device": (list(DEVICES), {"tooltip": "auto nutzt ComfyUIs Gerätewahl. cpu hält den VRAM für die Bildgenerierung frei."}),
        }}

    @classmethod
    def IS_CHANGED(cls, profile, model, device):
        entry = _resolve(profile, model)
        return entry.blob.name, entry.modified, profile, device

    def load_clip(self, profile, model, device):
        from .ollama_clip_gguf import load_encoder
        entry = _resolve(profile, model)
        clip = load_encoder(entry, device)
        return clip, f"{LABELS[entry.profile]} · {entry.tag} · {clip.patcher.load_device}"


NODE_CLASS_MAPPINGS = {"OnekoOllamaCLIPLoader": OnekoOllamaCLIPLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoOllamaCLIPLoader": "Ollama CLIP Loader (Oneko)"}
