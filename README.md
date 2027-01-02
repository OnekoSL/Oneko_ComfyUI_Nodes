# Oneko ComfyUI Nodes

Die Sammlung enthält **54 Nodes** für Bildgenerierung, Prompts, regionale Konditionierung, Sampling, Upscaling, Wan-Video und Audio. [Ollama Regional Conditioning](examples/README.md#ollama-regional-conditioning) steuert zwei Bildbereiche in Anima, Krea 2, MOSS und SDXL. Für Pony V6 und Illustrious XL kannst du ein eigenes Promptprofil wählen. [Auto Sampler Settings](examples/README.md#auto-sampler-settings) wählt beim Modellwechsel die Sampling-Werte für Anima, MOSS und Krea 2. [Save Image](examples/README.md#save-image) zeigt die letzten zehn Bilder an und speichert jede Datei. Du kannst [Krea 2 mit Ollama](docs/NODE_KATALOG.md#krea-2-mit-ollama) für Text, Referenzbilder und Heldenporträts verwenden. Auch DiT Block Noise und Model Weight Randomize unterstützen Krea 2.

[Änderungen in 0.12.0](CHANGELOG.md#0120--2027-01-02) · [Modelldatenbank und Cycler](examples/README.md#zentrale-modelldatenbank) · [Cycler-Beispiel](examples/oneko_cycler_sampling.json) · [Separate Sampler-Node](examples/oneko_auto_sampler_settings.json) · [Ollama-Beispiele](examples/README.md#ollama-reference-prompt) · [Randomizer-Beispiele](examples/README.md#conditioning-und-modellgewichte-randomisieren) · [Heldenporträts](examples/README.md#ollama-hero-portrait)

Mit dem neuen [Ollama CLIP Loader](examples/README.md#ollama-clip-loader) kannst du passende lokale Ollama-Modelle direkt als Textencoder für Anima, MOSS-Image oder Krea 2 nutzen. [Ollama Hero Portrait](examples/README.md#charakterreferenz) kombiniert jetzt Gesicht und Frisur aus einem Porträt mit den Merkmalen und Ausrüstungssets deiner Helden-XML.

Beim ersten Laden mit aktiver Samplersteuerung speichert die **Modelldatenbank** die erkannten Samplerwerte der Datei. Im Editor kannst du **Erstwert** und **Manuell** unterscheiden. Deine eigenen Vorgaben bleiben erhalten.

Oneko basiert auf einer ausgewählten Teilmenge der bisherigen eigenen Sammlung. Registrierung, Anzeigenamen, Menüs, Frontend-Erweiterungen und Ollama-Route verwenden Oneko. Das Paket enthält seine Implementierungen selbst und importiert das alte Nukun-Paket nicht.

## Ollama Reference Prompt

Beschreibe in **Gewünschte Szene** direkt den Bildinhalt oder den Ablauf des Videos. Pro Bild wählst du eine Rolle und eine Position. Eine feste Position hat Vorrang vor Ortsangaben im Text. **Automatisch** folgt der Szenenbeschreibung. Bei Handlung, Aussehen und Kleidung entscheidet dein Text.

Mit **Style** übernehmen Ollama Reference Prompt und Ollama Regional Conditioning den Stilnamen, das Bildmedium und die Zeichentechnik. Schalte **Ornamentik** für Ziermuster und **Formensprache** für stilisierte Proportionen getrennt dazu. [Bedienung](examples/README.md#stilreferenz) · [Beide Nodes im Vergleich](examples/oneko_ollama_style.json)

Mit **Gesichtsausdruck** überträgst du natürliche und überzeichnete Mimik. Wähle für **Person** und **Gesichtsausdruck** dieselbe Position. So bleiben auch Spiralaugen, aufgeblasene Wangen oder ein gezeichneter Schweißtropfen bei der gewünschten Figur.

Mit **Ausgabe** wählst du zwischen einem fertigen **Prompt**, sechs einzelnen Texten für den Ollama Prompt Refiner (**Präprompt**) oder **Beides**. [Rollen und Bedienung](examples/README.md#ollama-reference-prompt) · [Zwei Farbreferenzen](examples/oneko_ollama_reference_prompt.json) · [Vollständig verkabelter MOSS-Refiner](examples/oneko_ollama_reference_refiner.json)

Als **Ollama-Modell** empfehlen wir **Gemma-4-E4B-Uncensored-HauhauCS-Aggressive** in der 6-Bit-Variante `Q6_K_P`. Dieses Modell ist in der Node voreingestellt. [Modellkarte auf Hugging Face](https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive)

Mit diesem Befehl installierst du das empfohlene Modell in deinem lokalen Ollama.

```shell
ollama pull hf.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive:Q6_K_P
```

## Node-Übersicht

| Bereich | Nodes | Schwerpunkt |
|---|---:|---|
| Loader | 3 | [Ollama CLIP Loader](examples/README.md#ollama-clip-loader), Checkpoint-Cycler und Diffusion/CLIP/VAE-Cycler mit optionalen Sampler-Ausgängen und gemeinsamer Modelldatenbank |
| Text und Ollama | 8 | Vokabular, MiniMax-H3-Promptaufbau, Heldenporträts, Bildreferenzen mit Rollen, Bild-/Videoprompts und Captioning |
| Conditioning | 6 | CLIP Sculpt, T5/Qwen-Ausgleich, Diagnose, Anpassung und Token Randomize |
| Regionen | 7 | Ollama Regional Conditioning, Split-/Rechteckmasken, Prompt-Encoding und natives Conditioning |
| Sampling | 6 | Auto Sampler Settings, Universal KSampler, zwei Guider-Varianten, Noise Profile Cycler und Empty Latent Aspect Ratio |
| Bilder und Upscaling | 4 | Rekursiver Loader, [Save Image mit Dateiprüfung und Verlauf](examples/README.md#save-image), USDU HiResFix, Pixel Anchored Remaster |
| Wan 2.2 Video | 9 | Einstellungen, TI2V-Latent, Fortsetzung, Manifeste, Segmente und Zusammenbau |
| Audio | 6 | Ollama Verse Maker, ACE Song Director, Timeline Conditioning, Fünfspur-Mixer und modularer Mixer mit gebündelten Spuren und eingebauten Masterreglern |
| Model Patch / Hilfsmittel | 5 | UNet Block Noise Patch, DiT Block Noise, Model Weight Randomize, Integer-/String-Zähler, JSON View |

Der **Ollama Prompt Refiner** bietet für `moss_image` natürliche Beschreibungen, geordnete Tags und ein experimentelles JSON-Layout. `anima` kombiniert eine kurze Tagzeile mit englischen Sätzen für jedes Motiv. [MOSS-Textvorlage](examples/oneko_moss_prompt_refiner.json) · [Bedienung und Fallback-Grenzen](examples/README.md#moss-ollama-prompt-refiner).

[Vollständiger Node-Katalog](docs/NODE_KATALOG.md) · [Auswahl und Ausschlüsse](docs/AUSWAHL.md) · [Migration](docs/MIGRATION.md) · [Roadmap](ROADMAP.md)

## Block Noise nach Modellarchitektur

| Modellfamilie und Beispiele | Architektur in ComfyUI | Oneko-Node |
|---|---|---|
| Stable Diffusion 1.x und 2.x, etwa SD 1.5 und SD 2.1 | Core-U-Net (`UNetModel`) | **UNet Block Noise Patch (Oneko)** |
| SDXL Base und Refiner sowie SDXL-Finetunes wie Pony Diffusion V6 XL, Illustrious XL und NoobAI-XL | Core-U-Net (`UNetModel`) | **UNet Block Noise Patch (Oneko)** |
| Anima und Anima-Finetunes wie AnimaBreeze | Cosmos Predict2 DiT | **DiT Block Noise (Oneko)** |
| AuraFlow und darauf basierende Modelle wie Pony V7 | AuraFlow DiT | **DiT Block Noise (Oneko)** |
| MOSS-Image, etwa Base und SFT | MOSS-Image DiT | **DiT Block Noise (Oneko)** |
| Krea 2 RAW, Turbo und darauf basierende Finetunes | Krea 2 (`SingleStreamDiT`) | **DiT Block Noise (Oneko)** |
| SD3/3.5, FLUX.1/2/3, Qwen-Image, Z-Image und Wan 2.x | Weitere Diffusion Transformer | Erfordern eigene Block-Noise-Patches |

Maßgeblich ist die Architektur des geladenen `MODEL`. Auch Anima kann über **Load Diffusion Model** aus `models/unet` geladen werden und verwendet **DiT Block Noise**. [UNet-Architekturprüfung](nodes/unet_block_noise_patch.py) · [DiT-Architekturprüfung](nodes/dit_block_noise_patch.py)

Verbinde den Ausgang des passenden Patch-Nodes mit dem `model`-Eingang des Samplers. Bei einem Workflow mit getrenntem `BasicScheduler` und `CFG Guider` geht der gepatchte `MODEL`-Ausgang an beide. [Blockauswahl und Einstellungen](docs/NODE_KATALOG.md#oneko09-model-patches)

Die Modell- und Eingabeanforderungen der Loader, Conditioning-Nodes, Sampler, Upscaler sowie der Video- und Audio-Nodes stehen im Node-Katalog. [Modellkompatibilität aller Nodes](docs/NODE_KATALOG.md#modellkompatibilität-aller-nodes)

## Installation

Aus dem Ordner `ComfyUI/custom_nodes` installieren:

```powershell
git clone https://github.com/OnekoSL/Oneko_ComfyUI_Nodes.git
```

Für genau diese Version beim Klonen `--branch v0.12.0` ergänzen.

Die Abhängigkeiten mit **derselben Python-Umgebung wie ComfyUI** installieren, sofern sie dort fehlen:

```powershell
python -m pip install -r Oneko_ComfyUI_Nodes/requirements.txt
```

Danach ComfyUI neu starten. Die Nodes erscheinen unter `Oneko/01 Loaders` bis `Oneko/10 Utilities`. Oneko veröffentlicht keine alten Nukun-IDs als Aliase; beide Pakete können getrennt installiert bleiben, während Workflows migriert werden.

## Voraussetzungen je Funktion

- **Basis** ist eine aktuelle kompatible ComfyUI-Installation mit Torch, Torchaudio, NumPy, Pillow und SciPy. Die modularen Audio-Nodes verwenden die V3-/Autogrow-API. Der aktuelle Quellstand wurde mit ComfyUI **0.50.0** und Python **3.12.10** geprüft. MOSS-Funktionen benötigen einen Core-Stand mit MOSS-Unterstützung. Details stehen im [Validierungsprotokoll](docs/VALIDIERUNG.md).
- **Ollama CLIP Loader** benötigt ein passendes lokales GGUF-Modell, [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) und den zugehörigen Textencoder in ComfyUI. Der Loader liest die Gewichte direkt aus dem [Ollama-Modellverzeichnis](examples/README.md#ollama-clip-loader). Der Ollama-Dienst kann dabei ausgeschaltet bleiben.
- **Text- und Bildanalyse mit Ollama** erfordert einen erreichbaren Ollama-Dienst und installierte Text- oder Vision-Modelle. Die Standardadresse ist `http://127.0.0.1:11434`. Das Paket lädt keine Modelle automatisch herunter. Modelllisten werden über `/oneko/ollama/models` bereitgestellt.
- **HiResFix Tiled:** benötigt das aktive Originalpaket `ComfyUI_UltimateSDUpscale` mit `UltimateSDUpscaleNoUpscale`. Der H3-Fork ist dafür nicht erforderlich.
- **Wan-Video:** passende Wan-2.2-TI2V-5B-Modelle und VAE. Segmentzusammenbau benötigt die in `requirements.txt` deklarierten Pakete `imageio` und `imageio-ffmpeg` mit einem unterstützten Codec.
- **ACE:** passende ACE-Step-1.5-Komponenten für Timeline Conditioning. Der Audio Timeline Mixer verarbeitet normales ComfyUI-`AUDIO` und benötigt kein ACE-Modell.
- **Externe Sampler:** `SamplerSPEED` bleibt im separaten Paket `ComfyUI-SPEED`. Ein dort erzeugter `SAMPLER` kann mit Onekos Universal Noise Samplern verwendet werden. Oneko liefert keine Kopie dieses Samplers mit.

Modelle, LoRAs, Ausgaben und eigene Workflows gehören in die ComfyUI-Verzeichnisse. Wan-Segmentdaten dieses Pakets liegen unter `output/oneko/wan_runs/<run_id>`.

## Verbesserungen gegenüber dem Ausgangspaket

- Aus den 58 Nodes des Ausgangspakets wurden für Version 0.1.0 zunächst 40 übernommen. Die Sammlung wuchs in Version 0.2.0 auf 45 Nodes und in Version 0.3.0 auf 48. In 0.4.0 kam Ollama Reference Prompt dazu. Save Image war die 50. Node in Version 0.5.0. Mit JSON View umfasst Version 0.6.0 insgesamt 51 Nodes.
- Nach Arbeitsschritten sortierte Menüs und einheitliche Oneko-Kennungen einschließlich JavaScript/CSS und Ollama-Route.
- Der rekursive Bildloader filtert Nichtbilder aus und übernimmt ComfyUIs Decoder, einschließlich Mehrbildformaten.
- Ungültige Noise-Profile werden klar zurückgewiesen, statt still Gaussian Noise zu verwenden.
- Interne doppelte Registrierungen führen zu einer eindeutigen Fehlermeldung.
- Ein kopierender Workflow-Migrator unterstützt die direkt übernommenen IDs; nicht ausgewählte Nodes werden gemeldet.

Seit Version 0.2.1 arbeiten USDU-Noise und Preview-Auswahl pro Aufruf: Ein Wrapper am geklonten Modell ersetzt den globalen Sampling-Austausch, und explizite Preview-Methoden bleiben auf ihren Callback begrenzt. Das externe USDU-Paket besitzt weiterhin eigene gemeinsame Laufzeitzustände; eine allgemeine Parallelitätsgarantie folgt daraus nicht. [Prüfumfang und Grenzen](docs/VALIDIERUNG.md). GPU-Bildqualität, reale Ollama-Ausgaben und vollständige Video-/Musikgenerierung benötigen zusätzlich Modelltests.

## Beispiele und Entwicklung

### Modularer Audio Timeline Mixer

Unter `Oneko/08 Audio/Mix` stehen `Audio Track Settings` und `Audio Timeline Mixer` bereit. Audio zuerst an die Spur-Node anschließen, deren `track`-Ausgang dann an `track_1` des Mixers. Weitere Eingänge erscheinen automatisch; bis zu 100 Spuren sind möglich. Ein Trennen von Spur 2 verschiebt Spur 3 nicht. Die Ausgänge bleiben `audio`, `duration_sec` und `report`.

Die Spur-Node bündelt das unveränderte Audio mit Gain (dB), Startzeit (Sekunden), Mute und Fades (Millisekunden). Defaults: 0 dB, Startzeit 0, Mute aus und je 5 ms Fade. Ein mehrfach angeschlossenes Spurpaket wird mehrfach gemischt. Direkt im Mixer stehen die sechs Masterregler: Gesamtlautstärke −3 dB, Samplerate `first_active`, Kanäle `auto`, Pegelschutz `reduce_peak`, Obergrenze −1 dB und maximale Dauer 600 Sekunden. Ohne aktive Audiospur gibt es eine Fehlermeldung.

[Beispielworkflow](examples/oneko_audio_timeline_modular.json) und [Umstieg vom Fünfspur-Mixer](docs/MIGRATION.md#modularer-audio-timeline-mixer). Die bisherigen Mixer bleiben unverändert verfügbar. Nach Installation oder Aktualisierung ComfyUI neu starten und die Browserseite neu laden.

[Beispiele](examples/README.md) verwenden Oneko-IDs. Modellnamen in den Bildvorlagen sind Platzhalter und müssen durch lokal installierte Modelle ersetzt werden.

CPU-Tests gegen eine vorhandene ComfyUI-Installation:

```powershell
python tools/run_tests.py --comfy-root "PFAD_ZU_COMFYUI" -q
node --test tests/*.mjs
```

Die Python-Tests blockieren reale Ollama-HTTP-Anfragen und verwenden gezielte Testantworten. [Validierungsstand](docs/VALIDIERUNG.md) und [Beitragsregeln](CONTRIBUTING.md) beschreiben Umfang und Grenzen.

## Herkunft und Lizenz

Der Anima-Künstlerindex stammt von ThetaCursed und wird mit der [zugehörigen MIT-Lizenz](resources/LICENSE-Anima-Style-Explorer.md) ausgeliefert.

MIT-Lizenz, Copyright 2026 OnekoSL. Die Ursprungslizenz bleibt erhalten. Ausgangspunkt: [OnekoSL/Nukun_ComfyUI_Nodes](https://github.com/OnekoSL/Nukun_ComfyUI_Nodes), Commit `ad75f39c7759910ea00e089a8c9e3e0756e88343`; der Ausgangscheckout war bei der Übernahme unverändert. Ausgewählte Quelldateien, Ressourcen und passende Tests wurden übernommen. Drittpakete werden als externe Abhängigkeiten behandelt. Eine Veröffentlichung in der ComfyUI-Node-Registry steht noch aus.
