# Changelog

## 0.12.0 — 2027-01-02

Mit dem **Ollama CLIP Loader** umfasst Oneko 54 Nodes. Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu. Die bisherigen Anschlüsse behalten ihre Positionen. [Hinweise zum Umstieg](docs/MIGRATION.md#umstieg-auf-0120)

- **[Ollama CLIP Loader](examples/README.md#ollama-clip-loader)** nutzt lokale GGUF-Gewichte aus Ollama als Textencoder für Anima, MOSS-Image und Krea 2. Dafür brauchst du [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF). Die Node arbeitet ohne laufenden Ollama-Dienst und ohne zweite Modelldatei. [Beispielworkflow](examples/oneko_ollama_clip_loader.json)
- **[Ollama Hero Portrait](examples/README.md#charakterreferenz)** übernimmt Gesicht und Frisur aus dem verknüpften XML-Porträt oder einem angeschlossenen Bild. Der neue Ausgang `character_reference` gibt das Bild in Originalauflösung weiter.
- Mit **[XML-Treue und Ausrüstungssets](examples/README.md#xml-treue-und-ausrüstungssets)** wählst du geschützte Merkmale, Rüstung und Waffen pro Hand. Der Ausgang `fidelity_report` zeigt Ergänzungen, Korrekturen und offene Angaben. Ein [eigener Negativprompt](examples/README.md#eigener-negativprompt) kann die automatischen Ausschlüsse ergänzen oder ersetzen. Bei Krea 2 Turbo bleibt der Negativprompt leer.
- **[Ollama Reference Prompt](examples/README.md#mimik-in-prompt-und-präprompt)** und **Ollama Hero Portrait** können erkannte Gesichtsausdrücke im Text sichern. **Ollama Regional Conditioning** beschreibt bei fest zugeordneter Mimik zuerst die gemeinsame Handlung und behält die Gesichtszüge in den jeweiligen Regionen.
- Bei einer erneuten Bildanalyse oder Textkorrektur verwenden die drei Referenz-Nodes den nächsten Ollama-Seed. Der Bild-Seed bleibt gleich. Auch die Refiner, Vision Captioner, Verse Maker und ACE Song Director berücksichtigen bei Folgeschritten die Obergrenze des Seeds.

## 0.11.0 — 2026-12-30

Mit **Ollama Regional Conditioning** umfasst Oneko 53 Nodes. Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu.

- **[Ollama Regional Conditioning](examples/README.md#ollama-regional-conditioning)** verbindet eine gemeinsame Szene mit zwei Regionen und optionalen Detailmasken. Die Node erkennt Anima, Krea 2, MOSS und SDXL am Textencoder. Für Pony V6 und Illustrious XL gibt es eigene Promptprofile. Drei fertige Texte können die Ollama-Analyse ersetzen.
- **Zwei Motive** trennt die Handlung von Kleidung und Accessoires. Mit [CLIP Sculpt](examples/README.md#clip-sculpt-in-der-regionalen-node) kannst du gezielt Kleidung und Zubehör bearbeiten und den positiven und negativen Zweig getrennt einstellen.
- **[Mimik absichern](examples/README.md#mimik-absichern)** übernimmt fest zugeordnete Gesichtsausdrücke für Anima, Krea 2 und MOSS in die gemeinsame Szene und den zugehörigen Kopftext. Der Schalter ist standardmäßig aktiv.
- **Ollama Reference Prompt** und **Ollama Regional Conditioning** teilen die [Stilanalyse](examples/README.md#stilreferenz). Bildmedium, Zeichentechnik, Ornamentik und Formensprache lassen sich einzeln wählen. Globale Stilmerkmale bleiben in der gemeinsamen Szene. Bei einer festen Region erhält der zugehörige Text die Merkmale.
- **Ollama Reference Prompt** liefert bei Anima, Krea 2 und MOSS mit einem einzelnen globalen Stilbild auch ohne Szenentext den Stil als Text. Bei einer abgebrochenen kombinierten Ausgabe kann die Node die Bildanalyse für getrennte Textantworten wiederverwenden.
- **[Ollama Hero Portrait](examples/README.md#helden-xml-mit-vier-bildvorlagen)** erhält vier optionale Bildeingänge für Pose, Hintergrund, Mimik und Kleidung. Die Figur stammt weiterhin aus der Helden-XML oder dem Heldentext.

## 0.10.0 — 2026-12-27

Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu. Alle 52 Nodes behalten ihre Anschlüsse.

- **[Ollama Reference Prompt](examples/README.md#ollama-reference-prompt)** erkennt bei „Gesichtsausdruck“ auch überzeichnete Mimik. Augenformen, Mund, Wangen und grafische Zeichen wie Tränenströme bleiben der gewählten Figur zugeordnet. Bestehende Anschlüsse und Rollen bleiben erhalten.
- **[Modelldatenbank](examples/README.md#zentrale-modelldatenbank)** speichert die erkannten Samplerwerte beim ersten Laden mit aktiver Samplersteuerung. Der Editor kennzeichnet Erstwerte und manuelle Vorgaben. Die beiden Cycler und Auto Sampler Settings teilen sich die Ersterkennung pro Datei.
- Beim Modellwechsel bleiben manuelle Datei- und Typvorgaben erhalten. Neue Ersterkennungen blockieren das Speichern in einem bereits geöffneten Editor nicht. Kann die Datenbank nicht geschrieben werden, läuft das Sampling mit einem Hinweis in `info` weiter.

## 0.9.0 — 2026-12-27

Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu. Die bisherigen Anschlüsse aller 52 Nodes bleiben erhalten.

- **[Zentrale Modelldatenbank](examples/README.md#zentrale-modelldatenbank)** speichert eigene Samplerwerte pro Datei und frei benanntem Modelltyp. Die beiden Cycler und Auto Sampler Settings verwenden dieselben Einträge. Der Editor unterscheidet beim Modellwechsel die aktuelle Auswahl vom letzten Lauf.
- **Diffusion Model + CLIP + VAE Cycler Loader** und **Checkpoint Cycler Loader** erhalten neun zusätzliche Ausgänge am Ende. Mit `sampler_mode = Automatisch` lassen sich eine oder zwei Phasen direkt vom Loader aus steuern. In vorhandenen Workflows bleibt die Automatik im Loader ausgeschaltet.
- Der [Beispielworkflow mit Cycler](examples/oneko_cycler_sampling.json) zeigt die direkte Steuerung beider Phasen. Der [Workflow mit separater Node](examples/oneko_auto_sampler_settings.json) funktioniert weiterhin. Die Einstellungen bleiben lokal in `user/__oneko/model_database.json`.

## 0.8.0 — 2026-12-27

Mit **Auto Sampler Settings** umfasst die Sammlung 52 Nodes. Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu.

- **[Auto Sampler Settings (Oneko)](examples/README.md#auto-sampler-settings)** liefert Sampler, Scheduler, Steps, CFG, Phasenwechsel und optional den AuraFlow-Shift für Anima, MOSS und Krea 2. Der [Beispielworkflow](examples/oneko_auto_sampler_settings.json) verbindet zwei Phasen und zeigt die Begründung in JSON View.
- Fehlt ein eindeutiger Hinweis auf die Variante, nimmt die Node für Anima und MOSS Standard an, für Krea 2 Turbo. Mit `rules` kannst du die Variante pro Datei festlegen. Das Turbo-Profil für MOSS ist experimentell.
- **Ollama Reference Prompt** priorisiert ausdrücklich genannte Tageszeiten und Gefühle auch in Folgesätzen. Die Node korrigiert häufige Übersetzungsfehler bei „hockt“ und „spitze Ohren“ und prüft zusätzlich Körperhaltung, gehaltene Gegenstände und Ganzkörperansichten. Für die Textkorrektur nutzt sie den bisherigen zweiten Versuch.
- **Anima** erkennt „mitten im Wald“ und „mitten in einem Wald“ als Ortsangaben. Diese Formulierungen führen beim Reference Prompt und beim Prompt Refiner zu keiner falschen Meldung über fehlende Fäustlinge mehr.
- **Ollama Reference Prompt** trennt Ausdruck und Stärke vom Porträt, erhält markante Umgebungsdetails und die Tageszeit und gibt den gewünschten Figurenmerkmalen Vorrang. Bei einem globalen Stilbild werden angehängte Kunststile aus der Vokabelliste von der Handlung getrennt. Fehlen wichtige Formulierungen, kann die Node den Text einmal nachbessern und behält bei einem Fehlschlag die gültige Fassung.

## 0.7.5 — 2026-12-26

Die Änderungen betreffen **Ollama Reference Prompt**. Starte ComfyUI nach dem Update neu und lade den Browser-Tab mit **Strg+F5** neu.

- Mit **Gesichtsausdruck** kannst du das Porträt und die Mimik einer Figur aus verschiedenen Vorlagen übernehmen. Wähle für beide dieselbe Position. Erkennt Ollama keine Mimik, überspringt die Node die Vorlage mit einem Hinweis. [Beispiele für die Rollen](examples/README.md#ollama-reference-prompt)
- **Style** beschreibt die Darstellungstechnik der Vorlage genauer. Mit **Automatisch** hat sie im gesamten Bild Vorrang vor losen Stilbegriffen. Eine feste Position beschränkt den Stil auf einen Bereich.
- Bei **Krea 2** berücksichtigt die Prüfung der Personenzahl feste Positionen und zählt auch Elfen mit.
- Fehlen bei **Anima** nach dem Korrekturversuch noch Details, zeigt die Node einen Hinweis und überspringt nur die betroffenen Ausgänge. Die automatische Warteschlange kann weiterlaufen.

## 0.7.4 — 2026-12-26

- Oneko lädt auch ohne installiertes TorchAudio. Beide Audio Timeline Mixer nutzen für die Umrechnung von Abtastraten die integrierte Funktion von ComfyUI. Bei älteren Versionen ohne diese Funktion wird TorchAudio erst bei der Umrechnung geladen.

## 0.7.3 — 2026-12-26

- Sculpt und Conditioning erkennen die zusätzlichen Token des nativen Qwen2-Tokenizers von ComfyUI 0.50.0 auch ohne `get_added_vocab()`. Chatvorlagen und Steuerzeichen bleiben geschützt.
- `highres_pyramid` verarbeitet große Rauschfelder auf NVIDIA-GPUs in kleineren Gruppen. Der DiT Block Noise Patch benötigt dadurch deutlich weniger temporären Grafikspeicher.
- Oneko stellt `beta57` (Alpha 0,5 und Beta 0,7) auch ohne RES4LYF im KSampler bereit. Eine vorhandene Registrierung bleibt erhalten.

## 0.7.2 — 2026-12-25

- **Ollama Reference Prompt** warnt bei verbundenen, inaktiven Ausgängen und empfiehlt den passenden Ausgabemodus.
- **Save Image** zeigt ausdrücklich die letzten zehn Bilder an. Alle Dateien bleiben erhalten.

## 0.7.1 — 2026-12-25

- **Save Image (Oneko)** zeigt im laufenden Tab auch über 50 Bilder hinaus den gesamten Vorschauverlauf an. Die bisherige Grenze betraf nur die Anzeige. Nach dem Update den Browser-Tab neu laden.

## 0.7.0 — 2026-12-23

Die Sammlung enthält weiterhin **51 Nodes**. Starte ComfyUI nach dem Update neu und lade den Browser-Tab neu.

- **Ollama Prompt Refiner** beschreibt für Krea 2 zuerst das Motiv. Fünf Detailstufen ersetzen die feste Wortvorgabe. Die Node prüft erkannte Aufschriften, einfache Mengen und Positionen. **Turbo** lässt `negative` standardmäßig leer. Für explizite Ausschlüsse bei RAW wähle `krea2_variant=RAW`. [Hinweise für bestehende Workflows](docs/MIGRATION.md#krea-2-ab-version-070)
- **Ollama Reference Prompt** unterstützt dieselben Detailstufen und berücksichtigt Motiv und Bildaufbau je nach Referenzrolle. **Vision Captioner** liefert im Modus `krea2` die Bildbeschreibung auch als `text_seed`. **Hero Portrait** bietet die Promptformen **Krea 2 Turbo** und **Krea 2 RAW**. [Bedienung und Beispiel](docs/NODE_KATALOG.md#krea-2-mit-ollama)
- **DiT Block Noise** unterstützt die Hauptblöcke von Krea 2 RAW und Turbo. **Model Weight Randomize** kann das frühe, mittlere oder späte Drittel der Hauptblöcke auswählen.
- **Bildvorschau** kann beim Laden eines Workflows, beim Tabwechsel oder nach einer Neuverbindung die fehlende PNG-Vorschau aus abgeschlossenen Aufträgen wiederherstellen. Das gilt für Workflows mit Oneko-Nodes, genau einer Core-Node `SaveImage` und einem festen Dateipräfix aus `BetterString`.

## 0.6.0 — 2026-12-22

Mit **JSON View (Oneko)** enthält das Paket 51 Nodes. Nach dem Update ComfyUI neu starten und die Browserseite neu laden.

- **Ollama Reference Prompt** ordnet Posen aus einem Gruppenbild den festgelegten Personenpositionen zu. Bei mehrfach zugeordneten Gesten prüft die Node das Bild erneut. Neue Hinweise erklären die Referenzrollen sowie `temperature`, `top_p` und `top_k`. [Anleitung und Gruppenbeispiel](examples/README.md#ollama-reference-prompt)
- **MOSS und JSON View** unterstützen vereinfachte Layouts. Wenn die Layoutplanung fehlschlägt, liefert der Prompt Refiner für `layout_json` in den Modi `adaptive` und `continue` ein vereinfachtes JSON-Layout. `strict` meldet den Fehler. Mit JSON View kannst du einzelne Einträge aufklappen, den Originaltext kopieren und unverändert weitergeben. [Beispiel ohne Modell](examples/oneko_json_view.json)
- **HiResFix Tiled** kann für wiederholbare Texturen die Kanten horizontal, vertikal oder in beiden Richtungen verbinden. `seamless_mode` bleibt standardmäßig auf `off`. Zusätzlicher Randkontext kann den Speicherbedarf erhöhen. [Beispiel 04](examples/oneko_example_04_hiresfix_tiled.json)
- **Neun SFX-Listen** bieten 200 Geräuschbeschreibungen und 20 Akustikangaben. Die Vokabular-Nodes lesen die 59.676 Einträge im Anima-Index von ThetaCursed als einzelne Tags. [Ressourcen und Lizenz](resources/README.md)

## 0.5.0 — 2026-12-22

Mit **Save Image (Oneko)** enthält das Paket 50 Nodes. Die neue Node lässt sich unter **Oneko → 06 Image → Save** auswählen. Bestehende Workflows bleiben unverändert.

- Jeder Batch-Eintrag erhält eine eigene Datei. Die Node öffnet und dekodiert das geschriebene Bild, prüft Format und Abmessungen und gibt erst dann den endgültigen Dateinamen frei. Bei einem Schreibfehler gibt es bis zu zwei weitere Versuche.
- In der Vorschau stehen Dateiname, Maße und Dateigröße. Klicke ins Bild und blättere mit **←** und **→** durch die letzten 50 Bilder im aktuellen Tab.
- PNG, WebP und JPEG unterstützen Workflow-Metadaten. Bei JPEG liegt ein mitgelieferter Workflow zusätzlich als JSON neben dem Bild. Der IMAGE-Ausgang gibt den ursprünglichen Batch weiter.

Nach dem Update ComfyUI neu starten und die Browserseite neu laden. [Beispiel ohne Modell](examples/oneko_save_image.json) · [Bedienung](examples/README.md#save-image)

## 0.4.0 — 2026-12-20

Die Sammlung umfasst **49 öffentliche Nodes**. Nach dem Update ComfyUI neu starten und die Browserseite neu laden. [Hinweise für bestehende Workflows](docs/MIGRATION.md)

- **Ollama Reference Prompt** verarbeitet Text und Referenzbilder mit wählbarer Rolle und Position. Die Node liefert einen fertigen Prompt, sechs Eingaben für den Prompt Refiner oder beides. [Beispiel mit verbundenen Nodes](examples/oneko_ollama_reference_refiner.json)

- **Ollama-Modellwechsel** wartet auf die Bestätigung, dass das Modell entladen wurde, bevor der Workflow fortgesetzt wird.

- **MOSS-Tags für Ganzkörperaufnahmen** geben mehr Platz über dem Kopf und unter den Füßen vor. Bei ausdrücklich gewünschter Kameranähe bleibt die Distanzangabe aus. Im Pink-Winter-Vergleich stieg der kleinste sichtbare Abstand zum Bildrand über drei Seeds von rund 5 auf 30 Pixel. [Prüfprotokoll](docs/VALIDIERUNG.md)

- **MOSS-Ganzkörperaufnahmen** berücksichtigen bei einer stehenden Person den Freiraum über dem Kopf und unter beiden Füßen. Die angegebene Stiefelhöhe bleibt in Beschreibung, Tags und JSON-Layout erhalten. Für das Layout gibt es eine kleinere Personenbox mit mehr Platz am unteren Bildrand. [Beispiel](examples/README.md#moss-ollama-prompt-refiner)

- **Anima-Ganzkörperaufnahmen** berücksichtigen jetzt die Füße im Bild und die angegebene Schafthöhe der Stiefel. Beim erneuten Pink-Winter-Test mit AnimaBreeze blieben beide Stiefel bei allen drei Seeds innerhalb des Bildes. [Prüfprotokoll](docs/VALIDIERUNG.md)

- **Anima in Ollama Prompt Refiner und Reference Prompt** prüft die Personenzahl in Tagzeile und Beschreibung getrennt. Die Nodes bereinigen doppelte Qualitätsangaben, prüfen wichtige Kleidungsdetails und berücksichtigen bei gewünschten Ganzkörperaufnahmen den Platz über dem Kopf und unter den Füßen. Der Refiner kann vollständige Absätze aus der Vorlage wiederherstellen. [Beispiele](examples/README.md#anima-mit-ollama)

- **MOSS-Einzelmotive** behalten eine eindeutige Personenzahl in den Tags. Refiner und Reference Prompt kürzen erkennbare doppelte Einleitungen. Für stehende Ganzfiguren plant der Refiner eine hohe Personenbox mit Platz für Kopf und Füße und ordnet getragene Kleidung der Person zu. [Beispiel mit Ganzfigur](examples/README.md#moss-ollama-prompt-refiner)

- **Ollama Prompt Refiner und Reference Prompt** prüfen erkannte Personenzahlen sowie MOSS-Bildschrift. Bei MOSS stehen Bildmedium und Komposition am Anfang. Der Refiner bietet zusätzlich sortierte Tags, ein experimentelles JSON-Layout und den optionalen Negativprompt aus dem MOSS-Guide. Anima übernimmt explizite Künstler- und Score-Tags und verzichtet auf automatische Pony-Scores. [Anleitung](examples/README.md#moss-ollama-prompt-refiner)

- **Diffusion Model + CLIP + VAE Cycler:** Ein aktiver Modellfilter begrenzt jetzt auch die Auswahlliste und die Auftragsübergabe. Fehlende Modelle werden nur durch passende Treffer ersetzt; ohne Treffer oder bei ungültigem Regex stoppt der Auftrag mit einer Meldung. `fixed`, verbundene Modelleingänge und gespeicherte Widgetpositionen bleiben erhalten.

- **HiResFix Tiled:** optionale Wavelet-Farbkorrektur nach dem Zusammensetzen aller Tiles. `color_correction=wavelet` übernimmt grobe Farben und Helligkeit vom ursprünglichen Eingabebild; `color_strength` regelt die Mischung. Vorgabe `none` erhält bestehende Workflows. Verwendet Cores Transfer Color aus ComfyUI 0.47.0; Beispiel 04 zeigt die aktivierte Option.

## 0.3.0 — 2026-11-26

Die Sammlung wächst von 45 auf **48 öffentliche Nodes**. Neu sind reproduzierbare Zufallsänderungen an Conditioning und Modellgewichten sowie Ollama Hero Portrait.

### Neue Funktionen

- **Conditioning Token Randomize:** mischt kodierte Tokenvektoren mit Zufallsrichtungen derselben Länge. Stärke 0–1, fester Seed und wählbarer Tokenbereich; Stärke 0 reicht das Original unverändert weiter. Animas T5-Adapterdaten bleiben erhalten. Mit gültigem Oneko-Encoder-Kontext schützt MOSS seine Rollen-, Thinking- und Sondertoken.
- **Model Weight Randomize:** verändert unterstützte Gewichtsmatrizen und Faltungskernel über Cores ModelPatcher am geklonten Inferenzmodell. Stärke 0–1 und Seed bestimmen die Mischung; Checkpointdateien bleiben unverändert. Blockauswahl für Core-UNets sowie frühe, mittlere und späte Transformer-Blöcke bei Anima und MOSS-Image.
- **Fünf Randomizer-Beispiele:** einzelne Token-/Gewichtsvergleiche, ein UNet-Blockvergleich bei 0,040 sowie Anima- und MOSS-Vorlagen. Feste Seeds und eine gemeinsame Sigma-Folge machen die jeweiligen Vergleiche nachvollziehbar.
- **Ollama Hero Portrait:** erzeugt Prompts aus Helden-XML oder Text, mit Pose, Hintergrund, Bildausschnitt, Stil und Detailgrad. Lokale Dateiauswahl, automatische Dateirotation, Begriffserklärungen und Heldenname als Dateinamen-Ausgang ergänzen die Node. Zahlenangaben und Inventarübersetzungen werden geprüft; ungültige Inventarübersetzungen erhalten einen dokumentierten Fallback. Dateizugriffe sind auf freigegebene Ordner begrenzt.
- **Sampling:** `profile_blend` mischt Noise-Profile mit Gaussian, `gaussian_detail` ergänzt eine steuerbare Frequenzanhebung. `detail_boost` und `detail_start` steuern eine späte Detailkorrektur im Universal Noise Sampler Advanced.
- **Weitere Erweiterungen:** DiT Block Noise unterstützt Anima und AuraFlow; Empty Latent Aspect Ratio ergänzt Banner- und Wallpaper-Presets. Der Node-Katalog beschreibt Modellkompatibilität und benötigte Core-Funktionen.

### Update und Validierung

- Nach dem Update ComfyUI nach Abschluss laufender Aufträge neu starten und die Browserseite neu laden. Modellnamen in den Beispielen durch lokal vorhandene Dateien ersetzen. Neue Randomizer starten mit Stärke 0.
- IDs und bestehende Anschlüsse bleiben erhalten. Neue Advanced-Sampler-Nodes starten mit `detail_boost=0.10` und `detail_start=0.65`; API-Prompts ohne `detail_boost` behalten den neutralen Fallback 0. Für Hero-Dokumente außerhalb des Eingabeordners zusätzliche Ordner ausdrücklich freigeben. [Migration und Bedienung](docs/MIGRATION.md).
- **1.508 Python-Tests und 66 Untertests bestanden, 2 Tests übersprungen; 73 JavaScript-Tests bestanden.** Geprüft mit ComfyUI 0.46.0, Python 3.12.10 und PyTorch 2.11.0+cu130. Frühere GPU-Funktionsläufe der Randomizer mit Pony XL, Anima und MOSS-Image ergänzen die CPU-Releaseprüfung. Die gestalterische Wirkung bleibt modell-, seed- und stärkenabhängig. [Prüfumfang](docs/VALIDIERUNG.md).

## 0.2.1 — 2026-11-15

- HiResFix bindet Noise und interne Referenzen über Cores `OUTER_SAMPLE` an ein geklontes Modell. Die globale Samplingfunktion von USDU wird auch bei Fehlern nicht mehr ersetzt; bestehende Modellwrapper bleiben aktiv.
- Explizite Preview-Methoden gelten pro Sampler-Callback. Cores globale Preview-Einstellung bleibt unverändert; `default` verwendet weiterhin den nativen Core-Pfad.
- **1.050 Python-Tests und 66 Untertests bestanden**, einschließlich CPU-Ergebnisvergleichen und überlappenden Erfolgs-/Fehlerläufen. Eigene gemeinsame Laufzeitzustände des externen USDU-Pakets bleiben außerhalb dieser Korrektur; [Prüfumfang und Grenzen](docs/VALIDIERUNG.md).
- README klargestellt: aktuell **45 Nodes** seit 0.2.0; **40** war die ursprüngliche Auswahl für 0.1.0.
- **8 JavaScript-Tests** und nativer Import samt Eingabeschemas aller **45 Nodes** bestanden. Node-IDs, Anschlüsse und gespeicherte Werte bleiben erhalten; bestehende Workflows benötigen keine Anpassung. Nach dem Update ComfyUI nach Abschluss laufender Aufträge neu starten.

## 0.2.0 — 2026-11-15

Die Sammlung wächst von 40 auf **45 öffentliche Nodes**. Schwerpunkt sind MOSS-Unterstützung, modulare Audiospuren und die Korrekturen aus der Release-Nachprüfung.

### Neue Funktionen

- **Audio Track Settings und Audio Timeline Mixer:** gebündelte Audiospuren mit Gain, Startzeit, Mute und Fades; dynamischer Mixer mit bis zu 100 stabil nummerierten Eingängen und eingebauten Masterreglern. Der Fünfspur-Mixer bleibt verfügbar.
- **Ollama Verse Maker:** Lyrics und englischen Musikstil gemeinsam erzeugen, mit Strukturreglern, frei wählbarer Liedsprache, exakten Erhaltungsvorgaben, einmaliger Antwortreparatur und Modellfreigabe. Kopierte Eingaben lösen eine Neuausarbeitung aus; Dauerläufe können den zweiten Modellversuch mit Warnung weiterverwenden.
- **Empty Latent Aspect Ratio:** Seitenverhältnisse, Größensteuerung und passende Latentformate für SD1/SDXL, SD3/FLUX.1 und MOSS/FLUX.2.
- **Experimentelles DiT Block Noise für MOSS:** einzelne Blöcke oder Bereiche, 20 Noise-Typen, Seed und Denoising-Zeitfenster. Stärke −5 bis +5, Vorgabe 0; native SLG-Skips bleiben erhalten.
- Zusätzliche MOSS-, Conditioning-, DiT-, Audio- und Verse-Maker-Beispiele sowie aktualisierter [Node-Katalog](docs/NODE_KATALOG.md).

### MOSS, Text und Conditioning

- Der kombinierte Diffusion-/CLIP-/VAE-Loader übernimmt die CLIP-Typen direkt vom Core, einschließlich MOSS.
- Beide T5/Qwen-Balancer unterstützen qwen35_9b und erhalten für MOSS die nativen positiven und negativen Textlängen. Geschützte Chat-, Thinking- und Sondertoken bleiben bei Sculpt unverändert.
- Quantisierte INT8-/ConvRot- und skalare FP8-Embedding-Tabellen werden zeilenweise dekodiert. Fortschrittsanzeige, Abbruchprüfungen und ein CPU-Fallback ohne zusätzliche GPU-Gather-Allokationen ergänzen die Suche.
- Conditioning Adjust erkennt MOSS anhand überprüfbarer Oneko-Encoder-Metadaten. Aktive Presets bearbeiten ausschließlich Nutzertext; neutrale Zustände bleiben exakt neutral.
- Ollama Prompt Refiner ergänzt das Profil moss_image für natürliche Szenenbeschreibungen, räumliche Angaben und geschützten Bildtext ohne festes Wortbudget. Reparatur und Übersetzung erhalten Ausgangstext und Stilanker; die Erkennung fremder Szenen-Presets verwendet vollständige Wörter.

### Korrekturen

- Universal KSampler verwendet die native Core-Sigmaplanung einschließlich DPM2. Gepackte mehrteilige x0-Latents werden vor der Ausgabeumrechnung getrennt; bereits verschachtelte Latents werden nicht erneut entpackt.
- Pixel Anchored Remaster und HiResFix berücksichtigen das VAE-Raster statt eines festen Faktors 8. Interne Faktor-16-Referenzen werden nach dem USDU-Zuschnitt passend zu den Ausgangsbildern zugeordnet.
- MOSS DiT Block Noise erhält den Sequenzpuffer der dynamischen Speicherverwaltung und aktualisiert nur Bildtokens; der aimdo-Speichercompilerfehler ist behoben.
- Regional Rect nutzt native Masken ohne den verwaisten DenseDiffusion-Aufruf. UNet Block Noise weist unpassende DiT-Architekturen frühzeitig zurück.
- Der Regionen-Editor berücksichtigt den Canvas-Zoom bei Mauspositionen und Trefferprüfung.
- Wan Segment Store prüft Manifest, verbleibende Framezahl und Bildform vor dem Löschen vorhandener Segmente.
- Wan Frame Sequence Assembler schreibt zunächst eine temporäre MP4. Größenfehler, Encoder-Ausnahmen, leere Encoder-Ausgabe und ungültige FPS erhalten vorhandene Videos; der Writer wird ausdrücklich geschlossen und temporäre Dateien werden entfernt.
- imageio und imageio-ffmpeg sind als Video-Abhängigkeiten deklariert; Installationshinweise wurden berichtigt.

### Update und Migration

- Nach dem Update requirements.txt mit der bestehenden ComfyUI-Python-Umgebung installieren, ComfyUI neu starten und die Browserseite neu laden.
- Bestehende öffentliche IDs und Anschlüsse bleiben erhalten. Die frühe modulare Audio-Zwischenversion benötigt die dokumentierte [manuelle Migration](docs/MIGRATION.md#modularer-audio-timeline-mixer).
- DPM2-Ergebnisse können sich trotz gleichem Seed ändern. MOSS-Balancer ignorieren target; effective_target ist das Maximum der nativen Rohzählungen. Aktives MOSS-Adjust benötigt den Kontext eines Oneko-Encoders.
- Neue HiResFix-Nodes starten mit use_reference_latent=false; gespeichertes true bleibt erhalten. Neue Sculpt-Balancer starten positiv mit 3.0 / backward / mean * attention, negativ mit 1.0 / forward / mean und top_k=64. Gespeicherte Werte bleiben erhalten.
- HiResFix benötigt Ultimate SD Upscale. Externe Faktor-16-Referenzen werden abgewiesen; ohne Samplingmaske gibt es keine progressive Differential Diffusion. DiT-Noise bleibt experimentell, globale USDU-/Preview-Eingriffe bleiben [Roadmap-Punkte](ROADMAP.md).

### Validierung

**977 Python-Tests und 66 Untertests**, **8 JavaScript-Tests** sowie nativer Import und Eingabeschemas aller **45 Nodes** bestanden. Geprüft mit ComfyUI 0.45.0, Python 3.12.10 und PyTorch 2.11.0+cu130. Die Release-Nachprüfung lief auf CPU; frühere GPU-/Ollama-/Browserprüfungen und ihre Grenzen sind im [Validierungsprotokoll](docs/VALIDIERUNG.md) dokumentiert.

## 0.1.0 — 2026-09-08

- Eigenständiges Oneko-Repository mit 40 ausgewählten Nodes für Bild, Text, Sampling, Video und Audio.
- Oneko-IDs, geordnete Kategorien und getrennte Frontend-/Ollama-Kennungen.
- 18 redundante, ältere oder vorerst externe Registrierungen aus der Startauswahl ausgeschlossen.
- Rekursiven Bildloader an den Core-Decoder angebunden und Dateifilter korrigiert.
- Ungültige Noise-Profile werden zurückgewiesen; vorhandene Seed-Personalisierungen bleiben erhalten.
- Wan-Ausgaben unter `output/oneko/wan_runs` getrennt abgelegt.
- Node-Katalog, Auswahlbegründung, Roadmap, Migrationswerkzeug und Bild-/Assembler-Beispiele ergänzt.
- CPU-Verhaltenstests und Prüfung der Paketregistrierung dokumentiert.
