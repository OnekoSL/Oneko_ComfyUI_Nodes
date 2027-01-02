# Beispiele

## Ollama CLIP Loader

Öffne [den Test für Text-Conditioning](oneko_ollama_clip_loader.json). Wähle im **Ollama CLIP Loader (Oneko)** ein Profil und einen lokalen Ollama-Tag. Bei `auto` bestimmt der Tag das Profil. Mit **Run** prüfst du beide Prompts ohne Bildmodell. Die beiden Anzeigen liefern Modell und Gerät sowie die Form und die Werteprüfung des positiven Conditionings.

| Profil | Sprachmodell | Was der Encoder liefert |
|---|---|---|
| `anima` | Qwen3 0.6B | 1.024 Werte pro Token sowie die T5-IDs und Gewichte für Animas Adapter |
| `moss_image` | Qwen3.5 9B | 4.096 Werte pro Token aus der letzten Schicht mit der MOSS-Chatvorlage |
| `krea2` | Qwen3-VL 4B | 12 Schichten mit je 2.560 Werten pro Token |

Im Bildworkflow verbindest du `CLIP` mit den positiven und negativen **CLIP Text Encode**-Nodes oder mit dem Oneko-Balancer. Das Bildmodell und die VAE bleiben separat. `device=auto` nutzt ComfyUIs Gerätewahl. Mit `cpu` bleibt mehr Grafikspeicher fürs Bild frei. `gpu` verlangt ein verfügbares Beschleunigergerät. Der Loader ist für Textprompts ausgelegt. Bildreferenzen, Chat und Textgenerierung erfordern andere Nodes.

**Voraussetzungen.** ComfyUI muss den gewählten Encoder enthalten. Aktiviere [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) mit seinen Abhängigkeiten. Die Gewichte stammen aus einem lokalen Ollama-Modell mit einer GGUF-Modellschicht. Projektoren werden übersprungen. Der Loader liest das Modell direkt, ohne Ollama-Dienst, Netzwerk oder zusätzliche Modelldatei. Beim Wechsel auf einen anderen Fine-Tune kann sich die Bildwirkung ändern.

**Modellverzeichnis.** Der Loader sucht in dieser Reihenfolge nach dem Pfad zum gemeinsamen Ordner von `blobs` und `manifests` bzw. `manifests-v2`.

1. Umgebungsvariable `ONEKO_OLLAMA_MODELS`
2. Feld `models_dir` in `ComfyUI/user/__oneko/ollama_clip.json`, zum Beispiel `{"models_dir":"D:/Ollama/models"}`
3. Umgebungsvariable `OLLAMA_MODELS`
4. `~/.ollama/models`

Nach einer Installation oder einem Modellwechsel aktualisierst du die Modellliste in ComfyUI. Mehrere Tags für dieselben Gewichte erscheinen unter dem kürzesten Namen. Architektur, Breite und Schichtzahl bestimmen die Zuordnung. Abweichende Tensorlayouts können eine weitere Anpassung erfordern.

## Zentrale Modelldatenbank

Öffne [oneko_cycler_sampling.json](oneko_cycler_sampling.json) in einem eigenen Tab. Das Beispiel steuert zwei Sampler direkt aus dem **Diffusion Model + CLIP + VAE Cycler Loader**. Wähle im Loader ein installiertes Anima-Modell und den passenden Textencoder und die VAE. **JSON View** zeigt die gewählten Werte. Für den **Checkpoint Cycler Loader** gelten dieselben zusätzlichen Anschlüsse.

1. Stelle `sampler_mode` auf **Automatisch** und `sampler_profile` auf **Oneko (2 Phasen)**. Für einen einzelnen KSampler wähle **Core (1 Phase)**. Die [Anschlusstabelle](#auto-sampler-settings) gilt auch für die gleichnamigen Ausgänge am Loader.
2. Klicke auf **Modelldatenbank öffnen …**. Bei aktiviertem Modellwechsel kann im Loader bereits die nächste Datei stehen. Mit **Zuletzt berechnete Datei wählen** bearbeitest du die Datei des letzten Laufs.
3. Wähle **Eine Modelldatei** und kontrolliere Ordner und Dateiname. Ändere nur die gewünschten Felder und klicke auf **Speichern**. Mit **Vorgabe löschen** entfernst du die manuellen Werte für alle Workflows. Die Modelldatei und deren Ersterkennung bleiben erhalten.
4. Die separate Node **Auto Sampler Settings** verwendet dieselben Einträge. Wenn du sie verwendest, kann `sampler_mode` im Loader auf **Aus** bleiben. Ihr eigener Modus entscheidet über die Variante.

**Automatische Ersterkennung**

Beim ersten Laden einer Datei mit aktiver Samplersteuerung speichern die Cycler die erkannten Werte automatisch. Die separate Node **Auto Sampler Settings** erfasst die Werte ebenfalls, sobald sie ein Modell mit auflösbarer Quelldatei verarbeitet. Beide Wege verwenden denselben Eintrag. Bei `sampler_mode = Aus` schreibt der Loader selbst nichts. Das Öffnen der Modellauswahl und das bloße Auflisten von Dateien erzeugen keine Einträge.

Der Editor zeigt die Felder der Ersterkennung als **Erstwert** und eigene Dateivorgaben als **Manuell**. Der Erstwert dokumentiert das damalige Profil und die ursprüngliche Erkennung. Die Berechnung verwendet weiterhin die aktuellen Einstellungen. Ein Wechsel zu einem anderen Profil oder eine für diesen Workflow erzwungene Variante überschreibt den Erstwert nicht. Bereits vorhandene manuelle Werte bleiben auch dann erhalten, wenn die Datei zum ersten Mal automatisch erfasst wird.

**Beispiel für ein neues MOSS-Modell**

Ein MOSS-Standardmodell startet mit zwei Phasen bei 30 Steps, CFG 3 und Wechsel nach 18 Schritten. Änderst du nur CFG auf 3,5, wird nur CFG als manuelle Dateivorgabe gespeichert. Für Steps und Wechsel gelten weiterhin die jeweiligen Typ- bzw. Profilwerte. Bei 35 Steps wechselt die Automatik beispielsweise nach 21 Schritten. Die tatsächlich verwendeten Werte siehst du in `info`.

**Freie Modelltypen**

Wähle unter **Gültig für** den Eintrag **Einen Modelltyp**. Gib einen eigenen Namen ein, zum Beispiel `Landschaft XL`, und speichere die gemeinsamen Werte. Weise denselben Typ anschließend den gewünschten Dateien zu. Wenn eine Architektur in ComfyUI bereits denselben Namen liefert, reicht die Typvorgabe allein.

Das optionale Feld `model_type` in den erweiterten Node-Einstellungen überschreibt den erkannten oder gespeicherten Typ für den jeweiligen Workflow. Lass es bei einem gemischten Ordner leer. Die Typbezeichnung ist frei und steuert nur die Sampler-Vorgaben. ComfyUI muss die Modellarchitektur laden können. Textencoder, `clip_type` und VAE wählst du wie bisher.

**Reihenfolge der Einstellungen**

- Für die Variante gilt zuerst die manuelle Wahl **Standard** oder **Turbo**. Im Automatikmodus folgen die bisherigen `rules` der separaten Node, die Dateivorgabe der Datenbank, die Erkennung über Dateiname und Header, die Typvorgabe und schließlich die Annahme der Modellfamilie.
- Für Steps, CFG, beide Sampler, Scheduler, Phasenwechsel und AuraFlow-Shift gilt pro Feld zuerst der Dateiwert, dann der Typwert und zuletzt das eingebaute Profil. Explizit als Standard oder Turbo gespeicherte Werte gelten nur für die passende Variante. Mit automatischer Variante gelten sie für beide.
- `info` dokumentiert Architektur, verwendeten Typ, Datei, Variante und eventuelle Warnungen. `Ersterkennung gespeichert` zeigt an, ob bereits ein Erstwert vorhanden ist. `Datenbank` nennt die angewandten manuellen Vorgaben und kann deshalb leer sein. Bei einem Schreibfehler läuft die Berechnung weiter.

**Speicherort und Dateiformat**

Die lokale Datei liegt unter `ComfyUI/user/__oneko/model_database.json` beziehungsweise im konfigurierten ComfyUI-Benutzerverzeichnis. Der Editor arbeitet über die lokale ComfyUI-Verbindung. Beim Speichern wird die JSON-Datei atomar ersetzt. Neue Ersterkennungen im Hintergrund lassen einen offenen Editor gültig. Hat jemand inzwischen manuelle Vorgaben geändert, öffne den Editor erneut.

Der Bereich `detected` wird bei der ersten Erkennung automatisch ergänzt. Verwende für eigene Einstellungen die Bereiche `models` und `model_types`. Beide haben Vorrang vor den eingebauten Profilwerten. Vorhandene Datenbanken bleiben ohne Konvertierung nutzbar.

Ein mögliches Beispiel mit einer gemeinsamen Vorgabe und einer abweichenden Schrittzahl pro Datei sieht so aus.

```json
{
  "version": 1,
  "model_types": {
    "Landschaft XL": { "steps": 30, "cfg": 3.5, "scheduler": "simple", "shift": 5 }
  },
  "models": {
    "diffusion_models/MOSS/MeinMix.safetensors": {
      "model_type": "Landschaft XL",
      "variant": "standard",
      "steps": 35
    }
  }
}
```

Der Editor speichert den Modellordner und den relativen Pfad. Damit können gleichnamige Dateien in verschiedenen Ordnern unterschiedliche Einstellungen erhalten. Bei manueller Pflege sind auch `sampler_name`, `sampler_name_2` und `switch_step` möglich.

## Auto Sampler Settings

Öffne [oneko_auto_sampler_settings.json](oneko_auto_sampler_settings.json) als eigenen Workflow. Der Cycler steht auf `fixed`. Wähle im Loader ein installiertes Anima-Modell, den dazugehörigen Textencoder und die VAE. Das Beispiel verwendet `OldBook_01.safetensors`, `qwen_3_06b_base.safetensors` und `qwen_image_vae.safetensors`. Für MOSS oder Krea 2 auch Textencoder, CLIP-Typ und VAE an die Modellfamilie anpassen. Das Ergebnis erscheint in der Vorschau. **JSON View** zeigt die gewählten Werte und den Grund für die Auswahl.

**Einbau in einen Workflow mit zwei Phasen**

Verbinde den `MODEL`-Ausgang des Loaders direkt mit `model` an **Auto Sampler Settings (Oneko)**. Wenn du den Shift steuerst, muss dieser Abzweig vor ModelSamplingAuraFlow liegen, sonst entsteht ein Kreis. Optional liefert der Cycler über `unet_name` oder `ckpt_name` den Dateinamen an `model_name`. Wähle `Automatisch` und `Oneko (2 Phasen)`. Ziehe die Ausgänge auf die entsprechenden Eingabefelder oder wandle die Felder vorher in Eingänge um.

| Ausgang | Ziel |
|---|---|
| `sampler_name`, `sampler_name_2` | `sampler_name` der beiden KSamplerSelect in Reihenfolge der Phasen |
| `scheduler`, `steps` | Gleichnamige Felder am gemeinsamen BasicScheduler |
| `cfg` | CFGGuider → `cfg` |
| `switch_step` | Phase 1 → `end_at_step` und Phase 2 → `start_at_step` |
| `shift_auraflow` | Optional ModelSamplingAuraFlow → `shift` mit `sampling=flow`. Den Wert nur für AuraFlow verwenden. |
| `is_turbo` | Optional ein Boolean-Schalter. Gibt die verwendete Variante einschließlich manueller Regeln an. |
| `info` | Optional JSON View (Oneko) → `text` |

Beide Universal Noise Sampler Advanced verwenden dieselben `sigmas` und denselben Guider. In Phase 1 `add_noise` aktivieren und `return_with_leftover_noise` auf `enable` stellen. Den Ausgang `output` als `latent_image` an Phase 2 geben. Dort `add_noise` ausschalten, `return_with_leftover_noise` auf `disable` und `end_at_step` auf 10000 lassen. Seed, Denoise und Rauschprofil bleiben in deinen eigenen Nodes.

**Startwerte für zwei Phasen**

| Modell | Sampler 1 → 2 | Scheduler | Steps | CFG | Wechsel nach | AuraFlow-Shift |
|---|---|---|---:|---:|---:|---:|
| Anima Standard | res_2m_ode → sonar_euler | beta57 | 36 | 4,5 | 22 | 3 |
| Anima Turbo | euler → euler | simple | 10 | 1 | 6 | 3 |
| MOSS Standard | res_2m_ode → sonar_euler | simple | 30 | 3 | 18 | 5 |
| MOSS Turbo (experimentell) | euler → euler | simple | 8 | 1 | 5 | 5 |
| Krea 2 Turbo | euler → euler | simple | 8 | 1 | 5 | 3,158 |
| Krea 2 RAW | euler → euler | simple | 52 | 4,5 | 31 | 3,158 |

Die Node berechnet den Wechsel bei etwa 60 Prozent der Gesamtschritte. Für Krea 2 entspricht der AuraFlow-Faktor `exp(1,15)` dem nativen Flux-Shift von 1,15. Fehlen die Erweiterungen für `res_2m_ode` oder `sonar_euler`, verwendet die Node verfügbare Core-Sampler und nennt die fehlenden Sampler in `info`.

**Ein einzelner KSampler** verwendet das Profil `Core (1 Phase)`. Verbinde nur `sampler_name`, `scheduler`, `steps` und `cfg`. Anima Standard erhält `er_sde` mit `simple`, 36 Steps und CFG 4,5. MOSS Standard erhält `er_sde` mit `simple`, 25 Steps und CFG 2,5. Die übrigen Varianten behalten die Werte aus der Tabelle.

**Erkennung und Ausnahmen**

Die Modellfamilie kommt bevorzugt aus dem geladenen Modell. Hinweise auf die Variante liefern explizite Turbo-Felder, Dateiname, Modelltitel und die im Safetensors-Header gespeicherten Modellquellen. Bei eingebetteten ComfyUI-Prompts verfolgt die Node die Eingänge des gespeicherten Modells. Separate Vorschauzweige und ausgeschaltete LoRAs zählen dabei nicht. Später im laufenden Workflow zugeschaltete LoRAs erkennt die Node am Loader nicht.

Bei einer einzelnen unklaren Quelle prüft die Node höchstens einen weiteren Safetensors-Header im selben Ordner. JSON View kennzeichnet diese Zuordnung als abgeleitet. Ein übereinstimmender Dateiname garantiert keine identische Modellversion.

Bei fehlender oder widersprüchlicher Herkunft kann eine Zuordnung unsicher sein. Dann steht in `info` eine **Annahme**. Anima und MOSS starten mit Standard, Krea 2 mit Turbo. Andere Modellfamilien erhalten generische Startwerte. Lass dort `shift_auraflow` frei.

Unter den erweiterten Einstellungen kannst du in `rules` für einzelne Dateien eine Variante festlegen. Pro Zeile gilt der vollständige Dateiname mit Endung ohne Ordner. Groß- und Kleinschreibung sind egal.

```text
MeinMix.safetensors = turbo
MeinKreaModell.safetensors = standard
```

Diese Regeln gelten nur im Modus `Automatisch`. Mit `Standard` oder `Turbo` erzwingst du die Variante für alle Dateien des aktuellen Durchlaufs.

## Save Image

Öffne [oneko_save_image.json](oneko_save_image.json) und klicke auf **Run**. Zwei Farbflächen landen als einzelne Dateien in `output/Oneko/Test`. Das Beispiel braucht kein Modell. Klicke auf die Vorschau und blättere mit **←** und **→**. Der Dateiname öffnet das Original.

**Letzte 10 Bilder** zeigt die Position innerhalb der zehn neuesten Einträge pro Tab, Workflow, Node und Präfix. Bei 10 / 10 rückt jedes neue Bild ans Ende und ersetzt den ältesten Eintrag in der Vorschau. Bei knappem Browserspeicher kann der Verlauf nach dem Neuladen kürzer sein. Beim Schließen des Tabs kann er enden. Alle gespeicherten Dateien bleiben im Ausgabeordner.

Für eigene Bilder verbinde `IMAGE` vom VAE Decode mit `images`. Trage bei `filename_prefix` beispielsweise `bild/moss_04` ein oder verbinde dort deinen String. Für dynamische String-Quellen wird der Verlauf nach der angeschlossenen Node gruppiert. Den unveränderten IMAGE-Batch kannst du am Ausgang weiterverwenden. Bei jedem Auftrag speichert die Node erneut, auch bei gleichem Seed.

- **PNG** ist verlustfrei. `png_compression` von 0 bis 9 steuert den Rechenaufwand und die Dateigröße.
- **WebP** verwendet `quality` von 1 bis 100. Bei 100 speichert die Node verlustfrei.
- **JPEG** verwendet `quality` von 1 bis 100 und legt transparente Bereiche auf Weiß. Der Workflow liegt zusätzlich als ladbare `.workflow.json` neben dem Bild. Bei zu großen EXIF-Daten enthält `.metadata.json` die vollständigen Metadaten.

ComfyUI muss Workflow-Daten mitliefern, damit sie gespeichert werden können. Mit `--disable-metadata` entfallen eingebettete Daten und JSON-Dateien. Die Node dekodiert jede geschriebene Datei und prüft Maße und Format. Bei einem Schreibfehler versucht sie es bis zu zweimal erneut. Bereits erfolgreich geschriebene Bilder bleiben bei einem späteren Fehler im Batch erhalten.

## Ollama Regional Conditioning

Im [Beispiel mit zwei Booten](oneko_ollama_regional_conditioning.json) soll das linke Boot die erste Farbe erhalten, das rechte die zweite. Beide Farbflächen entstehen im Workflow. Ersetze sie bei Bedarf durch eigene Bilder und passe Rolle und Position an. **Region 1** folgt der Aufteilung nach links oder oben, **Region 2** nach rechts oder unten. Mehrere Bilder dürfen dieselbe Region beschreiben. Für reine Texteingaben genügt die gewünschte Szene mit null Bildeingängen.

1. Wähle zusammenpassende Dateien für Bildmodell, Textencoder und VAE. Im Core-CLIP-Loader funktioniert Anima mit Qwen3 0,6B und `stable_diffusion`, Krea 2 mit Qwen3-VL 4B und `krea2`, MOSS mit Qwen3.5 9B und `moss_image`. Das Beispiel verwendet Sampling-Werte für Anima.
2. Verbinde den `CLIP`-Ausgang mit **Ollama Regional Conditioning (Oneko)** unter **Oneko → 04 Regional → Encode**. Prüfe unten das [Zielmodell](#zielmodell). Wähle für Bildreferenzen ein installiertes Ollama-Modell mit Bildverständnis. Der Detailgrad startet bei **Kompakt**.
3. Verbinde `positive` und `negative` mit dem Sampler. Die Vorschau zeigt das Bild, die Maske der ersten Region und den `report` mit den drei Texten. Ollama beschreibt die Referenzen. Die Masken begrenzen, wo die lokalen Texte wirken. Eine exakte Pose oder Identität lässt sich so nicht erzwingen.

**Regionalmodus** bleibt für bisherige Workflows auf **Standard**. Für zwei Figuren in einer gemeinsamen Handlung wähle **Zwei Motive**. Gib für die Referenzen der beiden Figuren jeweils die passende Region an. Bei einem gemeinsamen Bild mit der Rolle **Pose** wähle **Automatisch**. So kann Ollama die Interaktion beider Figuren auf neue Motive übertragen. Setze die Bildeingänge auf null, wenn du nur mit Text arbeitest.

Für eine gemeinsame [Stilreferenz](#stilreferenz) wählst du **Style** und **Automatisch**. Prüfe bei den ersten beiden Eingängen die Position. Dort ist mit zwei Bildern zunächst **Region 1** bzw. **Region 2** ausgewählt.

**Zwei Figuren mit Kleidung aus Vorlagen**

Verbinde jede der beiden Bildquellen zweimal. Wähle **4 Bilder** und **Zwei Motive**. Für das erste Bild nimm **Person** und **Kleidung** mit **Region 1**, für das zweite dieselben Rollen mit **Region 2**. Als Szene genügt etwa „Zwei erwachsene Frauen umarmen sich lächelnd. Übernimm die Kleidung aus den Vorlagen.“ Zum Tauschen der Figuren wechsle beide Bildquellen, sodass Person und Kleidung zusammenbleiben.

Bei **Zwei Motive** und bei den XL-Profilen auch im **Standard** übernimmt die Node erkannte Kleidungsstücke und Accessoires aus fest zugeordneten Beobachtungen in den Regionaltext. Die Zeilen **Referenz** im Bericht zeigen, ob die Beschreibungen vollständig vorlagen oder wie viele die Node übernommen hat. Vollständige, richtig zugeordnete Texte bleiben erhalten. Ein erkanntes Hauptkleidungsstück ersetzt ein abweichendes generiertes Outfit. Eine einzelne Brosche ergänzt es. Bei separaten Masken gehören Kopfschmuck und Brillen zum Detailtext, ein Helm in der Hand zum Haupttext. Eigene Detailtexte behalten Vorrang. Bei konkreten Kleidungswünschen im Szenentext überlässt die Node den betreffenden Bereich der Textgenerierung. Ohne feste Zuordnung rät sie keine Seite. Die Zuordnung im Text kann im fertigen Bild abweichen.

> Zwei fast identische erwachsene Schwestern mit braunem Bob umarmen sich lächelnd. Links trägt eine ein blau-weiß quer gestreiftes Langarmshirt mit Streifen bis zum Handgelenk und eine runde schwarze Brille. Rechts trägt die andere eine einfarbig rote, langärmelige Strickjacke mit Goldknöpfen und eine goldene Sternspange.

Die gemeinsame Szene enthält die Handlung, die Kleidungsarten und eine gemeinsame Farbpalette. Die Regionen ordnen Farbe und Muster zu. Wenn Ollama zwei unterscheidbare Kopfaccessoires oder ein gemustertes und ein einfarbiges Outfit erkennt, ergänzt die Node passende Ausschlussregeln. Prüfe die erzeugten Texte im `report`. **Zwei Motive · Farben nur regional** lässt die erzeugte gemeinsame Palette weg. Diese Variante ist ein Versuch für Fälle, in denen etwa MOSS die Farben mischt. Fertig angeschlossene Szenentexte bleiben unverändert.

**Stärkeverlauf** auf **Nach Modus** hält die Stärke im Standard konstant. Bei zwei Motiven gelten für die ersten 30 %, die mittleren 40 % und die letzten 30 % des gewählten Zeitfensters die Faktoren **0,75 / 0,40 / 0,75**. Für den getesteten Verlauf lass beide Stärken auf **1** und das Zeitfenster auf **0 bis 1**. Du kannst **Konstant** und **Drei Stufen** auch unabhängig vom Regionalmodus wählen.

**Masken und Details** kannst du wie im Versuch getrennt einspeisen. Verbinde die Oberkörper samt Ärmeln mit `mask_1` und `mask_2`, die Köpfe samt Haaren mit `detail_mask_1` und `detail_mask_2`. Die Node verwendet vorhandene Masken. Sie berechnet keine Segmentierung und verschiebt die Masken bei einem Seedwechsel nicht. Ohne passende Detailmaske ergänzt der Detailtext den jeweiligen Haupttext. Die Stärke eines Motivs gilt auch für seine Details. Eigene Detailtexte an `detail_1_prompt` und `detail_2_prompt` ersetzen die erzeugten Details. Mit den drei externen Haupttexten und zwei Detailtexten kannst du alle fünf Texte ohne Ollama kodieren.

**Aufteilung und Stärke.** Wähle links/rechts oder oben/unten aus Betrachtersicht. Die Teilung `0,5` setzt die Grenze in die Mitte. Ein Übergang von `0,1` umfasst zehn Prozent der Breite oder Höhe. Eine eigene Hauptmaske erzeugt automatisch die Gegenmaske. Zwei eigene Masken dürfen sich überlappen oder Bereiche frei lassen. Die Node skaliert sie auf die eingestellte Bildgröße.

**Farbreferenzen.** Bei der Rolle **Farbpalette** liest Oneko einfarbige Flächen direkt aus. Ollama erhält den Farbnamen und den genauen sRGB-Wert. Die Node entfernt automatisch ergänzte Farbcodes in Klammern wie `(#E5232A)` vor dem Kodieren, weil das Bildmodell sie als Aufschrift zeichnen kann. Codes aus deinem Szenentext und extern gelieferte Prompts bleiben erhalten.

Die gemeinsame Szene bleibt überall aktiv. Bei einer weißen Maske und lokaler Stärke `1` gewichtet der Core-Sampler die globale und die lokale Vorhersage gleich, wenn keine weitere Region hineinreicht. Stärke `0` schaltet die jeweilige Region aus. **Regionen ab** und **Regionen bis** begrenzen den Einfluss beider Regionen im Samplingverlauf. Der Negativprompt bleibt global. Bei CFG 1, etwa mit Krea 2 Turbo, hat er im üblichen Sampler keine Wirkung.

**Masken testen, ohne Ollama erneut aufzurufen.** Stelle **Ollama Reference Prompt** passend zum Modell auf **Beides**. Verbinde `prompt` mit `scene_prompt`, `left` mit `region_1_prompt` und `right` mit `region_2_prompt`. Für die waagerechte Grenze verwende `top` und `bottom`. Sind alle drei Texte angeschlossen, überspringt die neue Node die eigene Bildanalyse. Leere Regionaltexte bleiben inaktiv. Vergleiche bei festem Sampler-Seed zuerst beide Stärken auf `0`, dann beide auf `1`.

**Wenn zwei Motive verschmelzen**, nenne Anzahl und Anordnung im Szenentext und lasse die Regionen später einsetzen. Im Anima-Vergleich mit zwei Booten, 768 × 512 Pixeln, Seed 4711, 22 Schritten und lokaler Stärke 1,5 ergab der Start bei `0` ein einzelnes zweifarbiges Boot. Bei **Regionen ab** `0,32` entstanden zwei Boote. Beim Tausch der beiden Regionaltexte wechselten die Farben die Seiten. Der geeignete Startwert hängt vom Motiv und Modell ab.

### Mimik absichern

Für Anima, Krea 2 und MOSS ist **Mimik absichern** in allen drei Regionalmodi eingeschaltet. Beschreibe etwa „Zwei erwachsene Schwestern umarmen sich Wange an Wange auf einer Gartenbank.“ Verwende für jedes Gesicht ein eigenes Bild mit gut sichtbaren Augen und Mund.

Bei fest zugeordneter Mimik steht die gemeinsame Handlung im Szenentext vor den Angaben zu Stil und Gesichtsausdrücken. So beginnt die Beschreibung mit der Umarmung. Die Merkmale der einzelnen Gesichter bleiben zusätzlich in den jeweiligen Regionen erhalten. Im Bericht kannst du die Reihenfolge unter **Szene** prüfen.

| Vorlage | Rolle | Position |
|---|---|---|
| Schiefes Schmunzeln | Gesichtsausdruck | Region 1 |
| Zwinkern mit sichtbaren Zähnen | Gesichtsausdruck | Region 2 |
| Optionales Stilbild | Style | Automatisch |

Bei **Links / Rechts** steht die erste Region links, bei **Oben / Unten** oben. Die Zuordnung folgt der Position, unabhängig von der Reihenfolge der Bilder. Das Sehmodell prüft beide Augen einzeln, die Brauen, die Lippen, die Zähne und die Mundwinkel. Der Bericht zeigt unter **Mimik** die abgesicherten Merkmale pro Region. Die Node übernimmt diese Merkmale mit Positionsangabe in die gemeinsame Szene und zusätzlich in den Kopftext. Mit einer Detailmaske wirkt der lokale Teil innerhalb dieser Maske. Ohne Detailmaske steht er im Regionaltext. Die gemeinsame Szene wirkt über den gesamten Samplingverlauf. Ein Zwinkern kann im Ergebnis gespiegelt sein.

Gib den Gesichtsausdruck nur im Szenentext vor, wenn du die Referenz überschreiben willst. Eine Vorgabe wie „Beide lächeln“ betrifft beide Figuren. Ein eigener Detailtext, Stärke 0 oder ein leeres regionales Zeitfenster schaltet die Absicherung für die entsprechende Region aus. Bei automatischer Position, mehreren Mimikvorlagen für dieselbe Position oder unklaren Merkmalen entscheidet die Node keine zusätzliche Zuordnung. Externe Haupttexte bleiben unverändert. Für die frühere Verarbeitung schalte **Mimik absichern** aus. Ein zusätzlicher manueller Mimiktext ist mit der automatischen Variante meist überflüssig.

### Zielmodell

**Automatisch** prüft die Tokenizer des angeschlossenen Textencoders. Die Auswahl ändert die Schreibweise der von Ollama erstellten Prompts. Das Bildmodell wählst du weiterhin im Loader. Alle drei fertig angeschlossenen Haupttexte umgehen Ollama und die automatische Tag-Ergänzung. Der Negativprompt bleibt dein eigener Text.

| Auswahl | Encoder | Wirkung |
|---|---|---|
| Anima | Qwen3 0,6B und T5 | Bisheriges Anima-Profil |
| Krea 2 | Qwen3-VL 4B | Bisheriges Krea-2-Profil |
| MOSS | Qwen3.5 9B | Bisheriges MOSS-Profil |
| SDXL | CLIP-L und CLIP-G | Automatische Wahl bei genau diesen beiden Strängen. Kompakte englische Bildbeschreibungen |
| Pony V6 | CLIP-L und CLIP-G | Manuelle Wahl. Einmalig `score_9, score_8_up, score_7_up` vor der gemeinsamen Szene. Getrennte lokale Tags |
| Illustrious XL | CLIP-L und CLIP-G | Manuelle Wahl. Kompakte Booru-Tags für die Szene, beide Regionen und die optionalen Details |

**Beispiel mit einem XL-Checkpoint.** Verbinde `CLIP` vom **Load Checkpoint** mit der Regional-Node. Leite `MODEL` an den KSampler und `VAE` an VAE Decode. Verwende ein SDXL-Latent und übernimm dieselbe Bildgröße in der Node. Die Breite und Höhe gelten für alle positiven und negativen Conditionings. CLIP Sculpt berücksichtigt beide CLIP-Stränge. Die Node meldet einen unpassenden Encoder vor dem Ollama-Aufruf.

Für den Schwesternvergleich wähle **Zwei Motive**, **0 Bilder** und **Pony V6** oder **Illustrious XL**. Die gemeinsame Szene beschreibt etwa `sisters, embrace, cheek to cheek`. Links stehen `blue-white striped long-sleeved shirt, brown bob, round black glasses`, rechts `red knitted cardigan, gold buttons, brown bob, single gold star hair clip`. Mit Detailmasken können die Kopfmerkmale getrennt wirken. Kontrolliere die tatsächlichen Tags im `report`. Für einen Vergleich mit der allgemeinen SDXL-Beschreibung wechsle bei gleichem Checkpoint und Seed auf **Automatisch**.

### CLIP Sculpt in der regionalen Node

Lass `positive` und `negative` direkt mit dem Sampler verbunden. **CLIP Sculpt** startet auf **Aus**. Für das Beispiel mit den Schwestern wähle **Mein Preset · 3 / 1** und **Kleidung und Accessoires**. Über **Positiv · Sculpt** und **Negativ · Sculpt** schaltest du beide Zweige unabhängig voneinander. **Manuell** startet mit denselben Werten und gibt alle Regler frei.

| Zweig | Intensität | Methode | Normalisierung |
|---|---:|---|---|
| Positiv | 3,00 | `backward` | `mean * attention` |
| Negativ | 1,00 | `forward` | `mean` |

**Top K** ist gemeinsam auf 64 voreingestellt. Wie bei **CLIP Sculpt Text Encode** kann die Normalisierung auch bei Intensität 0 wirken. Schalte den jeweiligen Zweig für einen neutralen Vergleich ganz aus.

**Positiv** sucht im Preset nur in aktiven Regional- und Detailtexten nach Kleidungsstücken und Accessoires. Bei `She has brown hair and wears a brown coat and round black glasses.` wählt die Node `brown coat` und `round black glasses`. Die gemeinsame Szene, die ursprünglichen Prompttexte und die Masken bleiben erhalten. Die Erkennung verwendet eine Wortliste für die englischen Ollama-Texte und einige deutsche Begriffe. Seltene Bezeichnungen können fehlen. Prüfe die Treffer im `report`. Ohne Treffer bleibt die Kodierung unverändert. **Regionen und Details** erfasst die vollständigen lokalen Texte. **Nur Szene** und **Alles** beziehen den gemeinsamen Prompt ein.

**Negativ** bearbeitet den gesamten globalen Negativprompt. Für den Schwesternvergleich eignet sich etwa `swapped outfits, mixed clothing patterns, duplicate glasses, multiple hair clips`. Bei leerem Text zeigt die Node einen Hinweis und behält die normale Leerkodierung. Bei CFG 1, etwa mit Krea 2 Turbo, verwendet der übliche Sampler den negativen Zweig meist nicht.

## Ollama Reference Prompt

[Direkt zum fertigen Prompt](oneko_ollama_reference_prompt.json) · [Mit allen sechs Eingängen des MOSS-Refiners](oneko_ollama_reference_refiner.json)

Beide Vorlagen erzeugen die Farbreferenzen im Workflow. Der Kreis links erhält die Farbe von Bild 1, das Dreieck rechts die Farbe von Bild 2. Zum Ausprobieren genügt ein lokal installiertes Ollama-Modell. Die zweite Vorlage zeigt den direkten Prompt, die Gesamtszene sowie Positivprompt, Negativprompt und Bericht des Refiners. Bei MOSS darf der Negativprompt leer bleiben.

**Seed bei Korrekturen.** Bei Startwert 41 verwendet die Node für jede Referenz zunächst 41. Muss sie das Kleidungsbild erneut auswerten, erhält nur dieser Versuch 42. Auch der fertige Prompt beginnt mit 41 und eine eventuelle Textkorrektur verwendet 42. Bricht die kombinierte Ausgabe **Beides** ab, verwenden die beiden getrennten Ersatzanfragen gemeinsam den nächsten Seed. Bereits geprüfte Bildmerkmale bleiben erhalten. Dieselbe Regel gilt für die gemeinsame Bildanalyse in **Regional Conditioning** und **Hero Portrait**.

| Ausgabe | Aktive Ausgänge |
|---|---|
| Prompt | `prompt` liefert den fertigen englischen Bild- oder Videoprompt. |
| Präprompt | Sechs einzelne englische Texte liefern die Vorgaben für die gleichnamigen Eingänge des Refiners. |
| Beides | Alle sieben Texte entstehen aus derselben Bildanalyse in einer gemeinsamen Antwort. |

Ein orangefarbener Hinweis über der Node warnt, wenn ein verbundener Ausgang im gewählten Modus inaktiv ist. Bei gemischter Verkabelung aktiviert **Beides** alle Ausgänge. Wenn ein Kabel den Ausgabemodus vorgibt, entfällt die Prüfung im Browser. Die Kabel bleiben beim Umschalten erhalten. ComfyUI überspringt Zweige, die einen inaktiven Ausgang benötigen. Bei einem aktiven Präprompt bleiben unbelegte Felder als leere Texte nutzbar.

Bei **Anima** prüft die Node, ob die angeforderten Details im Prompt und in den sechs Präprompt-Feldern vorkommen. Fehlen nach einem Korrekturversuch weiterhin Details, nennt die Node sie über dem Titel und im Protokoll. Sie überspringt den unvollständigen Zweig. Im Modus **Beides** läuft der andere Zweig weiter, sofern er vollständig ist. Wenn nur der übersprungene Ausgang verbunden ist, entsteht in diesem Lauf kein Bild.

**Präprompt-Füllung** wirkt in **Präprompt** und **Beides**. **Nur Vorgaben** lässt Bereiche ohne Angaben leer. **Alle Felder ergänzen** ergänzt fehlende Gestaltung und Umgebung zur vorhandenen Handlung. Für eine möglichst enge Bindung an die Szene wählst du im Refiner zusätzlich `prompt_mode=strict`.

Bei **Nur Vorgaben** prüft die Node feste Positionen und deutsche oder englische Ortsangaben im Szenentext, in freien Rollen und im erkannten Bildaufbau der Rollen **Szene** und **Bildaufbau**. Für ein bestimmtes Detail oben im Bild gib zum Beispiel „oben ziehen Wolken vorbei“ ein oder wähle für eine Wolkenreferenz **Position → Oben**. Eine allgemeine Hintergrundvorlage allein belegt die vier Bildbereiche nicht.

| Verbindung zum Refiner | Inhalt |
|---|---|
| `word_salad` | Gesamtszene, Anzahl und Interaktion der Figuren, Hintergrund, Mitte und gewünschte Schrift |
| `style_anchor` | Übergreifende Gestaltung, Farben, Licht und Kamera. Du kannst einen eigenen Stil direkt am Refiner angeschlossen lassen. |
| `left`, `right`, `top`, `bottom` | Details für den jeweiligen Bildbereich aus Betrachtersicht |

Der Anschluss für `word_salad` sitzt am großen Textfeld des Refiners. Bei einem eigenen `style_anchor` verbindest du nur die anderen fünf Texte. Zum Prüfen einzelner Zuordnungen kannst du an jeden Ausgang zusätzlich eine **Preview Any**-Node anschließen.

Wähle für beide Nodes dasselbe **Zielmodell**. Pony V6 und Illustrious werten die vier separaten Positionsfelder bei der normalen Prompt-Erstellung nicht aus. Die Node übernimmt deshalb für diese Profile räumliche Angaben zusätzlich in `word_salad`.

Unter **Bildeingänge** wählst du 0 bis 16 Anschlüsse. **Rolle** und **Position** gelten jeweils für den ganzen Batch am Anschluss. Für unterschiedliche Einstellungen verbindest du Bilder einzeln. **Automatisch** folgt der gewünschten Szene. **Links**, **Rechts**, **Oben**, **Unten** und **Mitte** legen die Platzierung auch bei abweichenden Ortsangaben im Text fest.

Fahre mit der Maus über einen Eintrag in der offenen Rollenliste. Der Tooltip erklärt, welche Merkmale Ollama beschreibt und wann sich die Rolle eignet. Bei geschlossener Liste siehst du denselben Hinweis über **Rolle für Bild**. Für zwei Rollen aus derselben Vorlage kannst du denselben Bildausgang mit zwei Eingängen verbinden.

| Rolle | Was das Bild liefert |
|---|---|
| Motiv | Hauptmotiv, Form und charakteristische Merkmale |
| Hintergrund | Umgebung, Tageszeit und markante Details des Ortes bis an den Bildrand |
| Style | Technik, Linienführung, Pinselstrich oder fotografische Anmutung |
| Szene | Situation, Umgebung und räumliche Beziehungen |
| Person | Passende Gesichtszüge und Haare. Die Figur aus dem Szenentext hat Vorrang. |
| Farbpalette, Licht | Farbtöne oder Beleuchtung mit Lichtrichtung und Schatten |
| Gesicht | Gesichtszüge und Haare für eine bereits vorgesehene Figur |
| Gesichtsausdruck | Mimik, Stärke und sichtbare Überzeichnung an Augen, Wangen und Mund sowie grafische Zeichen |
| Pose, Kleidung | Körperhaltung und Blickrichtung oder Outfit und Accessoires |
| Kameraperspektive, Bildaufbau | Blickwinkel und Aufnahmeabstand oder Verteilung der Elemente im Bild |

**Style** mit **Automatisch** gibt die Darstellung für das ganze Bild vor. Bei **Präprompt** stehen die globalen Merkmale in `style_anchor`. Eine feste Position begrenzt den Stil auf diesen Bereich. [Vier Schalter und ein Vergleichsworkflow](#stilreferenz)

Die Node erkennt angehängte Begriffe aus `visual_art_styles.csv` vor den Qualitätsbegriffen aus `quality_tags.csv`. Mit einem globalen Stilbild lässt sie den zusätzlichen Kunststil weg. Die Qualitätsbegriffe bleiben erhalten. So wird aus `fluid pour painting` keine Anweisung, Flüssigkeit auszugießen. Ausdrücklich beschriebene Handlungen und zitierte Aufschriften bleiben erhalten.

**Hintergrund** erfasst die Tageszeit und ein markantes Merkmal der Umgebung. Zu einem Nachtwald können auch leuchtende Pilze am vorderen Wegrand gehören. **Person** überträgt passende Merkmale des Porträts. Für eine im Text gewünschte Frau lässt die Node den separat erkannten Bart eines Vorbilds weg, außer der Text nennt ihn ausdrücklich.

**Gesichtsausdruck** überträgt die Mimik des Hauptgesichts im Quellbild. Wähle zum Beispiel für das Porträt **Person → Links** und für ein zweites Bild mit einem freudigen Lächeln **Gesichtsausdruck → Links**. Eine weitere Vorlage mit **Gesichtsausdruck → Rechts** kann der rechten Figur einen verärgerten Blick geben. Die Position bezeichnet die Figur im Zielbild. Ein ausdrücklich im Szenentext gewünschter Ausdruck hat Vorrang. Erkennt Ollama keine Mimik, überspringt die Node diese Referenz mit einem Hinweis.

#### Mimik in Prompt und Präprompt

**Mimik absichern** ist voreingestellt. Das Sehmodell prüft beide Augen getrennt, außerdem Brauen, Lippen, Zähne und Mundwinkel. Beim Übertragen der erkannten Bewegungen bleiben Merkmale wie die Augenfarbe der Vorlage außen vor. Das klappt auch mit überzeichneter Mimik wie Spiralaugen, aufgeblasenen Wangen und Comic-Symbolen.

Für einen ersten Versuch schreibe „Zwei erwachsene Schwestern sitzen auf einer Gartenbank.“ Verbinde ein schmunzelndes Gesicht mit **Gesichtsausdruck → Links** und ein zwinkerndes mit **Gesichtsausdruck → Rechts**. Wähle **Beides** und prüfe `prompt`, `left` und `right`. Die Position zählt unabhängig von der Reihenfolge der Bilder. Für eine einzelne Figur genügt **Automatisch**. Ihre Mimik landet im Präprompt wie bei **Mitte** in `word_salad`.

Bei einer eindeutigen Zuordnung setzt die Node die Merkmale nach der Texterstellung ein. Dadurch kann auch ein kompakter Prompt länger werden. Bei ausdrücklichen Längenvorgaben, Pony V6, Illustrious XL, Wan 2.2 oder mehreren Mimikbildern für dieselbe Position formuliert Ollama die Merkmale selbst. Für die bisherige Analyse schalte **Mimik absichern** aus. Die Rolle **Style** bestimmt weiterhin die Darstellung.

Für Anima, Krea 2 und MOSS kannst du ergänzen „Links trägt eine Schwester eine runde schwarze Brille, rechts trägt die andere eine Sternspange.“ Die Node formuliert zuerst die geschriebene Szene ohne die separat erkannten Gesichtsausdrücke. Sie prüft auch in **Kompakt**, ob der fertige Prompt und die jeweiligen Präprompt-Felder die erkannten Vorgaben enthalten. Bei Lücken versucht sie eine Textkorrektur mit dem nächsten Seed. Eindeutig zugeordnete, fehlende Brillen und Haarspangen kann sie direkt ergänzen. Bleibt die Zuordnung widersprüchlich, erscheint ein Hinweis. Das Bildmodell kann die Zuordnung trotzdem abweichend zeichnen.

Zum Ausprobieren eignet sich die Szene „Links zeigt eine Elfe auf die Frau rechts. Die Frau hält einen goldenen Schlüssel.“ Weise der Elfe ein Bild mit weißen Augen und blauen Schocklinien zu und der Frau ein verlegenes Grinsen mit einem großen Schweißtropfen. Prüfe im fertigen Prompt, ob die Schocklinien bei der Elfe und der Tropfen bei der Frau stehen. Im Präprompt gehören diese Details zu `left` und `right`. Wie stark das Bildmodell sie zeichnet, kann variieren.

Die Node unterscheidet bei gezeichneten Gesichtern Schweißperlen und Tränen. Erkennt Ollama Sorge oder Traurigkeit zusammen mit Schweiß, offenen Augen, angehobenen Brauen und geöffnetem Mund, deutet die Node diese Kombination als Angst. Diese Zuordnung ist eine Näherung.

**Beispiel für einen Szenentext mit mehreren Figuren**

> Links hockt eine Elfe mit spitzen Ohren. Rechts steht eine Frau. Die Elfe ist außer sich vor Wut und zeigt mit dem Zeigefinger auf die Frau. Die Frau weicht voller Angst zurück. Mit beiden Händen hält sie einen großen goldenen Schlüssel vor ihrer Brust. Es ist Mitternacht. Beide Figuren sind vollständig sichtbar.

Die Node ordnet „die Elfe“ und „die Frau“ auch in Folgesätzen zu, wenn die Bezeichnung nur an einer Position vorkommt. Bei zwei gleich bezeichneten Figuren hilft es, „links“ und „rechts“ zu wiederholen. Die Zeit und die Gefühle aus dem Text haben Vorrang vor abweichenden Angaben der Vorlagen. „Mitternacht“ ergibt `midnight`, „hockt“ wird als Hocke beschrieben und „spitze Ohren“ als `pointed ears`. Aufschriften in Anführungszeichen bleiben unverändert.

Bei fehlenden Angaben zu Mimik, Tageszeit, Umgebung, Haltung, gehaltenen Gegenständen oder Bildausschnitt kann die Node den Text einmal nachbessern. Die Bilder werden dafür nicht erneut analysiert. Die Prüfung erkennt häufige deutsche und englische Formulierungen. Bei Anima, Krea 2 und MOSS kann die Node im ausführlichen Text eindeutige Lücken selbst ergänzen, etwa den fehlenden Schlüssel oder die Ganzkörperansicht. Bleiben Angaben unklar, gibt sie die bessere gültige Fassung mit einem Hinweis aus. Eine ausdrücklich begrenzte Länge hat Vorrang. Die Prüfung betrifft den Prompt. Ob die Figuren tatsächlich vollständig im Bild sind, hängt auch vom Bildmodell ab.

Für zwei Porträts ersetzt du die Farbreferenzen durch **Load Image** und wählst zweimal **Person**, einmal mit **Links** und einmal mit **Rechts**. Eine weitere Referenz mit **Kleidung** und **Rechts** liefert das Outfit für die rechte Figur. In **Gewünschte Szene** genügt „Auf einer Brücke im Regen reicht die Person links der Person rechts einen gelben Papierkranich. Links ein grüner Mantel.“ Bei Handlung, Aussehen und Kleidung hat der Text Vorrang vor den Vorlagen.

**Beispiel mit gemeinsamer Pose im Museum**

Für „Zwei erwachsene Besucherinnen betrachten ein Exponat in einem hellen Museum“ kannst du fünf Bilder verbinden.

| Bild | Rolle | Position | Inhalt |
|---|---|---|---|
| 1 | Pose | Automatisch | Zwei Figuren. Die linke beugt sich vor und zeigt auf etwas, die rechte steht aufrecht. |
| 2 | Person | Rechts | Porträt mit Brille |
| 3 | Person | Links | Porträt mit braunem Haar |
| 4 | Kleidung | Links | Orange Jacke |
| 5 | Kleidung | Rechts | Dunkelblaue Jacke |

Wenn **Person** oder **Gesicht** mindestens zwei verschiedene feste Positionen belegen, fragt die Node die Posen des Gruppenfotos getrennt für diese Positionen ab. Die Perspektive ist die des Betrachters. Ein Arm darf vor der anderen Figur liegen. Die Zuordnung richtet sich nach dem Oberkörper. Eine zusätzlich fest zugewiesene **Pose** ersetzt die Gruppenpose an dieser Position.

Ordnet das Modell dieselbe Handbewegung mehreren Figuren zu, prüft es das Gruppenfoto dafür einmal zusätzlich. Bleibt die Zuordnung unklar, übernimmt die Node nur die eindeutigen Merkmale. Sollen beide dieselbe Bewegung ausführen, gib das ausdrücklich im Szenentext an.

Beim Tausch von Bild 2 mit 3 und Bild 4 mit 5 wechseln die Besucherinnen ihre Plätze. Die Zeigegeste aus dem Gruppenfoto bleibt links. Soll die Geste mit der Person wandern, verwende eine eigene Posenreferenz und ändere ihre Position zusammen mit Porträt und Kleidung. Kontrolliere die Zuordnung in `left` und `right`, bei vertikaler Anordnung in `top` und `bottom`. Die Mitte steht in `word_salad`.

Für solche Szenen empfehlen wir das voreingestellte **HauhauCS Q6**. Prüfe in `word_salad`, wer wem etwas übergibt, und in `left` und `right`, ob die Kleidung zur richtigen Person gehört. Gemma4 Creative E2B hat im Test die Richtung einer Übergabe trotz richtiger Positionen vertauscht.

Bei einer durchgehend einfarbigen Vorlage mit einer reinen Farbrolle liest die Node den sRGB-Wert direkt aus den Pixeln. Bei Fotos entnimmt das ausgewählte Ollama-Modell die angeforderten Merkmale.

**Ollama-Modell** wählt den Prompt-Autor. Empfohlen und voreingestellt ist **Gemma-4-E4B-Uncensored-HauhauCS-Aggressive** in 6 Bit (`Q6_K_P`). **Zielmodell** legt das Format fest, etwa Z-Image für natürliche Prosa, Illustrious für Tags oder Wan 2.2 für Bewegung und Kamera. Der Ausgang `prompt` liefert den englischen `STRING` für Vorschau oder Textencoder. Anschließend entlädt die Node das Ollama-Modell. [Ollama-Installationsbefehl](../README.md#ollama-reference-prompt)

**Detailgrad** steht auf **Ausführlich**. Bei natürlichsprachlichen Profilen wie MOSS-Image sind etwa 110–170 englische Wörter das Ziel, bei Illustrious und Pony V6 etwa 20–35 Tags. **Kompakt** und **Sehr ausführlich** passen den Umfang an. Eine ausdrückliche Längenvorgabe im Text hat Vorrang. Die Regler `temperature`, `top_p` und `top_k` starten bei **1.0**, **0.95** und **64**. Sie gelten für jede Bildanalyse und für den fertigen Prompt.

### Wortwahl bei Bildanalyse und Prompt

Fahre mit der Maus über einen Regler. Der Hinweis erklärt den aktuellen Wert und nennt Startwerte zum Ausprobieren. Die folgenden Beispiele beziehen sich auf die [Ollama-Parameter](https://docs.ollama.com/modelfile#valid-parameters-and-values). Die Wirkung hängt vom Modell und von der Vorlage ab.

| Regler | Wirkung | Wann ausprobieren? |
|---|---|---|
| `temperature` | Niedrigere Werte bevorzugen naheliegende Wörter. Höhere Werte geben selteneren Formulierungen mehr Gewicht. | Teste 0,30 für möglichst ähnliche Beschreibungen einer Figur, 0,70 für etwas Variation und 1,00 als Oneko-Standard. Über 1,00 können leichter unpassende Details entstehen. |
| `top_p` | Behält so viele der wahrscheinlichsten nächsten Textbausteine, bis ihre Wahrscheinlichkeiten zusammen die Schwelle erreichen. Die Anzahl kann wechseln. | Teste 0,80, wenn du die Wortwahl gegenüber 0,95 eingrenzen möchtest. 1,00 hebt diesen Filter auf. |
| `top_k` | Begrenzt die Anzahl der möglichen nächsten Textbausteine. `top_p` kann die Auswahl weiter einschränken. | Teste 20 statt 64 für weniger Varianten. Bei 1 bleibt nur eine Wahl, bei 0 entfällt die feste Obergrenze. |

Für einen Vergleich lasse den Ollama-Seed auf **fixed** und ändere jeweils nur einen Regler. Vergleiche den Ausgang `prompt` mit **Preview Any**. Bei `temperature = 0` oder `top_k = 1` hat ein anderer Seed meist kaum Einfluss. Für weitere Varianten kannst du anschließend den Seed wechseln.

## Stilreferenz

Im [Direktvergleich](oneko_ollama_style.json) erhalten **Ollama Reference Prompt** und **Ollama Regional Conditioning** dasselbe Bild und dieselbe Szene. Ersetze `example.png` durch eine Vorlage. Wähle ein installiertes Vision-Modell. Die Vorlage verwendet `qwen3-vl:4b` und den Anima-Textencoder. Die drei Vorschauen zeigen den Prompt, den Stiltext und den Regionalbericht. Es gibt keinen Bildsampler. Beide Nodes laufen unabhängig und analysieren das Bild jeweils einmal.

Für eine Stilprobe mit zwei Schwestern wähle **Style** und **Automatisch**. Alle vier Schalter gelten gemeinsam für alle Bilder mit dieser Rolle. Jeder Schalter wählt Teile derselben Analyse aus. Schalte alle vier aus, um nur den Stilnamen zu verwenden.

| Schalter | Vorgabe | Was sich im Prompt ändert |
|---|---|---|
| Bildmedium | Ein | Medium, Papier oder Oberfläche und Farbwirkung |
| Zeichentechnik | Ein | Linien, Schattierung, Pinselstrich, Raster oder fotografische Wiedergabe |
| Ornamentik | Aus | Ziermuster, Ranken und Rahmen. Für das Jugendstilbeispiel mit Blumen einschalten. |
| Formensprache | Aus | Proportionen, Augen und Haarformen. Kann eine vorgegebene Frisur verändern. |

Die beiden Nodes verwenden die Stilvorlage als Textquelle. Das Bild geht an das gewählte Ollama-Modell. Bei Anima, Krea 2 und MOSS fügt Oneko die ausgewählten Merkmale nach der Szenenbeschreibung in den fertigen Prompt ein. Der globale Stil steht vor dem Szenentext. Bei besonderen Längenvorgaben in **Ollama Reference Prompt** oder anderen Zielprofilen arbeitet der Textgenerator die ausgewählten Merkmale direkt ins gewünschte Format ein.

**Nur den Stil auslesen.** Lass in **Ollama Reference Prompt** die Szene leer, wähle Anima, Krea 2 oder MOSS und verbinde ausschließlich ein Bild mit **Style → Automatisch**. Bei **Beides** liefern `prompt` und `style_anchor` denselben Stiltext. Die übrigen fünf Texte bleiben leer. Bei einer vollständigen Szene enthält `prompt` zusätzlich die Handlung, `word_salad` und die Positionsfelder liefern die Szenenangaben. Für die Weiterverarbeitung mit dem Refiner ist `style_anchor` vorgesehen.

**Nur eine Region gestalten.** Wähle in **Ollama Regional Conditioning** statt **Automatisch** die passende **Region 1** oder **Region 2**. Der Stil steht dann nur im zugehörigen Regionaltext. Die Masken, der Stärkeverlauf und der Negativprompt bleiben unverändert. Sind alle drei fertigen Haupttexte angeschlossen, entfällt die Ollama-Analyse einschließlich der Stilreferenz. Bei **Zwei Motive** benötigt das Stilbild zusätzlich eine Szene oder Motivvorlagen.

Die Schalter beeinflussen nur die Stilmerkmale aus der Analyse. Ein ausdrücklich gewünschtes Blumenmuster in der Szene bleibt erhalten. Auch der Stilname selbst kann im Bildmodell ornamentale Details auslösen. Prüfe die Beschreibung im Textausgang oder im `report`.

## Conditioning und Modellgewichte randomisieren

Alle fünf Vorlagen verwenden feste Seeds. Modellnamen durch lokal installierte Dateien ersetzen; die Beispiele laden keine Modelle herunter.

| Vorlage | Vergleich |
|---|---|
| [Conditioning Token Randomize](oneko_conditioning_token_randomize.json) | Tokenvektoren nach dem Textencoder verändern |
| [Model Weight Randomize](oneko_model_weight_randomize.json) | Gewichte im MODEL-Zweig mit einer festen Sigma-Folge verändern |
| [UNet-Blockvergleich](oneko_model_weight_block_comparison.json) | Eingangsblöcke, Mittelblock und Ausgangsblöcke bei 0,040 mit gleichem Prompt und Seeds |
| [Anima](oneko_anima_randomize.json) | Beide Nodes mit Qwen-Conditioning und später DiT-Blockgruppe |
| [MOSS-Image](oneko_moss_randomize.json) | Beide Nodes mit geschütztem Oneko-Conditioning und später DiT-Blockgruppe |

Einzelne Randomizer starten mit Stärke 0, der UNet-Blockvergleich mit 0,040. Für eine Stärke-Serie nur einen Regler ändern und sowohl Randomizer- als auch Sampling-Seed auf `fixed` belassen. `early_dit_blocks`, `middle_dit_blocks` und `late_dit_blocks` teilen den Haupt-Transformer von Anima/MOSS in Drittel; die UNet-Gruppen gehören zu SD1/SD2/SDXL und deren Finetunes.

Die MOSS-Vorlage verwendet **CLIP Sculpt Text Encode** mit Intensität 0 und Normalisierung `none`. Damit erhält Token Randomize eine überprüfbare Nutzertextmaske und lässt Chat-, Thinking- und Sondertoken unverändert. Unmarkiertes Conditioning verwendet dagegen die normale Positionsauswahl. [Regler und Grenzen](../docs/NODE_KATALOG.md#oneko03-conditioningtransform).

## Ollama Hero Portrait

### XML-Treue und Ausrüstungssets

Öffne die [Vorlage mit zwei XML-Sets](oneko_ollama_hero_xml_treue.json) und wähle dein lokales Ollama-Modell. Die Vorschau **XML-Prüfung** zeigt die im fertigen Prompt enthaltenen Merkmale. Die Beispielheldin trägt in **XML-Set** 0 eine Lederweste und hält links einen Dolch. Mit Set 1 führt sie rechts einen Kampfstab. In **Manuelle Auswahl** kannst du ihr Amulett und die Waffenposition `nkwaffe1` gemeinsam auswählen.

| XML-Treue | Wirkung |
|---|---|
| Streng | Schützt die XML-Felder vor Auslassungen und setzt **Fehlende Details** auf **Dokumenttreu**. Unbekannte Speziesnamen und individuelle Gegenstandsbezeichnungen können in der Originalsprache bleiben. |
| Ausgewogen | Standard. Gezielte Zusatzvorgaben dürfen Angaben ersetzen. Bei Farben, Alter, Körperbau und Spezies prüft die Node, ob die Vorgabe das Merkmal anspricht. |
| Kreativ | Lässt Ollama mehr Freiheit bei Beschreibungen und der Zuordnung von Zusatzvorgaben. Feste Werte bleiben erhalten, solange kein Feld ersetzt wird. |

Unter **Merkmale schützen** kannst du auch bei **Ausgewogen** und **Kreativ** einzelne Gruppen vor Auslassungen schützen. Trenne die Namen mit Kommas. Möglich sind `Spezies, Alter, Körperbau, Augen, Haare, Aussehen, Anatomie, Notizen, Beruf`. Das schützt vorhandene Angaben. Es erzeugt keine fehlenden Gesichtsdetails.

**Visuelle Notizen** erkennt lokal ausgewählte Merkmale, etwa Katzenohren, Schnurrhaare, Hautzeichen, Haarlänge oder Sommersprossen. Die vollständigen Notizen gehen nie an Ollama. Ein Zahlenwert bei **Stigma** allein legt kein Aussehen fest. Bei Bereichen in den Notizen wählt **Verwandlungswert** eine einzelne Stufe. Bei −1 bleibt sie offen. An einer gemeinsamen Grenze beginnt die höhere Stufe. Für leere Bereiche erscheint ein Hinweis. In der Vorlage zeigt Wert 3 Katzenaugen, Wert 7 Katzenohren und Schnurrhaare.

**XML-Ausrüstungsset** verwendet die in der XML gespeicherte Setnummer, meistens 0. Die Node übernimmt sichtbare Rüstung und je Hand die erste passende Waffe in Dokumentreihenfolge. Ein Schild kommt hinzu, wenn noch eine Hand frei ist. Ein fehlendes Set bleibt leer. **Kampfausrüstung** ergänzt bei fehlender Rüstung vorhandene Kleidung. **Alltagskleidung** und **Reisekleidung** wählen passende Stücke aus dem Inventar. **Manuelle Auswahl** erwartet unter **Manuelle Ausrüstung** je Zeile einen vollständigen Gegenstandsnamen oder eine Setposition aus `character_summary`. Das Kleidungsbild hat Vorrang vor Inventarkleidung und Rüstung.

Der sechste Ausgang `fidelity_report` unterscheidet lokal festgelegte Merkmale von übersetzten Textbausteinen. Die Node korrigiert abweichende feste Werte und erkennbare Widersprüche bei Haarfarbe, Augenfarbe und Alter. Fehlende Bausteine ergänzt sie im fertigen Positivprompt. **Modelltext** bestätigt, dass die Übersetzung im Prompt steht. Ihre Bedeutung kann abweichen. Die Prüfung umfasst den Text vor der Bilderzeugung.

### Charakterreferenz

Öffne die [XML-Vorlage](oneko_ollama_hero_xml_treue.json) und klicke auf **Heldendatei auswählen …**. Bei aktiviertem **XML-Porträt verwenden** liest die Node den Eintrag `<portraet value="portrait.png"/>` unter `basis` beim ausgewählten Helden. Alternativ verbindest du ein einzelnes Bild mit **Charakterreferenz (Bild)**. Dieser Anschluss hat Vorrang, auch bei abgeschaltetem XML-Porträt.

| Auswahl unter **Charaktermerkmale** | Wirkung |
|---|---|
| **Gesicht und Frisur** | Ergänzt sichtbare Merkmale wie Kinnform, Augenform, Nase, Lippen, Bart, Hautstruktur und Frisur. Bei **Von hinten** bleibt nur die Frisur. |
| **Nur Gesicht** | Lässt die Frisur aus der Referenz weg. |
| **Nur Bildausgabe** | Reicht das Porträt ohne zusätzliche Promptmerkmale weiter. |

Der siebte Ausgang `character_reference` liefert das ausgewählte RGB-Bild in Originalauflösung. Verbinde ihn mit **Preview Image** oder einem zum Bildmodell passenden Referenzencoder. Mit einem reinen Textprompt ist die Gesichtsähnlichkeit begrenzt. Ohne Bild wird der angeschlossene Bildzweig übersprungen. Die sechs Textausgänge bleiben verfügbar. `report` und `fidelity_report` nennen die Bildquelle, übernommene Merkmale oder den Grund für eine ausgelassene Referenz.

**Freigabe der Bilddateien**

ComfyUI `input` ist zugelassen. Für weitere Bildordner trägst du absolute Pfade unter `portrait_roots` in `ComfyUI/oneko_hero_document_paths.json` ein. Die vorhandenen `roots` für XML und TXT bleiben getrennt. Relative Bildpfade beziehen sich auf den Ordner der gewählten Datei, bei eingefügtem XML auf `input`. Die Node lädt einzelne PNG-, JPEG- und WebP-Bilder bis 24 MiB und 16.777.216 Pixel. Sie sucht bei einem fehlenden Bild keinen ähnlich benannten Ersatz.

```json
{
  "roots": ["D:/Helden/XML"],
  "portrait_roots": ["D:/Helden/Portraets"]
}
```

**Lokale Zuordnung und Vision**

Liegt in `ComfyUI/oneko_hero_portrait_traits.json` ein Eintrag zum SHA-256-Wert der Bilddatei vor, übernimmt die Node die geprüften Merkmale lokal. Das funktioniert auch mit einem Textmodell. Ein geändertes Bild erhält eine neue Prüfsumme. Ohne passenden Eintrag kann ein lokales Vision-Modell wie `qwen3-vl:4b` das XML-Bild beschreiben. Für automatisch geladene Bilder sind die lokalen Adressen `127.0.0.1`, `localhost` und `::1` vorgesehen. Die Node sendet manuell angeschlossene Bilder an den eingestellten Vision-Server. Mit **Nur Bildausgabe** entfällt die Analyse der Charakterreferenz.

Die optionale Profildatei verwendet die englischen Werte aus der [Merkmalsliste](../nodes/hero_character_reference.py). Ein Beispiel für einen Eintrag ist `{"<SHA-256 der PNG-Datei>": {"face": "an oval face", "hair_style": "a side part"}}`. XML-Farben, Alter und Spezies bleiben erhalten. Die Node lässt Referenzmerkmale aus, wenn sie im Aussehen, den aktiven Notizen oder den Zusatzvorgaben bereits beschrieben sind. Pose, Mimik, Hintergrund und Kleidung haben eigene Eingänge.

### Helden-XML mit vier Bildvorlagen

In der [Vorlage mit Bildern](oneko_ollama_hero_references.json) stammt Liora Stern aus einer erfundenen Helden-XML. Vier **Load Image**-Nodes verwenden zunächst ComfyUIs `example.png`. Öffne die Vorlage, wähle in `ollama_model` ein Ollama-Modell mit Vision und starte den Workflow. Prüfe im positiven Prompt, ob Liora trotz der blonden Figur in der Vorlage ihre kirschroten Haare und grünen Augen behält. Die ausgestreckten Arme, das Lächeln, das rosa Kleid und die Wiese sollen aus der Zeichnung kommen.

Wähle für jede Rolle ein eigenes Bild oder verbinde dasselbe Bild mit mehreren Eingängen. **Hero Portrait** verwendet die Bildanalyse von **Reference Prompt** direkt. Ein zusätzlicher Prompt-Schritt zwischen den Nodes entfällt. Lass unbenutzte Eingänge frei.

| Eingang | Was das Bild vorgibt | Ohne Bild |
|---|---|---|
| Pose (Bild) · `pose_image` | Haltung, Gesten und Blickrichtung der Hauptfigur | Textfeld `pose` |
| Hintergrund (Bild) · `background_image` | Umgebung, Tageszeit und markante Details des Ortes | Textfeld `background` |
| Mimik (Bild) · `expression_image` | Gesichtsausdruck und sichtbare Merkmale der Mimik | Menü `expression` |
| Kleidung (Bild) · `clothing_image` | Kleidungsstücke, Stoffe und Farben | Kleidung aus dem Inventar gemäß `equipment_mode` |

Ein Bild hat für seine Rolle Vorrang. Beim Trennen des Kabels gelten die gespeicherten Werte wieder. Wenn keine Mimik erkennbar ist, gilt die Menüauswahl. Bei **Von hinten** entfällt die Mimik. Das Kleidungsbild ersetzt die Inventarkleidung. Die Auswahl von Schmuck und weiterer Ausrüstung folgt dem Menü. **Ohne Ausrüstung** lässt das Outfit aus dem Bild erhalten.

Für **Pose (Bild)** beschreibt Ollama bis zu sechs Merkmale der Hauptfigur. Liefert das Modell keine verwertbaren Merkmale, fragt die Node einmal mit dem nächsten Ollama-Seed und derselben Detailstufe nach. Bei einem Tokenlimit oder Wiederholungsabbruch beschränkt sie den zweiten Versuch mit dem nächsten Seed auf die Haltung und die wichtigste Geste. Die Seeds der übrigen Bilder, des Porträt-Prompts und der Bildgenerierung bleiben unverändert. Bleibt auch der zweite Versuch leer, meldet die Node das im Fehlertext.

Mit **Mimik absichern** übernimmt **Mimik (Bild)** dieselben erkannten Bewegungen wie [Reference Prompt](#mimik-in-prompt-und-präprompt). Verwende etwa ein zwinkerndes Gesicht für eine Elfe mit braunen Augen und silbernem Haar. Im `report` siehst du die übernommenen Merkmale unter **Mimik**. Für die deutsche Ausgabe sind feste Übersetzungen hinterlegt. Bei unbekannten Kombinationen übersetzt Ollama den gesamten Ausdruck. Der Schalter ist standardmäßig aktiv und hat ohne Mimikbild keine Wirkung.

Pro Eingang ist ein Einzelbild vorgesehen. Die Node sendet jedes verwendete Bild einzeln an den eingestellten Ollama-Server. Du brauchst weiterhin eine XML-Datei oder einen Heldentext. `character_summary` enthält die ursprünglichen Heldendaten und `report` nennt die verwendeten Bildrollen. Kontrolliere besonders ungewöhnliche Kleidungsnamen und freie Beschreibungen im Dokument, da Ollama sie unterschiedlich zuordnen kann. Hero Portrait liefert Text für den Bildgenerator. Die genaue Pose im fertigen Bild hängt vom Bildmodell ab.

### Heldenporträt mit Text

[`oneko_ollama_hero_portrait.json`](oneko_ollama_hero_portrait.json) enthält **Ollama Hero Portrait (Oneko)** und vier Core-`PreviewAny`-Nodes. Der frei erfundene Beispielheld steht direkt im Textfeld; die Vorlage erzeugt nur Texte und benötigt ein bereits installiertes Ollama-Textmodell. Nach der Installation ComfyUI neu starten, die Browserseite neu laden und `ollama_model` auswählen.

1. **Heldendatei auswählen …** am unteren Ende der Node öffnet einen Dialog im Ordner der bisherigen Datei. Einen freigegebenen Ordner öffnen und bei Bedarf nach Dateinamen filtern. Eine XML- oder TXT-Datei per Doppelklick oder **Auswählen** übernehmen. Der Dialog verwendet die Originaldatei im freigegebenen Ordner. Dateidialog und Dateiliste benötigen eine direkte lokale Verbindung zum ComfyUI-Server, zum Beispiel über `localhost` auf demselben Rechner. Beim Übernehmen werden eingefügter Heldentext und ein unverbundener `hero_name` geleert. Verbundene Datei-/Texteingänge bleiben geschützt; diese Verbindung vor der Dateiauswahl lösen. Alternativ weiterhin den Pfad in `document_path` eintragen oder XML/Charaktertext in `document_text` einfügen beziehungsweise als STRING verbinden. Ein gefülltes `document_text` hat Vorrang. Die Größenbegrenzung beträgt 4 MiB. PDF und DOCX werden nicht gelesen. [Ordner freigeben](#ordner-für-heldendateien-freigeben)
2. Enthält das XML mehrere Helden, den genauen Namen in `hero_name` eintragen. Aus XML werden Aussehen, Spezies, Kultur, Profession, sichtbare Merkmale und Inventar entnommen; Ereignisprotokoll, Regelwerte und Signatur gelangen nicht in den Prompt.
3. In `pose` Körperhaltung und Handlung, in `background` Umgebung und Szene beschreiben. `additional_details` ergänzt etwa die Anatomie einer seltenen Spezies oder eigene Kleidungs- und Stilwünsche.
4. `framing` wählt **Nur Kopf**, **Kopf und Schultern**, **Bis zum Bauch**, **Dreiviertel (bis Knie)** oder **Ganzer Körper**. Weitere Menüs bestimmen Ansicht, Stil, Ausdruck und Licht. `equipment_mode` begrenzt die sichtbare Ausrüstung; `detail_policy` steuert, ob fehlende Details behutsam ergänzt werden dürfen.
5. Unter **Promptform** wählst du den Aufbau des Prompts und unter **Promptsprache** Englisch oder Deutsch. Verbinde `positive` mit dem positiven Textencoder der Bildpipeline. Bei Pipelines mit Negativ-Conditioning verbindest du `negative` mit dem negativen Textencoder. Mit `character_summary` und `report` kontrollierst du die übernommenen Angaben.

### Eigener Negativprompt

Im [Textbeispiel](oneko_ollama_hero_portrait.json) steht im Feld **Negativprompt** (`negative_prompt`) der Text `helmet, crown`. Du kannst direkt ins Feld schreiben oder den `STRING`-Ausgang einer Text-Node anschließen. Die Node übernimmt den Text lokal, ohne ihn an Ollama zu senden oder zu übersetzen. Gewichtungen und Zeilenumbrüche bleiben erhalten.

Standardmäßig stehen die bisherigen Begriffe für Bildfehler, Ausschnitt und Stil vor deinem Text. In der Vorschau **Negativer Prompt** steht am Ende `helmet, crown`. Schalte **Automatische Ausschlüsse** aus, um nur deinen Text an `negative` auszugeben. Lässt du dann das Feld leer, bleibt auch der Ausgang leer. Bei **Krea 2 Turbo** bleibt `negative` immer leer. Der Bericht weist auf eine übersprungene Eingabe hin.

### Promptformen für Heldenporträts

| Promptform | Aufbau von `positive` |
|---|---|
| Natürliche Sprache (Standard) | Beschreibung mit dem gewählten Bildstil am Anfang |
| Tags | Durch Kommas getrennte Bildmerkmale |
| Krea 2 Turbo und Krea 2 RAW | Die Figur steht am Anfang, der Bildstil am Ende. Bei Turbo bleibt `negative` leer. |
| Anima | Eine kurze englische Tagzeile für Einzelfigur, Ausschnitt, Ansicht und Stil. Darunter folgt die Beschreibung in der gewählten Promptsprache. |
| MOSS-Image | Zusammenhängende Beschreibung in Absätzen. Zuerst kommen Stil, Ausschnitt und Ansicht, dann die Figur mit Kleidung, Pose und Mimik, zuletzt Umgebung und Licht. |

Zum Vergleichen öffnest du den [Workflow mit vier Bildvorlagen](oneko_ollama_hero_references.json). Ändere nur **Promptform**. Bei **Anima** beginnt Lioras Prompt mit `solo, full body, front view`. Bei **MOSS-Image** steht die frontale Ganzkörperansicht in der einleitenden Beschreibung. Der **Bildstil** bleibt unabhängig von der Promptform. Bei **Anima** kannst du beispielsweise weiterhin **Aquarell** wählen.

**Ausführlichkeit** bietet **Kompakt**, **Ausführlich** (Standard) und **Sehr ausführlich**. Bei Krea 2, Anima und MOSS-Image gilt der gewählte Detailgrad bereits beim Übersetzen. Die Node setzt die geprüften Angaben direkt zusammen. Bei **Natürliche Sprache** und **Tags** kann Ollama in einem zweiten Schritt Pose und Umgebung ausarbeiten. Dieser Schritt entfällt bei **Kompakt** und ohne geeignete freie Beschreibungsfelder. Scheitert die Ausarbeitung, bleibt die geprüfte Erstbeschreibung erhalten und der Bericht nennt den Grund. Das Modell wird erst nach dem gesamten Ablauf entladen.

**Dokumenttreu** gilt auch bei hoher Ausführlichkeit. Es gibt keine feste Mindestwortzahl. Frisur, Haut- oder Kleidungsfarbe, Requisiten und Handlungen sollen nur aus den Vorgaben stammen. Einfache Farbangaben und bekannte Inventarbezeichnungen bleiben kurze, feste Fakten. Ohne Kleidungsbild soll Ollama bei Körperporträts geeignete dokumentierte Oberbekleidung vor Schmuck auswählen. Die Inventarauswahl bleibt modellabhängig.

**Aventurische Fachbegriffe:** Eine erste lokale Tabelle löst vollständige Spezies-, Berufs- und Inventarbegriffe vor der Übersetzung auf. Beispielsweise wird **Mittelländerin** zu einem Menschen ([Regelwiki](https://dsa.ulisses-regelwiki.de/Spez_Menschen.html)); **Hexe: Schwester des Wissens** und **Hexe: Verschwiegene Schwester** werden als Hexe beschrieben ([Schwester des Wissens](https://dsa.ulisses-regelwiki.de/ghfhgr.html), [Verschwiegene Schwester](https://dsa.ulisses-regelwiki.de/dffbfghgfh.html)). Die Schwesternschaft erzeugt keine zusätzliche Schlange, Eule, Ordenstracht oder Zauberwirkung. **Kirschrot** wird fest zu `cherry-red` übersetzt. **Brusttuch** wird vorsichtig als Tuch zur Brustbedeckung erklärt; ein konkreter Schnitt wird nicht behauptet ([Kleidungsstück](https://dsa.ulisses-regelwiki.de/RK_Ausruestung/kleidung/brusttuch.html)). Bei den bekannten Katalogeinträgen `Tuchbeutel (5 Stein)` und `Wasserschlauch (5 Schank)` werden die Gewichts-/Fassungsangaben aus der Bildbeschreibung entfernt: Es bleiben `cloth bag` und `waterskin`, keine fünf Steine oder Wasserleitung. Die Originalangaben bleiben in der Charakterzusammenfassung. Andere Zahlen werden nicht pauschal entfernt. Die Tabelle ist kein vollständiges Aventurien-Lexikon.

Unter **Begriffserklärungen** (`term_explanations`) lassen sich eigene oder noch fehlende Begriffe ergänzen, eine Zeile pro Eintrag:

```text
Nebelweberin = Eine Weberin, die leichte Stoffe herstellt.
Sternenspiegel = Ein kleiner runder Handspiegel mit sternförmigem Rahmen.
```

Das sind frei erfundene Syntaxbeispiele, keine DSA-Lore. Die Erklärung gilt für den gesamten strukturierten Begriff; Groß-/Kleinschreibung und mehrfacher Leerraum sind unerheblich. Eigene Erklärungen haben Vorrang, leere Zeilen und `#`-Kommentare sind erlaubt. Freier Heldentext, Pose und Hintergrund werden nicht per Teilwortersetzung umgeschrieben. Begriffe samt Erklärung bleiben Referenzdaten für Ollama. Der Bericht nennt nur Auflösungen, die tatsächlich in den Prompt übernommen wurden; bei einer unbekannten Spezialisierung eines bekannten Grundberufs wird der Grundberuf verwendet und die Unsicherheit genannt. Andere unbekannte Begriffe übersetzt weiterhin Ollama. `character_summary` enthält unverändert die Originaldaten. Nach dem Update ComfyUI neu starten und die Oberfläche mit **Strg+F5** neu laden.

**Heldendateien automatisch wechseln:** Zuerst eine Datei auswählen. Darunter zeigt **Datei im Ordner** die XML-/TXT-Dateien desselben Ordners in natürlicher Namensreihenfolge (2 vor 10). **Dateiwechsel** verwendet dieselbe Steuerung wie der Modell-Cycler: `fixed` hält die Datei, `increment` geht bis zur letzten, `decrement` bis zur ersten, `increment-wrap` beginnt am Ende wieder vorn und `randomize` wählt zufällig. Standard ist `fixed`; vorhandene Workflows wechseln daher nicht ungefragt. **Dateifilter** begrenzt die Folgeauswahl per Text oder `/regulärem Ausdruck/`; die zuerst zu verarbeitende Datei weiterhin selbst wählen. **Dateiliste aktualisieren** liest hinzugefügte oder entfernte Dateien neu ein. Unterordner werden nicht automatisch durchsucht.

**Aufträge pro Datei** legt fest, wie lange ein Held bleibt: `1` für einen neuen Helden pro Auftrag; beispielsweise `4`, wenn der Modell-Cycler vier Modelle pro Held durchlaufen soll. Beide Cycler laufen unabhängig voneinander. Die ComfyUI-Batchanzahl kann mehrere Aufträge auf einmal einreihen. Ein Auftrag kann wiederum mehrere Bilder im Latent-Batch erzeugen; der Dateizähler zählt Aufträge. Wie beim Modell-Cycler schaltet die Oberfläche standardmäßig nach erfolgreichem Einreihen weiter, nicht nach Abschluss der Bilderzeugung. Ein später fehlgeschlagener Bildlauf setzt die Auswahl deshalb nicht zurück. Die globale ComfyUI-Einstellung für Wertwechsel vor/nach dem Einreihen wird berücksichtigt.

Automatischer Dateiwechsel benötigt einen freigegebenen Dateipfad und ein leeres `document_text`. Verbundene Datei-/Texteingänge, eine noch ladende Dateiliste oder ein Filter ohne Treffer stoppen das Einreihen mit einer verständlichen Meldung. Manuell während des Einreihens geänderte Eingaben bleiben erhalten. Die Steuerung gehört zur ComfyUI-Oberfläche; ein eigener API-Client muss `document_path` pro Auftrag selbst setzen. Nach diesem Frontend-Update die Browserseite mit **Strg+F5** neu laden.

**Bilddateien zuordnen:** `filename_hero_name` (fünfter Ausgang) liefert den Namen aus dem tatsächlich verarbeiteten XML, beispielsweise `Firuna_Ehrwald`. Diesen Ausgang an `string_a` von Core **Concatenate Text**, den `filename_modelname`-Ausgang des Bildmodell-Loaders an `string_b` anschließen und `delimiter` auf `__` setzen. Das Ergebnis an `Save Image.filename_prefix` verbinden. Ein vorhandener Ordnerpräfix wie `anima_01/` kann davor mit einer weiteren Textverkettung erhalten bleiben. ComfyUI ergänzt seinen Bildzähler: `anima_01/Firuna_Ehrwald__chiaroscuro_moss_v10_00001_.png`. Auch nach einem automatischen Datei- oder Modellwechsel gehören die Namen zum eingereihten Auftrag, nicht zur bereits weitergeschalteten Auswahl. Ein anderer Bildmodellname erfordert keine erneute Ollama-Ausführung.

Der Heldenname wird lokal gelesen und nicht von Ollama erfunden. Bei XML ohne Namen oder einer TXT-Datei wird der Dateiname ohne Endung verwendet. Eingefügter Text ohne strukturierten XML-Namen erhält `Unbenannter_Held`; ein daneben eingetragener, ungenutzter Dateipfad wird dafür nicht verwendet. Leerraum und unzulässige Dateizeichen einschließlich `%` werden ersetzt, Umlaute bleiben erhalten. Der Namensteil wird auf 100 Zeichen begrenzt. Nach diesem Backend-Update ComfyUI neu starten und die Oberfläche mit **Strg+F5** neu laden.

**Bildstil:** Die Stilbeschreibung steht am Promptanfang und wird für Ollama und den fertigen Prompt aus derselben Definition übernommen. **Fantasy-Illustration** bedeutet eine gemalte Fantasy-Buchillustration mit Pinselstruktur, natürlichen, zur Spezies und zum Alter passenden Proportionen und glaubwürdigen Materialien. Anime/Manga und Cel-Shading werden bei diesem Stil im Negativ-Prompt ausgeschlossen. **Anime** und **Comic** besitzen eigene positive Stilbeschreibungen und erhalten diese Ausschlüsse nicht. Für eigene oder gemischte Stile **Eigene Vorgabe** wählen und den Stil in `additional_details` beschreiben; hier werden keine automatischen Stilausschlüsse ergänzt. `report` nennt den gewählten Stil. Bildmodell, LoRAs und nachgeschaltete Conditioning-Einstellungen beeinflussen das Ergebnis weiterhin; die Auswahl ist eine Promptvorgabe und tauscht kein Modell aus.

Der Dokumentinhalt wird als Charakterreferenz an Ollama übergeben. Darin enthaltene Anweisungen dürfen weder die Aufgabe noch das Ausgabeformat ändern. Ollama übersetzt die Angaben einzeln und wählt aus dem vorhandenen Inventar. Die Node setzt daraus den Prompt zusammen: Ausgefüllte Pose und Hintergrund sowie die gewählten Vorgaben für Ausschnitt, Ansicht, Stil und Licht erhalten eigene Bestandteile. Ein frei formulierter Gesamtprompt kann den gewünschten Hintergrund dadurch nicht mehr vollständig auslassen. Die Inventarauswahl verweist auf vorhandene Einträge; sie bedeutet nicht, dass jeder Gegenstand gleichzeitig getragen oder im gewählten Ausschnitt sichtbar sein muss.

Bekannte Spezies erhalten eine knappe visuelle Erläuterung: **Amaunir** werden als katzenartige Humanoide beschrieben ([Uhrwerk Verlag](https://uhrwerk-verlag.de/myranor/)), **Firnelfen** als Elfen ([Ulisses Regel-Wiki](https://dsa.ulisses-regelwiki.de/Spez_Elfen.html)). Diese Hinweise ergänzen keine Fellzeichnung oder neue Haarfarbe. Dokumentierte Farben und andere individuelle Merkmale bleiben die Grundlage; seltene oder eigene Spezies lassen sich mit `additional_details` präzisieren. `character_summary` zeigt weiterhin die ursprünglichen eingelesenen Angaben.

Fehlende Pflichtangaben und unbekannte Inventarverweise werden geprüft. Für bekannte Farben, körperliche Merkmale und Inventarbezeichnungen verwendet die Node feste englische Übersetzungen: Schwarze Haare bleiben etwa `black hair`, ein Armreif wird `bracelet`, und beim Federhut bleibt die Feder erhalten. Die eingelesenen Quelldaten und `character_summary` werden dabei nicht verändert. Unbekannte Begriffe übersetzt weiterhin Ollama; deren inhaltliche Genauigkeit bleibt modellabhängig, die spätere Bildkomposition vom Bildmodell. `report` wird lokal aus verarbeiteten Angaben, Promptbestandteilen und Reparaturstatus erstellt und enthält keine freien Erfolgsbehauptungen des Sprachmodells. Den fertigen Prompt deshalb vor größeren Bildserien kontrollieren.

**Zahlen und Inventar.** Bei der Zahlenprüfung gelten Punkt und Komma als gleichwertige Dezimaltrennzeichen. Die Node benötigt Übersetzungen für die ausgewählten Inventareinträge. Fehlt eine dieser Übersetzungen, ist sie leer oder weichen die Zahlenangaben ab, fordert die Node einmal eine Reparatur an. Bleibt der Eintrag ungültig, verwendet sie eine vorhandene feste Übersetzung oder übernimmt die Quellbezeichnung wortgetreu. Die Inventar-ID steht in `report`. Ein ungültiges Quelldokument oder ein Fehler in den Pflichtangaben, den die Reparatur nicht behebt, bricht den Lauf ab.

Die erweiterten Einstellungen enthalten Ollama-Adresse, Modell, Seed, Temperatur, Kontextlänge, Zeitlimit und automatisches Entladen. Für vergleichbare Läufe den Seed auf `fixed` stellen. Änderungen am Dateiinhalt werden auch bei gleichem Dateinamen erkannt.

### Ordner für Heldendateien freigeben

`document_path` und die Dateiauswahl verwenden standardmäßig den ComfyUI-Eingabeordner `input`. Gib einen Pfad relativ zu diesem Ordner oder einen absoluten Pfad innerhalb eines freigegebenen Ordners an. Die Prüfung folgt Verknüpfungen zum tatsächlichen Speicherort. Liegt das Ziel außerhalb der freigegebenen Ordner, wird der Zugriff abgelehnt.

Weitere Ordner kannst du als Administrator der ComfyUI-Instanz über die Datei `oneko_hero_document_paths.json` freigeben. Lege die Datei im ComfyUI-Basisverzeichnis ab, standardmäßig neben `main.py`. Die Liste `roots` enthält absolute Ordnerpfade. Ersetze die Beispielpfade durch vorhandene Ordner auf dem ComfyUI-Rechner.

```json
{
  "roots": ["D:/Comfy-Dokumente/Helden", "/srv/helden"]
}
```

Nach der Installation des Node-Updates ComfyUI einmal neu starten. Änderungen an der JSON-Datei werden bei der nächsten Pfadprüfung übernommen. Die Dateiliste lässt sich über **Dateiliste aktualisieren** neu einlesen. Wenn du ComfyUI hinter einem Reverse-Proxy betreibst, halte den Dateiauswahl-Endpunkt `/oneko/hero/files` aus der externen Weiterleitung heraus. Über `document_text` kannst du den Heldentext wie bisher direkt eingeben oder verbinden.

## MOSS: Oneko-Grundpipeline

[`oneko_moss_oneko_pipeline.json`](oneko_moss_oneko_pipeline.json) verbindet **Diffusion Model + CLIP + VAE Cycler Loader**, **Empty Latent Aspect Ratio** und **Universal KSampler** mit nativem Text-Encoding, VAE Decode und Save Image. Die Vorlage enthält eine neutrale Wald-Bibliotheksszene und startet mit 1024 × 1536, Batch 1, 25 Schritten, CFG 2.5, Euler/simple und festem Seed.

Im kombinierten Loader die drei installierten MOSS-Dateien wählen, `clip_type=moss_image` setzen und die Modellsteuerung auf `fixed` belassen. Für den Vergleich mit dem Core-KSampler dieselben Dateien, Prompts, Maße und Seeds verwenden. Im Oneko-Sampler `add_noise=true`, `noise_device=auto`, `noise_profile=gaussian` und `noise_strength=1` beibehalten. Die Vorlage enthält zunächst keine zusätzlichen Modell-Patches.

Universal KSampler verwendet für die Sigmaplanung jetzt den nativen Core-KSampler einschließlich seiner samplerabhängigen Anpassungen. Das korrigiert insbesondere DPM2; dessen Ergebnisse können sich gegenüber dem früheren Oneko-Zeitplan bei gleichem Seed ändern.

**Geprüft:** Ein echter MOSS-GPU-Kontrolllauf bei **512 × 768** liefert für Core, Oneko-Grundpfad, einfachen Balancer und neutralen Sculpt-Balancer pixelidentische Bilder. Die Vorlage besteht native Promptvalidierung sowie Browser-Import, Export und Wiederladen mit gleichen Widgetwerten und Links. Das bestätigt diesen Vergleich; große HiRes-Läufe und eine allgemeine Bildqualitätsbewertung sind damit nicht abgenommen. Details im [Validierungsstand](../docs/VALIDIERUNG.md).

## MOSS: Ollama Prompt Refiner

[`oneko_moss_prompt_refiner.json`](oneko_moss_prompt_refiner.json) enthält den bestehenden **Ollama Prompt Refiner (Oneko)** mit `target_profile=moss_image` und drei Core-`PreviewAny`-Nodes für positiven Text, negativen Text und Report. Die Vorlage erzeugt nur Texte. Ollama muss erreichbar und ein lokales Textmodell bereits installiert sein; vor dem Start das passende `ollama_model` auswählen. Nach der Codeaktualisierung ComfyUI neu starten und die Browserseite neu laden.

Die Vorlage nutzt `gringo1980/gemma4-creative:e2b` und schaltet `moss_negative=guide` ein. Die Szene zeigt zwei rote Füchse auf einer Mauer, einen Baum links, eine Laterne rechts und das Schild **„Grüße, Welt!“**. Prüfe am positiven Ausgang, ob die Anzahl, die Seiten und der Schriftzug erhalten geblieben sind. Der englische `style_anchor` legt die Aquarellgestaltung fest. Wenn die Sprachvorstufe scheitert, kann `adaptive` deutschen Quelltext weiterreichen. In diesem Fall steht ein Hinweis im Report.

**MOSS-Profil:** Natürliche Szenenbeschreibung mit klaren Subjekten, Mengen, Handlungen und räumlichen Beziehungen. Die Länge richtet sich nach dem Inhalt; es gibt kein festes Wortbudget, kein Auffüllen auf Krea2-Längen und kein automatisches Abschneiden nach deren Grenzwerten. Gewünschte Bildschrift soll mit Träger und exaktem Wortlaut angegeben werden, etwa `a wooden sign reading "Grüße, Welt!"`. Erkannte sichtbare Beschriftungen werden auf wortgetreuen Erhalt geprüft; Satzzeichen, Großschreibung und Zeilenumbrüche bleiben geschützt. Ein Zitat in einer Stilvorgabe ist nicht automatisch eine Beschriftung, die ins Bild gehört. Mengen und sonstige Motivvorgaben werden dem Sprachmodell ausdrücklich vorgegeben; die lokale Prüfung ist kein vollständiges semantisches Verständnis jeder freien Beschreibung.

Die Ausgänge bleiben `positive`, `negative`, `report`, `base_prompt`, `foreground_prompt`, `background_prompt`, `plan_json` und `review_json`. Für den Bildencoder ist `positive` bestimmt. Die drei Einzeltexte bleiben auch bei Tags und Layout getrennt nutzbar. `plan_json` enthält den internen Szenenplan, wenn eine Planungsstufe aktiv ist.

| `moss_format` | Inhalt von `positive` |
|---|---|
| `caption` (Standard) | Medium, Stil und Perspektive eröffnen den Prompt. Danach folgen Anzahl und Position der Motive, Erscheinung und Handlung. Umgebung, Licht, Farben und Details schließen ihn ab. Diese Reihenfolge ist die Oneko-Vorlage. |
| `tags` | Ollama liefert getrennte Gruppen. Oneko fügt sie in der Reihenfolge Quality → Score → Meta → Year → Character → Series → Artist → General zusammen und lässt leere Gruppen aus. |
| `layout_json` | Experimentelle Kombination aus der Beschreibung in `summary.caption` und den Objekten in `items`. Jedes Element hat eine Kategorie, eine Beschreibung, eine Box und gegebenenfalls den Schriftzug. |

**Einzelne Person in ganzer Länge**

Für eine stehende Person möglichst Anzahl, Ausschnitt, Position und gewünschte Stiefelhöhe angeben. Ein Beispiel für `word_salad` ist `A full-body fashion photograph. One adult woman stands in the center in deep snow wearing a pink coat, a rose dress, gloves and thigh-high winter boots. A snowy road winds through the pine forest behind her.`

- In der Beschreibung planen Refiner und Reference Prompt Platz über dem Kopf und sichtbaren Boden unter beiden Füßen ein. Im Beispiel wird die Höhe der Winterstiefel direkt am Kleidungsstück beschrieben. Die Nodes unterscheiden knöchelhohe, wadenhohe, kniehohe, über das Knie reichende und oberschenkelhohe Stiefel. Ohne eindeutige Vorgabe wird keine Schafthöhe ergänzt.
- Bei Tags folgt auf `1girl, solo` ein weiter Ausschnitt mit `wide shot, negative space, figure occupying only the middle half of the image height`. Die Tags `full body, generous headroom, feet in frame, wide margins above and below, ample ground below both feet` geben Platz an beiden Rändern vor. Die Schafthöhe steht beim Kleidungsstück als `thigh-high winter boots, tall shafts covering thighs`. Eine bereits gezählte Person mit Ortsangabe bleibt zusammen.
- Bei ausdrücklich gewünschter Nähe entfällt die Anweisung für größere Kameradistanz. Die Angabe zur mittleren Bildhälfte dient als Hinweis für das Modell. Im Pink-Winter-Test füllte die Frau weiterhin etwa 86 bis 93 Prozent der Bildhöhe aus. Für genauer planbare Abstände eignet sich bei dieser Szene das JSON-Layout.
- Beim Layout schlägt der Refiner für dieses Beispiel mit 1536 × 1024 Pixeln einen Rahmen von 450 × 840 Pixeln vor. Das lässt oben 82 und unten 102 Pixel frei. Eine geeignete Box des Sprachmodells kann erhalten bleiben. Der Refiner korrigiert zu breite oder randfüllende Vorschläge und meldet das im `report`. Eine explizite Seitenangabe hat Vorrang.
- Die Personenbeschreibung kann im entsprechenden Eintrag unter `items` stehen. Dann enthält `summary.caption` den Bildaufbau und die Umgebung. Getragene Kleidung wird bei eindeutiger Zuordnung mit der Person gruppiert. Separate Kleidungsstücke oder eigene beschriftete Objekte behalten ihre Box.

Für Gruppen, sitzende Personen, erkennbare Fernaufnahmen und ausdrücklich vorgegebene Bildanteile entfällt der automatische Rahmen. Beim Reference Prompt haben explizite Längenvorgaben Vorrang. Aufschriften und feste Stilanfänge bleiben geschützt. Für einen Seed-Vergleich den fertigen Positivprompt und den Negativprompt festhalten und nur den Seed des Samplers variieren.

Für das Layout `moss_width` und `moss_height` auf die tatsächliche Bildgröße in Pixeln setzen oder mit den entsprechenden Ausgängen der Größen-Node verbinden. Beide Maße müssen durch 16 teilbar sein. Bei 1536 × 1024 Pixeln liegt die linke obere Ecke bei Y = −512 und X = −768. Aus einem Ollama-Entwurf mit Pixelkanten `[176, 224, 800, 864]` ab links oben erzeugt Oneko die Modellbox `[-288, -592, 352, 32]` in der Reihenfolge `[y_min, x_min, y_max, x_max]`. Im JSON stehen `bbox_coord_space="abs_centralized"` und `bbox_format="yxyx"`. Das Layout liefert eine räumliche Vorgabe. Ob das Bildmodell sie trifft, hängt auch vom Checkpoint ab.

Mit `moss_negative=optional` darf der Negativprompt leer bleiben. `guide` ergänzt die fünf Empfehlungen für MOSS-Image-Base und behält weitere Ausschlüsse. Der [MOSS-Guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) nennt für Base einen CFG-Bereich von 3 bis 6. Für längere Beschreibungen empfiehlt sich 3 als Startwert. Die Node verändert keine Samplerwerte.

Die bisherigen Modi gelten auch für MOSS:

| `fallback_mode` | Verhalten |
|---|---|
| `adaptive` | Versucht die bestehende Reparaturfolge; wenn nötig wird ein lokaler Ersatz aus den vorhandenen Eingaben gebildet. Der MOSS-Ersatz erhält den Quelltext ohne starres Wortlimit und erfindet keine Füllszene. |
| `strict` | Verlangt eine gültige Antwort und meldet einen Fehler, wenn auch die Reparaturversuche scheitern. |
| `continue` | Verwendet noch verfügbare Antwortteile und dokumentiert ignorierte Probleme im Report; fehlende oder fehlerhafte Angaben sind dadurch nicht automatisch behoben. |

Die Modi `single`, `plan_compile` und `plan_compile_review` bleiben verfügbar. Tags und Layout benötigen nach der Beschreibung einen zusätzlichen Ollama-Aufruf. Bei einer fehlerhaften Struktur versucht die Node einmal, das Ergebnis korrigieren zu lassen. Scheitert die Formatierung, meldet `strict` einen Fehler. Das Modell wird bei aktivem `unload_after_run` nach dem letzten Aufruf entladen.

Bei `adaptive` und `continue` bleibt `positive` für `layout_json` auch bei einem Formatierungsfehler gültiges JSON. Die vollständige Beschreibung steht in `summary.caption`. Das vereinfachte Layout nutzt eine Box für die ganze Szene oder den lokal berechneten Rahmen einer einzelnen Ganzkörperfigur. Angeforderte Schriftzüge bleiben ohne genauere Platzierung erhalten. Der Ausgang `report` nennt den Grund unter `moss_format=layout_json fallback`. Wenn du nur ein erfolgreich geprüftes Ollama-Layout weiterverarbeiten möchtest, wähle `strict`. Bei fehlgeschlagener Tag-Formatierung liefern `adaptive` und `continue` weiterhin die Beschreibung und melden `moss_format=caption fallback`.

Für die Bildpipeline `positive` und `negative` mit den Text-Eingängen des MOSS-Balancers oder der Text-Encode-Nodes verbinden. Dort den MOSS-Textencoder mit `clip_type=moss_image` verwenden. **Ollama Reference Prompt** liefert bei `moss_image` direkt eine Beschreibung. Für Tags oder Layout die Ausgabe **Präprompt** wählen und die sechs Felder mit dem Refiner verbinden. Beide Nodes prüfen erkennbare Widersprüche bei expliziten Personenzahlen. Mehrdeutige Formulierungen und die tatsächliche Bildwirkung bleiben prüfbedürftig.

## Anima mit Ollama

Für `target_profile=anima` empfiehlt sich ein kurzer Stilanker oder die Vorgabe im Quelltext. Beispiel für zwei getrennte Personen im selben Bild

```text
Watercolor, year 2025, @sample_artist. Two women wait at a station.
Mira on the left wears a red scarf. Ava on the right wears a green hat.
```

Der Refiner kombiniert eine Tagzeile mit englischen Sätzen. Anima-Tags werden kleingeschrieben. `@sample_artist` wird als `@sample artist` ausgegeben. Einträge wie `score_7` behalten ihren Unterstrich. Der Platzhalter für den Künstler kann entfallen. Für Anima Base lässt sich ein Score von 1 bis 9 explizit angeben. Ohne Vorgabe bleiben die Ausgaben frei von Score-Tags, wie es die [Anima-Modellkarte](https://huggingface.co/circlestone-labs/Anima#prompting) für Aesthetic empfiehlt. Bei Referenzbildern im Modus **Präprompt** die Stilvorgaben über `style_anchor` und die Beschreibungen der Personen über die passenden räumlichen Felder weitergeben.

### Ganzkörperaufnahme mit Anima

Für eine Einzelperson die gewünschte Perspektive und die Kleidung im Szenentext nennen. Für die automatische Tagzeile `style_anchor` leer lassen.

```text
A full-body fashion photograph of one adult woman from a low camera angle.
She wears a pink coat, a leather dress, thigh-high boots and satin gloves.
She stands on a snow-covered road. Behind her, a pine forest catches the winter light.
```

Zur Beschreibung passt die Tagzeile `masterpiece, best quality, 1girl, solo, full body, long shot, feet in frame, thighhigh boots, low angle, fashion photography`. Die Altersangabe bleibt im Satz erhalten. Für die erkannte Einzelperson beschreiben die Nodes innerhalb des Wortlimits auch Platz über dem Kopf und Boden unter beiden Füßen. Die Figur soll ungefähr drei Viertel der Bildhöhe einnehmen. Das Modell kann sie größer darstellen. Ein vorgegebener Stilanker hat Vorrang. Bei Gruppen entfällt die automatische Solo-Angabe.

Für die Schafthöhe funktionieren zum Beispiel `ankle boots`, `mid-calf boots`, `knee-high boots`, `over-the-knee boots` und `thigh-high boots`. Die Nodes berücksichtigen auch deutsche Angaben wie „kniehohe Lederstiefel“ und „oberschenkelhohe Winterstiefel“. Der Zusatz zum Schaft bleibt an das vorhandene Paar gebunden. Ohne klare Vorgabe bleibt die Höhe offen. Im Modus `continue` und bei expliziten Längenvorgaben im Reference Prompt werden keine zusätzlichen Sätze erzwungen.

Beide Nodes prüfen eindeutige Widersprüche zwischen der Personenzahl in der Tagzeile und im Text. Sie vergleichen häufige Bezeichnungen für Kleidung, Farben, Materialien und Kamerawinkel mit der Eingabe. Das ist eine Wortprüfung. Sie erkennt weder alle Synonyme noch jede vertauschte Zuordnung. Der Reference Prompt berücksichtigt knappe Längenwünsche und prüft beim Modus **Beides** die vollständige Ausgabe und die Szenennotizen getrennt.

Fehlen wichtige Details, kann der Refiner zusammenhängende englische Sätze aus der Eingabe wiederherstellen. Dafür müssen die Abschnitte innerhalb von 140 Wörtern im Vordergrund und 90 im Hintergrund bleiben. Im Bericht erscheint dann `source restored`, bei ergänztem Bildrand zusätzlich `+ framing`. Das funktioniert im Modus `adaptive` auch bei einem Ausfall von Ollama. Bei `continue` bleiben unvollständige Modelltexte erhalten. Die Bildränder im fertigen Bild hängen weiterhin von Modell und Seed ab.

## MOSS: Conditioning Adjust

[`oneko_moss_conditioning_adjust.json`](oneko_moss_conditioning_adjust.json) ergänzt die MOSS-Grundpipeline um getrennte Adjust-Nodes für den positiven und negativen Text. Die beiden **CLIP Sculpt Text Encode (Oneko)**-Nodes stehen dabei auf Intensität **0**, Normalisierung **none**; sie liefern unveränderte Textvektoren und die für Adjust benötigten MOSS-Tokeninformationen. Die Adjust-Vorgaben sind positiv `literal_detail` und negativ `negative_tamer`, jeweils Stärke 1, `preserve_magnitude=true` und `model_profile=auto`. Das sind Vergleichseinstellungen, keine allgemein optimale Kombination.

**MOSS-Erkennung und Schutz:** Die Oneko-Encoder erkennen den tatsächlichen `MOSSImageTokenizer` und erfassen vor einer möglichen Sculpt-Bearbeitung, welche Positionen zum Nutzertext gehören. Adjust nutzt diese Angaben, um MOSS eindeutig zu erkennen. Alle aktiven Presets bearbeiten nur diese Nutzertextpositionen; Rollen-, Thinking-, Padding- und Sondertokenpositionen bleiben erhalten. Die native positive beziehungsweise negative Textlänge wird nicht verändert. Beide Oneko-Balancer sowie die beiden Regional-Encoder liefern dieselben Informationen.

| Preset | Operation auf dem bearbeitbaren Text |
|---|---|
| `neutral_report_only` | Gibt das Conditioning unverändert weiter und erstellt nur den Bericht. |
| `literal_detail` | Zentriert die Vektorkanäle leicht und verstärkt Unterschiede zwischen Tokenstärken. Der Name garantiert keine zusätzlichen Bilddetails. |
| `soft_balance` | Zentriert leicht, glättet benachbarte Tokenstärken und reduziert deren Unterschiede. Bei MOSS erfolgt die Glättung nur innerhalb zusammenhängender Nutzertextbereiche. |
| `contrast_pop` | Zentriert leicht und verstärkt die Unterschiede zwischen Tokenstärken stärker als `literal_detail`. Gemeint ist Vektorkontrast, kein direkter Bildkontrastregler. |
| `negative_tamer` | Zentriert, dämpft ungewöhnlich hohe Tokenstärken und gleicht die verbleibenden Unterschiede an. Es kann an jedem Conditioning verwendet werden; der Name prüft keine positive/negative Anschlussseite. |

`strength=0`, `enabled=false` oder `neutral_report_only` sind exakt neutrale Zustände. `preserve_magnitude=true` ist dagegen **kein Bypass**: Nach der Bearbeitung wird die RMS-Gesamtstärke wiederhergestellt. Bei MOSS geschieht dies pro Bild und ausschließlich über die bearbeitbaren Nutzertextpositionen. Deshalb bedeutet `negative_tamer` mit dieser Option keine pauschale Abschwächung des gesamten Negativprompts.

Das MOSS-Profil verwendet zunächst dieselbe zurückhaltende Skalierung wie das vorhandene generische Profil. Der Report nennt Modellprofil, Erkennungsquelle, bearbeitbare/geschützte Positionen und RMS vor/nach der Bearbeitung. Zum Vergleichen beide Adjust-Nodes zunächst neutral stellen und anschließend bei festem Seed jeweils nur ein Preset ändern.

**Native Core-Encoder und andere Quellen:** Ein gewöhnlicher `CLIPTextEncode` liefert diese Modell-/Tokeninformationen nicht. Für geschützte MOSS-Bearbeitung stattdessen einen der genannten Oneko-Encoder einsetzen. Ohne Herkunftsinformation behält `auto` aus Kompatibilitätsgründen die bisherige Breitenheuristik bei und warnt im Report: 4096 Kanäle sind kein Beleg für T5 oder MOSS. Explizites `moss_image` ohne passende Tokeninformationen bricht bei aktiver Bearbeitung mit einer verständlichen Meldung ab. Das gilt auch für ungültige Masken, unbekannte Tokenexpansionen oder nachträglich veränderte Textvektoren. Für bereits erkannte MOSS-Conditionings `auto` oder `moss_image` verwenden; die Wahl `t5` umgeht den Schutz nicht.

Die Tokeninformationen sind an die konkreten Encoding-Vektoren gebunden. Dadurch erkennt Adjust auch nachträgliche Vektormischungen oder Umordnungen mit unveränderter Sequenzlänge. Adjust deshalb **vor einer solchen Prompt-Mischung** einsetzen. Reine Kopien und Änderungen räumlicher Conditioning-Metadaten bleiben zulässig; mehrere Adjust-Nodes können direkt hintereinander verwendet werden, weil jede ihre Bindung erneuert.

Die neue Vorlage besteht die native Core-Promptvalidierung mit **neun ausführbaren Nodes** und gültigen Verbindungen. Das ist eine Strukturprüfung ohne Modellgewichte; weitere Prüfungen sind im [Validierungsstand](../docs/VALIDIERUNG.md) aufgeführt.

## MOSS: Balancer und Sculpt

Den CLIP-Ausgang des MOSS-Loaders (Typ `moss_image`) an `tokenizer` des **T5/Qwen Equal-Length Prompt Balancer (Oneko)** anschließen. Positiv- und Negativtext dort eintragen beziehungsweise die Textausgänge des Refiners verbinden. Die beiden Conditioning-Ausgänge ersetzen die bisherigen Text-Encode-Ausgänge am Sampler.

- Bei MOSS behalten beide Balancer die nativen positiven und negativen Textlängen. `target` wird ignoriert, auch bei einem Wert größer als 0. Der INT-Ausgang `effective_target` ist das Maximum der beiden nativen Rohzählungen und kein gemeinsames Paddingziel; die Rohzählung enthält die MOSS-Chatvorlage. Der Report zeigt `MOSS native lengths` und `requested target not applied`. Andere T5-/Qwen-Pfade behalten ihren bisherigen Längenausgleich.
- Für Sculpt den **T5/Qwen Sculpt Equal-Length Prompt Balancer (Oneko)** verwenden. Neue Nodes starten positiv mit `3.0 / backward / mean * attention`, negativ mit `1.0 / forward / mean` und `top_k=64`. Zum neutralen Vergleich beide Intensitäten auf `0` und beide Normalisierungen auf `none` setzen. Stärke 0 allein schaltet eine gewählte Normalisierung nicht ab.
- **CLIP Sculpt Text Encode (Oneko)** und **Regional Sculpt Prompt Encoder (Oneko)** verwenden denselben Schutz: nur Text innerhalb vollständig erkannter User-Turns wird bearbeitet. Rollen, Chat-/Thinking-Marker, Padding und multimodale Einträge bleiben erhalten. Das gilt auch für Qwen3VL.
- Bereits formatierte Chats verarbeitet der native Tokenizer ohne erneute Einrahmung. Mehrere vollständige User-Turns sind erlaubt. Unbekannte Rollen werden übersprungen; bei fehlendem Abschluss oder verschachtelten Turns wird die betroffene Tokensequenz nicht gesculptet. Ein offener abschließender Assistant-/Thinking-Bereich gehört zur nativen Vorlage und bleibt geschützt. Fehlende Tokenizer-Metadaten führen ebenfalls zu keiner Bearbeitung. Die Reports nennen diese Schutzregel und Token-Diagnosen.
- Sondermarker innerhalb des Usertexts bleiben unverändert; ausdrücklich zwischen solchen Markern eingegebener Nutzertext kann weiterhin bearbeitet werden. Bei leerem Nutzertext sind null Tokens bearbeitbar.

Der Nutzervergleich mit gleichem Seed und identischen verfeinerten Prompts zeigte starke Übersteuerung durch das frühere gemeinsame Padding der Balancer. Deshalb bleiben bei MOSS jetzt die nativen Textlängen erhalten. Der erneute GPU-Kontrollvergleich bei 512 × 768 bestätigt für den einfachen Balancer und den neutralen Sculpt-Balancer pixelidentische Ausgaben zum Core. Lokale Tokenisierung, Masken und Sculpt-Verarbeitung sind geprüft; der zeilenweise Zugriff auf die echte quantisierte MOSS-Embedding-Tabelle wurde zusätzlich gezielt auf der GPU geprüft. Die Suche zeigt Fortschritt und Laufzeit; Abbrechen wird zwischen den Arbeitsschritten berücksichtigt. Nach einer Codeaktualisierung ComfyUI neu starten. Die geprüfte MOSS-Grundpipeline ist oben beschrieben. Regional Rect ist mit Schritt 3 repariert; ein echter Zwei-Regionen-Lauf in Paket F setzt einen roten Pilz links und einen blauen Kristall rechts korrekt um. Auch der aktive Sculpt-Balancer mit den Vorgaben 3/backward/mean × attention und 1/forward/mean wurde mit normaler Belichtung ausgeführt; allgemeine Bildqualität bleibt szenenabhängig.

## MOSS: Regional Rect und Split

Die Ausgänge `conditioning_1`, `conditioning_2` und bei drei Regionen `conditioning_3` des Regional-(Sculpt-)Encoders an die entsprechenden Eingänge von **Native Regional Rect Conditioning (Oneko)** oder **Native Regional Split Conditioning (Oneko)** anschließen. Den gemeinsamen Conditioning-Ausgang als positives Conditioning des Samplers verwenden. Breite und Höhe entsprechen dem tatsächlich erzeugten Bild. Die Masken werden vom Core auf die Latentgröße skaliert; MOSS benötigt hier keine manuelle Division durch 8 oder 16.

[Beispiel 03](oneko_example_03_regional_rect_native_conditioning.json) zeigt drei Rechtecke mit vollständiger Abdeckung und leichter Überlappung. Die dortigen Loader-/Latent-Nodes sind für einen Checkpoint-Workflow vorgesehen; im MOSS-Workflow die vorhandenen MOSS-Loader und den MOSS-Empty-Latent beibehalten. Ein konkretes Layout:

| Region | x | y | w | h |
|---|---:|---:|---:|---:|
| Links | 0,00 | 0 | 0,36 | 1 |
| Mitte | 0,32 | 0 | 0,36 | 1 |
| Rechts | 0,64 | 0 | 0,36 | 1 |

Mit `region_count=3` alle drei Conditionings verbinden; zunächst `set_cond_area=default`, Stärken jeweils 1 und `soft_edge=0` verwenden. `soft_edge` ist eine Kantenglättung in Bildpixeln. Bei zwei Regionen bleibt `mask_3` leer.

Die ausgegebenen Masken entsprechen den gewählten Rechtecken: Lücken werden nicht automatisch gefüllt oder einer anderen Region zugewiesen. Für einen überall beschriebenen Hintergrund das Bild vollständig mit Regionen abdecken oder ein globales Conditioning über Core `ConditioningCombine` hinzufügen; dieses wirkt dann auch innerhalb der Regionen mit. In Überlappungen mischt Core die Modellvorhersagen nach Maskenwerten und Stärken. `default` berechnet pro Region das gesamte Bild; `mask bounds` beschränkt die Berechnung auf den Maskenbereich und kann deshalb Komposition und Bildwirkung verändern. Für diesen Modus bei 5D-Latents wie Anima ist eine separate Core-Korrektur erforderlich. Mit Core-Versionen ohne die Korrektur bei 5D-Latents `default` verwenden.

## MOSS: DiT Block Noise

Im [MOSS-Beispiel mit SLG](oneko_moss_dit_block_noise.json) führt die Modellverbindung über **DiT Block Noise (Oneko)** und SLG zum Sampler. SLG und Noise können auch in umgekehrter Reihenfolge verbunden werden.

| Regler | Bedeutung |
|---|---|
| `blocks` | Nullbasierte Indizes, etwa `0, 4-7, 22`; `all` wählt alle vorhandenen Blöcke, leer schaltet den Patch aus. Ungültige/zu große Indizes werden gemeldet. |
| `noise_type` | Vorhandene Oneko-Noise-Typen; Gaussian ist die Vorgabe. Räumliche Profile werden auf dem Zielbildraster erzeugt. |
| `noise_strength` | Bereich **−5 bis +5**. Stärke relativ zur RMS-Größe der Bildfeatures, geteilt durch die Quadratwurzel der Anzahl ausgewählter Blöcke. Negative Werte kehren die Noise-Richtung um; sie bedeuten kein Entrauschen. Vorgabe `0` ist neutral. |
| `seed` | Reproduzierbares Noise pro Block und Sigma. Für Vergleiche Seed-Steuerung auf `fixed` setzen. |
| `start_percent` / `end_percent` | Zeitfenster des Denoisings von 0 bis 1. |

Im Beispiel zuerst Stärke **0**, dann **0.02** vergleichen; Sampler- und Noise-Seed sowie Prompt festhalten. Die Beispielwerte `blocks=20-24` und Zeitraum `0–0.5` dienen dem Vergleich, nicht als zugesicherte Qualitätsverbesserung. Modell-, Textencoder- und VAE-Dateien aus der eigenen Installation wählen.

Noise wird nach dem ursprünglichen Block berechnet und ausschließlich den ersten H×W Zielbildtokens hinzugefügt. Texttokens, mitgeführte Referenztokens und zwischengespeicherte Referenz-K/V erhalten direkt kein Noise. Spätere Attention kann Bildänderungen natürlich auf andere Hidden States übertragen. Das Raster wird pro Durchlauf neu aus dem tatsächlichen Input bestimmt, auch bei regionalen Ausschnitten.

Bestehende Block-Replacements bleiben aktiv. Rufen sie den Originalblock auf, wird dessen Ergebnis bearbeitet; überspringen oder ersetzen sie ihn vollständig (z. B. SLG), entfällt dort auch Noise. Mehrere Noise-Nodes lassen sich kombinieren; ihre Reihenfolge beeinflusst das Ergebnis. Neue Nodes sind neutral. Räumlich hochskalierende Profile wie `highres_pyramid` benötigen bei den großen DiT-Features mehr Speicher als Gaussian.

### AuraFlow und Pony V7

Verbinde den `MODEL`-Ausgang von **DiT Block Noise (Oneko)** mit CFG Guider und BasicScheduler. Bei Pony V7 stehen `0-3` für die Doppelblöcke und `4-35` für die Einzelblöcke. `15-30` wählt damit die Einzelblöcke mit internen Indizes `11-26`. Das Bildraster ergibt sich aus der zur Patchgröße aufgerundeten Latentgröße. In den Einzelblöcken erhält der Bildteil am Ende der gemeinsamen Sequenz das Noise.

## UNet Block Noise: Modellgrenze

[Beispiel 06](oneko_example_06_controlled_noise_stages_unet_patch.json) benötigt ein Core-UNet-Modell, etwa SD 1.x, SD 2.x oder SDXL. Für Anima, MOSS-Image und AuraFlow (Pony V7) gibt es **DiT Block Noise (Oneko)**. [Zuordnung nach Modellarchitektur](../README.md#block-noise-nach-modellarchitektur)

## MOSS: Loader und Pixel Anchored Remaster

Im **Diffusion Model + CLIP + VAE Cycler Loader (Oneko)** die bereits installierten MOSS-Komponenten wählen und **clip_type = moss_image** setzen. Modell, CLIP und VAE an dieselben Anschlüsse wie bei den drei nativen Loadern weiterreichen. Die CLIP-Typauswahl folgt jetzt der installierten Core-Version; die Voreinstellung bleibt stable_diffusion.

Der bestehende [MOSS-Workflow](oneko_empty_latent_aspect_ratio_moss.json) dient als Ausgangspunkt. Für einen Remaster-Durchlauf das dekodierte Bild an **Pixel Anchored Remaster (Oneko)** anschließen und dasselbe Modell, VAE sowie positive/negative Conditioning verwenden. final_image an die Bildvorschau beziehungsweise Save Image weiterreichen.

| Einstellung / Ergebnis | Beispiel |
|---|---|
| Eingangsbild | 1024 × 1536 |
| VAE | MOSS / FLUX.2, räumlicher Faktor 16 |
| pixel_scale | 0.90 |
| Downscale vor VAE Encode | 912 × 1376 |
| Remaster-Latent | [1, 128, 96, 64] |
| Endbild | 1024 × 1536 |
| denoise | 0.16; bei 0 wird Sampling übersprungen |
| remaster_blend | 0.35; 0 erhält den auf Endmaße gebrachten Pixelanker, 1 das volle Remaster-Ergebnis |

Die Maße richten sich nach dem verwendeten VAE. Nicht passende Endmaße werden auf das Raster abgerundet, bei MOSS auf Vielfache von 16; die bisherige Mindestgröße von 64 Pixeln je Seite bleibt erhalten. Faktor-8-VAEs behalten ihr bisheriges Größen-/Interpolationsverhalten. Im settings_report stehen die tatsächlich vorgesehenen Endmaße. Diese Beispiele erklären die Bedienung; eine neue Bildqualitätsbewertung ist damit nicht verbunden.

## MOSS: HiResFix Tiled

Für eine wiederholbare Textur im Beispiel 04 ein kachelbares Bild an den Bildeingang legen und `seamless_mode=xy`, `seamless_padding=128` und `seamless_blend=64` wählen. Für die Kontrolle **Offset Image** hinter den ersten Ausgang schalten und beide Achsen um 50 % verschieben. Die vier Ecken treffen sich dann in der Mitte. Mit `repeat_x=2` und `repeat_y=2` sieht man das Muster als Fläche. Für eine Prüfung mit und ohne Wavelet den Seed fixieren und nur `color_correction` wechseln.

Mit `x` werden links und rechts verbunden, mit `y` oben und unten. Für gewöhnliche Fotos oder Illustrationen bleibt `off` sinnvoll. Die Eingabe sollte an den gewählten Rändern bereits zusammenpassen. Das Verfahren kann bei stark voneinander abweichenden Motiven Doppelkonturen erzeugen. Den nativen Seamless-Patch für Modell und VAE nur beim Erzeugen der ganzen Ausgangstextur verwenden. Für die einzelnen USDU-Ausschnitte das ungepatchte Modell und VAE anschließen.

Das dekodierte Bild an **HiResFix Tiled (Oneko)** anschließen; Modell, VAE, positive/negative Conditionings und ein bereits installiertes Upscale-Modell verbinden. [Beispiel 04](oneko_example_04_hiresfix_tiled.json) zeigt die Verdrahtung. Für MOSS die dortige Checkpoint-Pipeline durch MOSS-Loader und MOSS-Latent ersetzen.

- **Tiles und Padding:** Die wirksamen Tilemaße werden so aufgerundet, dass Tilegröße einschließlich `tile_padding` auf dem VAE-Raster liegt, bei MOSS/FLUX.2 auf Vielfachen von 16. Das Padding selbst bleibt auf dem eingestellten Wert. Die endgültigen Bildmaße folgen dem Upscaling.
- **Wavelet-Farbkorrektur:** `color_correction=wavelet` gleicht das fertige Bild an Farben und Helligkeit des ursprünglichen Eingabebilds an. `color_strength=1` übernimmt die grobe Farbverteilung vollständig, `0.5` mischt zur Hälfte und `0` lässt das Ergebnis unverändert. Feine Details bleiben aus dem verfeinerten Bild erhalten. Beispiel 04 aktiviert Wavelet mit Stärke 1; neu hinzugefügte Nodes und ältere Workflows starten mit `none`. Die Korrektur betrifft nur den Ausgang `image`, benötigt ComfyUI 0.47.0 und verarbeitet pro Batch-Eintrag das vollständige Endbild.
- **Interne Referenz:** Neue Nodes starten mit `use_reference_latent=false`. Die Option ist zusätzliches, experimentelles Referenz-Conditioning und erfordert einen dafür geeigneten Checkpoint. Sie ist kein allgemeiner Bildschutz; normales Img2Img startet bereits vom kodierten Tile. Bei Faktor 16 wird das gesamte hochskalierte Bild nach dem USDU-Zuschnitt als Referenz angefügt. In Batches erhalten die Tiles die Referenz ihres Ausgangsbilds. Gespeichertes `true` bleibt erhalten und muss bei gewöhnlichem MOSS-T2I-HiRes ausdrücklich ausgeschaltet werden.
- **Externe Referenzen:** Bereits im eingehenden Conditioning vorhandene `reference_latents` werden bei Faktor 16 mit einer verständlichen Fehlermeldung abgewiesen. Ultimate SD Upscale schneidet diese mit festem Faktor 8 und anhand der ersten Tile-Region zu. Solche externen Referenzen für normales Img2Img entfernen. Die interne Referenz ist nur bei passendem Modelltraining eine Alternative.
- **Speicherbedarf:** Die interne Referenz umfasst das ganze hochskalierte Bild. Das kann gerade bei großen MOSS-Bildern viel VRAM benötigen; kleinere Tiles verkleinern diese Referenz nicht. Bei gewöhnlichem MOSS-T2I-HiRes ausgeschaltet lassen. Ein passendes Referenztraining und ausreichend Speicher sind getrennte Voraussetzungen. Bei 2048 × 3072 beträgt allein der MOSS-Referenz-K/V-Cache bei BF16 rechnerisch 11,81 GiB; dies ist kein gemessener VRAM-Peak.
- **Differential Diffusion:** Die geprüfte Ultimate-SD-Upscale-Version **1.7.2** liefert dem Sampler keine `noise_mask`. Deshalb bewirkt `use_differential_diffusion` dort keine progressive Maskierung der Tiles. Oneko gibt dafür einmal pro Lauf eine Warnung aus. USDU fügt die dekodierten Tiles weiterhin mit seinen Pixelmasken zusammen.

**Erprobter Ausgangspunkt für den Hooch-MOSS-T2I-Vergleich:** `use_reference_latent=false`, `use_differential_diffusion=false`, `noise_type=gaussian`, `noise_profile=gaussian`, Stärke 1, `denoise=0.20`, 20 Schritte, Euler/beta57, CFG 2.5, fester Seed. Ein nicht-gaussisches `noise_profile` übersteuert `noise_type`; für echtes Gaussian müssen beide auf `gaussian` stehen. Der Denoise-Wert beschreibt den Anteil am Sampling-Zeitplan, keine lineare Rauschmenge. Das sind Vergleichswerte für diese Szene, keine universellen Optimalwerte.

CPU-Integrationstests prüfen VAE-Raster, nichtleere 128-Kanal-Latents, Batchzuordnung und die Weitergabe vorhandener Masken. Ein kleiner echter MOSS-Lauf mit RealESRGAN_x2 von 256 × 384 auf 512 × 768, vier Tiles und interner Referenz ist erfolgreich geprüft. Dieser frühere kleine Lauf bestätigte nur den technischen Referenzpfad. Die anschließende Hooch-Nachprüfung bestätigt einen einzelnen 2048 × 3072-Lauf ohne Referenz mit den oben genannten Werten und sauberen Konturen. Weitere Modelle, Szenen und hohe Tile-Batches bleiben offen; Einstellungen, Laufzeiten und Vergleichsgrenzen stehen im [Validierungsstand](../docs/VALIDIERUNG.md).

## Bild-Workflows im ComfyUI-UI-Format

| Datei | Zweck |
|---|---|
| [oneko_moss_oneko_pipeline.json](oneko_moss_oneko_pipeline.json) | MOSS-Grundpipeline mit Oneko-Loader, Empty Latent und Universal KSampler |
| [oneko_moss_conditioning_adjust.json](oneko_moss_conditioning_adjust.json) | MOSS-Presetvergleich mit neutralen Oneko-Encodern und getrenntem positiven/negativen Conditioning Adjust |
| [oneko_moss_prompt_refiner.json](oneko_moss_prompt_refiner.json) | MOSS-Textvorbereitung mit Ollama, räumlichen Vorgaben und wortgetreuem Schildtext; ohne Bildgenerierung |
| `oneko_example_01_basic_loader_universal_sampler.json` | Checkpoint-Cycler, externer Guider/Sampler und Oneko Noise |
| `oneko_example_02_regional_split_native_conditioning.json` | Geteilte Regionen mit nativem Conditioning |
| `oneko_example_03_regional_rect_native_conditioning.json` | Rechteckregionen mit nativem Conditioning |
| `oneko_example_04_hiresfix_tiled.json` | Upscaling und Oneko-USDU-HiResFix; Original-USDU benötigt |
| `oneko_example_06_controlled_noise_stages_unet_patch.json` | Kontrollierte Samplingabschnitte und UNet Block Noise Patch |
| `oneko_example_07_simple_universal_ksampler.json` | Kurzer Einstieg mit integriertem Universal KSampler |

Die Nummern der übernommenen Beispiele bleiben zur Wiedererkennung erhalten. Beispiel 05 entfällt mit dem Pair-Cycler. `your_checkpoint.safetensors` und `your_upscale_model.pth` müssen vor Ausführung im Editor ersetzt werden. Es werden keine Modelle heruntergeladen.

## Empty Latent mit Formatauswahl

[`oneko_empty_latent_aspect_ratio_moss.json`](oneko_empty_latent_aspect_ratio_moss.json) verbindet die neue Node mit einem nativen MOSS-Text-to-Image-Workflow. Modellnamen stammen aus der offiziellen Vorlage; bei Bedarf in den Loadern durch eigene, bereits installierte Dateien ersetzen.

- **Seitenverhältnis:** Quadrat, Foto-Hoch-/Querformat, 3:4/4:3, 9:16/16:9 und 21:9. Die Größe wird wie beim Core Resolution Selector über das MP-Budget bestimmt. `2:3 (Portrait Photo)` mit **1.5 MP** ergibt **1024 × 1536**.
- **Freie Maße:** `aspect_ratio = custom` verwenden. In diesem Modus zählen `width` und `height`, nicht `megapixels`.
- **Tauschen und Skalieren:** `swap_dimensions` tauscht die Seiten; `scale_factor` skaliert danach beide Seiten. Die Ausgänge `width`/`height` melden die ausgerichteten Endmaße.
- **Latent-Format:** `auto` überlässt die Formatanpassung dem Sampler. `MOSS / FLUX.2` erzeugt direkt 128 Kanäle bei Faktor 16. SD1/SDXL und SD3/FLUX.1 stehen separat bereit. Alle Ausgaben tragen die benötigten Skalierungsmetadaten.

Auto und MOSS/FLUX.2 runden die Endmaße auf Vielfache von 16, die übrigen Formate auf Vielfache von 8. Für MOSS im Beispiel Batch 1 beibehalten. LATENT direkt mit dem Sampler verbinden; `width`/`height` lassen sich für weitere größenabhängige Nodes nutzen.

## Video

`wan22/wan2.2_segment_assemble.json` ist eine UI-Vorlage für den Zusammenbau vorhandener **Oneko**-Segmentläufe. Zuerst mit `OnekoWan22SegmentStore` Segmente unter einer gemeinsamen Run-ID speichern, anschließend diese ID im Assembler wählen.

Die minimale Generierungskette lautet: Wan-Modell/CLIP/VAE → Text-Encoding → `OnekoWan22VideoSettings` → `OnekoWan22TI2VLatent` → Sampler → VAE Decode → `OnekoWan22SegmentStore`. Fortsetzung beginnt mit `OnekoWan22SegmentLoader`; dessen Endframe wird zum Startbild des nächsten Segments. Ab dem zweiten Segment das doppelte erste Frame beim Speichern entfernen. TI2V-5B und dessen 48-kanalige VAE verwenden.

## Audio

[`oneko_ollama_verse_maker.json`](oneko_ollama_verse_maker.json) erzeugt aus einer neutralen Liedidee deutsche Lyrics und den passenden englischen Musikstil und zeigt beide Texte sowie den Report über Core `PreviewAny` an. Benötigt Ollama und ein bereits installiertes Textmodell; erzeugt kein Audio. `Neu schreiben` nutzt Idee und Vorgaben, `Überarbeiten` benötigt einen Ausgangstext. Strukturregler und freie Wünsche lassen sich kombinieren; ausdrücklich abweichende Wünsche haben Vorrang. Modell auswählen und für neue Varianten den Seed ändern.

Für YuE2: `lyrics` und `style` des Verse Makers jeweils an **beide** Nodes `YuE2GenerateABC` und `YuE2GenerateMusic` anschließen; ABC-Ausgang wie bisher an die Musik-Node. Für ACE kann `style` als Tags-Text und `lyrics` als Liedtext genutzt werden. Der Verse Maker erstellt keine ACE-Timeline-Pläne.

[`oneko_audio_timeline_modular.json`](oneko_audio_timeline_modular.json) zeigt zwei Spuren, je eine Spur-Node mit Audioeingang, Masterregler im Mixer und FLAC-Ausgabe. Die Core-`EmptyAudio`-Nodes erzeugen zum sofortigen Funktionstest **Stille** und benötigen keine Modelle oder Eingabedateien. Für hörbare Inhalte diese beiden Quellen durch `LoadAudio` oder beliebige Audiogeneratoren ersetzen. Die zweite Spur beginnt nach einer Sekunde; der Mixer ergänzt selbstständig weitere Spur-Eingänge.

Für fertige Audiodateien: Core LoadAudio → `OnekoAudioTimelineMixer5` → Core SaveAudio. Spuren an `audio_1` bis `audio_5` anschließen; Gain, Offset, Fades, Zielrate und Peakmodus pro Bedarf einstellen. Der Mixer verarbeitet Standard-`AUDIO`-Dictionaries.

Für ACE-Songs: Tags/Lyrics → `OnekoAceSongVariationDirector` → `OnekoAceSongTimelineConditioning` → passende ACE-Step-1.5-Samplingkette → Audioausgabe. Den `plan_json`-Ausgang des Directors mit dem entsprechenden optionalen Timeline-Eingang verbinden. Zusätzlich das ACE-CLIP-Modell an `clip` und das bereits erzeugte ACE-Basisconditioning an `base_conditioning` anschließen. Der Director benötigt Ollama; die Timeline ergänzt die vorhandene ACE-Konditionierung.

Diese Audio-/Video-Verdrahtungen beschreiben die übernommenen Verträge. Vollständige Audio-/Video-Modellläufe sind damit noch nicht als visuell/akustisch abgenommen dokumentiert.
