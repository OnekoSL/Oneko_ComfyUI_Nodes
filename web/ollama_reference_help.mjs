// Display text only. Each entry supplies the heading, effect and a practical use.
const fields = {
    instruction: [
        "Gewünschte Szene",
        "Beschreibe, wer was tut, wo die Szene spielt und welche Details wichtig sind. Du kannst auf Deutsch schreiben.",
        "Dein Text hat bei Kleidung, Aussehen und Handlung Vorrang. Feste Positionen bestimmen die Platzierung. Ohne Bild ist ein Text nötig.",
    ],
    ollama_model: [
        "Ollama-Modell",
        "Dieses Modell analysiert die Vorlagen und schreibt den englischen Prompt.",
        "Mit Bildern brauchst du ein installiertes Modell mit Bilderkennung (Vision). Bei 0 Bildern genügt ein Textmodell. Das Format wählst du unter Zielmodell.",
    ],
    seed: [
        "Seed für Ollama",
        "Startwert für die Wortwahl bei Bildanalyse und Prompt. Der Bildgenerator hat einen eigenen Seed.",
        "Zum Vergleichen „fixed“ wählen und nur einen Regler ändern. „randomize“ würfelt neu, „increment“ zählt hoch und „decrement“ herunter.",
    ],
    ollama_url: [
        "Ollama-Server",
        "An diese Adresse sendet die Node deine Texte und Referenzbilder.",
        "Für Ollama auf diesem PC passt gewöhnlich http://127.0.0.1:11434. Ändere die Adresse nur für einen anderen Port oder einen vertrauten Server.",
    ],
};

const profiles = {
    z_image: "Natürliche englische Sätze. Motiv und Bildaufbau kommen zuerst, dann Umgebung, Licht und Stil.",
    krea2: "Das Motiv steht vorn. Medium, Anzahl, Positionen und gewünschte Beschriftungen bleiben Teil der Bildbeschreibung.",
    moss_image: "Ganze Sätze mit Blickwinkel, genauer Personenzahl und Platzierung. Gewünschte sichtbare Schrift bleibt wörtlich erhalten.",
    anima: "Kurze Tagzeile und anschließend englische Sätze. Nenne gewünschte Künstler oder Score-Tags ausdrücklich in der Szene.",
    pony_v6: "Beginnt mit score_9, score_8_up und score_7_up. Danach folgen kurze Tags für Motiv und Komposition.",
    pony_v7: "Beginnt mit score_9 und style_cluster_430. Danach folgt eine Beschreibung von Vorder- und Hintergrund.",
    illustrious: "Kurze, durch Kommas getrennte Booru-Tags für Motiv, Handlung, Komposition, Umgebung und Stil.",
    wan2_2_video: "Eine durchgehende Videoeinstellung. Beschreibe das Anfangsbild, die Bewegung von Figur und Kamera sowie das Schlussbild.",
};

const regionalProfiles = {
    Automatisch: "Die Node erkennt Anima, Krea 2, MOSS oder SDXL am Textencoder. CLIP-L und CLIP-G ergeben SDXL.",
    Anima: "Kurze englische Beschreibungen für den Anima-Encoder.",
    "Krea 2": profiles.krea2,
    MOSS: profiles.moss_image,
    SDXL: "Kompakte englische Bildbeschreibungen für CLIP-L und CLIP-G.",
    "Pony V6": profiles.pony_v6 + " Die Score-Tags stehen nur in der gemeinsamen Szene.",
    "Illustrious XL": profiles.illustrious + " Szene und lokale Details erhalten eigene Taglisten.",
};

const details = {
    "Automatisch": ["ein passender Umfang", "die nötigen Tags", "Der Umfang richtet sich nach der Szene."],
    "Normal": ["80–150 Wörter", "15–20 Tags", "Für ein Motiv mit Umgebung."],
    "Kompakt": ["1–2 Sätze", "8–14 Tags", "Für einfache Motive und schnelle Vergleiche."],
    "Ausführlich": ["110–170 Wörter", "20–35 Tags", "Oneko-Standard. Ein guter Start für Szenen mit Figuren, Handlung und Umgebung."],
    "Sehr ausführlich": ["190–260 Wörter", "35–50 Tags", "Für komplexe Szenen, in denen feine Unterschiede bei Materialien, Gesten oder Licht wichtig sind."],
};

const modes = {
    output_mode: {
        "Prompt": ["Nur der fertige englische Positivprompt ist aktiv.", "Verbinde prompt direkt mit einem Textencoder oder mit Preview Any zur Kontrolle."],
        "Präprompt": ["Sechs englische Texte für den Prompt Refiner. Der Ausgang prompt bleibt inaktiv.", "Verbinde word_salad, style_anchor, left, right, top und bottom mit den gleichnamigen Eingängen des Refiners."],
        "Beides": ["Alle sieben Ausgänge sind aktiv. Prompt und Refiner-Texte verwenden dieselbe Bildanalyse.", "Vergleiche den direkten Prompt mit der Version aus dem Refiner, ohne die Bilder zweimal analysieren zu lassen."],
    },
    fill_mode: {
        "Nur Vorgaben": ["Unbeschriebene Bildbereiche bleiben leer. Ein allgemeiner Hintergrund belegt allein keine vier Bereiche.", "Für enge Vorgaben, etwa nur eine Figur links und keine weiteren Details."],
        "Alle Felder ergänzen": ["Ollama füllt alle sechs Felder. Für freie Bereiche soll es passende Umgebung, Licht oder Flächen ergänzen.", "Für knappe Szenen, bei denen Ollama den Hintergrund ausgestalten darf."],
    },
    control_after_generate: {
        fixed: ["Behält den Ollama-Seed bei.", "Vergleiche zwei Werte für temperature bei gleicher Szene und gleichem Seed."],
        increment: ["Erhöht den Ollama-Seed pro Auftrag um 1.", "Teste eine Serie von Varianten und notiere den Seed deines Favoriten."],
        decrement: ["Verringert den Ollama-Seed pro Auftrag um 1.", "Gehe eine Reihe benachbarter Seeds rückwärts durch."],
        randomize: ["Wählt pro Auftrag einen zufälligen Ollama-Seed.", "Für neue Formulierungen bei gleicher Szene. Mit temperature 0 oder top_k 1 ist kaum Variation zu erwarten."],
    },
};

const positions = {
    Automatisch: ["Dein Szenentext bestimmt die Position im Zielbild.", "Für allgemeine Vorlagen wie Licht, Stil und Hintergrund oder wenn du die Position im Text beschreibst."],
    Links: ["Platziert die Merkmale aus Betrachtersicht links im Zielbild.", "Wähle für Person, Gesichtsausdruck, Pose und Kleidung der linken Figur jeweils Links."],
    Rechts: ["Platziert die Merkmale aus Betrachtersicht rechts im Zielbild.", "Wähle für Person, Gesichtsausdruck, Pose und Kleidung der rechten Figur jeweils Rechts."],
    Oben: ["Ordnet die Merkmale dem oberen Bildbereich zu.", "Für Himmel, Wolken oder eine Lichtquelle am oberen Bildrand."],
    Unten: ["Ordnet die Merkmale dem unteren Bildbereich zu.", "Für den Boden, Spiegelungen oder Details am unteren Bildrand."],
    Mitte: ["Platziert die Merkmale in der Bildmitte. Der Refiner erhält sie über word_salad.", "Für eine zentrale Figur. Wähle Mitte auch bei Gesichtsausdruck, Pose und Kleidung."],
};

function samplingHelp(name, value, read) {
    const decimal = value.toFixed(2).replace(".", ",");
    const oneChoice = read("top_k") === 1;
    const greedy = read("temperature") === 0;
    if (name === "temperature") {
        const effect = value === 0 ? "Bei 0 wählt Ollama den wahrscheinlichsten nächsten Textbaustein (Token)."
            : value < 0.5 ? "Ollama bevorzugt naheliegende Formulierungen. Das hilft, wenn die Beschreibung zwischen Durchläufen möglichst wenig schwanken soll."
            : value < 1 ? "Mittlere Werte lassen unterschiedliche Formulierungen zu und bevorzugen weiterhin naheliegende Wörter."
            : value === 1 ? "Bei der Bildanalyse und beim Schreiben lässt Ollama mehr Wortvarianten zu als bei niedrigeren Werten."
            : "Seltenere Formulierungen werden wahrscheinlicher. Bei hohen Werten kann Ollama leichter Details erfinden.";
        return ["temperature · " + decimal, effect,
            oneChoice ? "Bei top_k 1 bleibt nur eine Wahl. Erhöhe top_k, um die Wirkung von temperature zu vergleichen."
                : "Teste 0,30 bei festen Vorgaben oder 0,70 für etwas Variation. Über dem Oneko-Standard 1,00 werden ungewöhnliche Formulierungen wahrscheinlicher."];
    }
    if (name === "top_p") {
        const effect = value === 1 ? "Bei 1,00 entfällt diese Grenze. top_k kann die Auswahl weiter einschränken."
            : value === 0 ? "Bei 0 bleibt in der Regel nur der wahrscheinlichste nächste Textbaustein (Token)."
            : "Ollama nimmt die wahrscheinlichsten nächsten Textbausteine (Tokens), bis sie zusammen mindestens " +
              Math.round(value * 100) + " % Wahrscheinlichkeit erreichen. Die Anzahl kann bei jedem Schritt wechseln.";
        return ["top_p · " + decimal, effect,
            greedy || oneChoice ? "Bei temperature 0 oder top_k 1 hat top_p praktisch keinen Spielraum."
                : "Teste 0,80 für eine engere Wortwahl. 0,95 ist der Oneko-Standard. Bei 1,00 fällt dieser Filter weg."];
    }
    const effect = value === 0 ? "Bei 0 entfällt die feste Obergrenze. top_p kann die Auswahl weiter eingrenzen."
        : value === 1 ? "Nur der wahrscheinlichste nächste Textbaustein (Token) bleibt übrig. Damit haben temperature und top_p kaum Einfluss."
        : "Ollama berücksichtigt pro Schritt höchstens die " + value + " wahrscheinlichsten nächsten Textbausteine (Tokens). top_p kann die Auswahl weiter einschränken.";
    return ["top_k · " + value, effect,
        greedy ? "Bei temperature 0 wird ohnehin der wahrscheinlichste Token gewählt. Zum Vergleichen erst temperature erhöhen."
            : "Teste 20 für weniger Wortvarianten oder 64 als Oneko-Standard. 1 erlaubt nur eine Wahl, 0 hebt diese Grenze auf."];
}

export function settingHelp(name, value, read) {
    if (Object.hasOwn(fields, name)) return fields[name];
    if (["temperature", "top_p", "top_k"].includes(name) && Number.isFinite(value)) {
        return samplingHelp(name, value, read);
    }
    if (name === "target_profile" && Object.hasOwn(regionalProfiles, value)) {
        return [value, regionalProfiles[value], "Für Pony V6 und Illustrious XL das Profil selbst wählen. " +
            "Der Checkpoint kommt vom Loader. Fertig angeschlossene Texte bleiben unverändert."];
    }
    if (name === "target_profile" && Object.hasOwn(profiles, value)) {
        return [value, profiles[value], "Wähle das Profil deines Bild- oder Videomodells. Beim Refiner dasselbe Profil einstellen."];
    }
    if (name === "detail_level" && Object.hasOwn(details, value)) {
        const [prose, tags, usage] = details[value];
        const profile = read("target_profile");
        if (value === "Automatisch") return [value, usage, "Einfache Motive dürfen kurz bleiben."];
        if (Object.hasOwn(regionalProfiles, profile)) {
            const effect = ["Pony V6", "Illustrious XL"].includes(profile)
                ? "Ollama orientiert sich für das gesamte Bild an " + tags + ". Die Regionen enthalten nur lokale Merkmale."
                : "Regelt den Umfang der Szene und der regionalen Beschreibungen. Die genaue Länge hängt vom Zielmodell ab.";
            return [value, effect, usage];
        }
        const krea = { Kompakt: "40–80 Wörter", Normal: "80–150 Wörter", Ausführlich: "150–230 Wörter", "Sehr ausführlich": "230–350 Wörter" };
        const goal = profile === "krea2" ? krea[value] : ["pony_v6", "illustrious"].includes(profile) ? tags : prose;
        const effect = read("output_mode") === "Präprompt"
            ? "Bestimmt, wie genau die sechs Texte für den Refiner die Szene beschreiben. Sie haben keine feste Wortzahl."
            : `Für den fertigen Prompt${profile ? " mit " + profile : ""} sind etwa ${goal} vorgesehen. Eine Längenangabe im Szenentext hat Vorrang.`;
        return [value, effect, usage];
    }
    if (name === "position" && Object.hasOwn(positions, value)) {
        const [effect, usage] = positions[value];
        return [value, effect + (value === "Automatisch" ? "" : " Hat Vorrang vor deinem Text."), usage];
    }
    if (name === "references") {
        const count = Number.parseInt(value, 10);
        if (count === 0) return [value, "Ollama erstellt den Prompt allein aus deinem Szenentext.", "Für eigene Ideen ohne Vorlage reicht ein Textmodell."];
        return [value, "Pro Anschluss wählst du eine Rolle und Position für alle Bilder daran. Unbelegte Eingänge sind erlaubt.",
            count === 1 ? "Für ein einzelnes Merkmal, etwa den Stil eines Fotos." : "Für mehrere Merkmale kannst du dasselbe Bild zweimal anschließen, etwa für Pose und Kleidung."];
    }
    if (name === "context_length") {
        const usage = Number(value) < 8192 ? "Für kurze Texte bei knappem Speicher. Mit Bildern oder langen Vorgaben kann der Platz zu knapp werden."
            : Number(value) === 8192 ? "Oneko-Standard. Bei langen Szenen oder vielen Bildnotizen kannst du 16384 testen. Größere Werte brauchen mehr Speicher."
            : "Für lange Szenen und viele Bildnotizen. Prüfe Modellgrenze und freien Speicher. Die gewünschte Textlänge steuerst du über den Detailgrad.";
        return [value + " Tokens", "So viel Platz hat Ollama pro Aufruf für Eingabe und Antwort zusammen.", usage];
    }
    if (Object.hasOwn(modes, name) && Object.hasOwn(modes[name], value)) {
        const [effect, usage] = modes[name][value];
        if (name === "fill_mode") {
            return [value, effect, read("output_mode") === "Prompt"
                ? "Bei Ausgabe „Prompt“ ohne Wirkung. Wähle „Präprompt“ oder „Beides“, um die Füllung zu nutzen." : usage];
        }
        return [value, effect, usage];
    }
}
