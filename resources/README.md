# Vokabulare

Die neun Listen `sfx_*.csv` enthalten 200 Geräuschbeschreibungen und 20 Angaben zur Akustik. Für leichten Regen auf Blättern wähle in **Multi Vocab String List (Oneko)** im ersten Slot `sfx_nature.csv`, `amount_1 = 1` und `word_index_1 = 13`. Mit `sfx_acoustic_modifiers.csv` und `amount_2 = 1` ergänzt du im zweiten Slot eine akustische Eigenschaft. Setze `amount_3` und `amount_4` auf `0`.

Der Textindex [Anima2B_Artist_Index_59k.txt](https://github.com/ThetaCursed/Anima-Style-Explorer/blob/1b17fbba0d4444d650a39f406ee30594cf128fef/Anima2B_Artist_Index_59k.txt) stammt aus dem Projekt Anima-Style-Explorer von ThetaCursed (© 2026 ThetaCursed, [MIT-Lizenz](LICENSE-Anima-Style-Explorer.md)). Oneko liest die 59.676 Zeilen mit führendem `@` als einzelne Tags und überspringt den Vorspann. Die bereinigte Liste `anima2b_artists_clean.csv` bleibt separat auswählbar.

Die Vokabular-Nodes lesen kommaseparierte Wörter oder Phrasen als UTF-8-Text und entfernen doppelte Einträge vor der deterministischen Auswahl. Die übernommenen Dateien `vocab.json`, `expression_styles.json` und `hair_style_mix.json` enthalten trotz ihrer historischen Endung ebenfalls solche Wortlisten, keine JSON-Objekte. Die Namen bleiben erhalten, damit gespeicherte Vokabularauswahlen weiterhin auflösbar sind.

Neue Listen vorzugsweise mit der Endung `.csv` anlegen. Kommas trennen Einträge; der Reader ist kein CSV-Parser mit Unterstützung für gequotete Kommas innerhalb eines Eintrags. Für benutzerspezifische Listen kann die bestehende Datei `ComfyUI/user/vocab.json` verwendet werden. Diese Datei wird nicht vom Repository angelegt oder überschrieben.
