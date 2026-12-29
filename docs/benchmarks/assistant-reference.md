# Erste lokale Referenz für deutsche Assistentenaufgaben

Die [quantisierte Fassung von Qwen3.8-27B](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06)
erreicht im [festgelegten Verfahren](assistant-protocol.md) **51 von
60 Punkten** und löst alle fünf Kontextpaare vollständig. Der
[englische NERVA-Prosagraph](direct-local-cell.md) kann keine der
66 Eingaben unverändert verarbeiten. Damit fehlen bei ihm für diese
Aufgaben bereits die Eingangssignale.

| Gruppe | Qwen Q4_K_M | NERVA Prosa 16443 |
|---|---:|---:|
| Textanweisungen | 10/10 | 0/10 |
| JSON | 7/10 | 0/10 |
| Kontext | 10/10 | 0/10 |
| Logik und Rechnen | 7/10 | 0/10 |
| Python lesen | 7/10 | 0/10 |
| Python-Ausdrücke schreiben | 10/10 | 0/10 |
| Eingaben darstellbar, einschließlich freier Fragen | 66/66 | 0/66 |

Die [ursprüngliche Vorverarbeitung](../../examples/fast_language/prose.rs)
beschränkt den Prosatext auf kleine lateinische Buchstaben und wenige
Satzzeichen. Jede deutsche Frage enthält mindestens einen Großbuchstaben.
Eine Kleinschreibung oder Ersetzung unbekannter Zeichen würde gerade
bei den Text-, JSON- und Python-Aufgaben die Anforderung verändern.
Diese Nullwerte messen die fehlende Abdeckung. Der [neue Trainingsweg
für Dialoge](../neural-dialog.md) verwendet reversible UTF-8-Bytes.

## Einordnung der neun fehlenden Punkte

Die [gespeicherten Qwen-Antworten](assistant/qwen-q4.json) enthalten
bei Aufgaben 14, 16 und 19 die richtigen Arrays unter einem zusätzlichen
Objektschlüssel. Aufgabe 36 erhielt „Nein“ statt „nein“. Die strikte
Auswertung zählt diese vier Fälle als Fehler. Bei 35 war nur ein
Farbname verlangt. Die Ausgabe erreichte während einer Erläuterung
das Limit. Bei 37 genügt eine Wägung, das Modell nannte zwei.
Die Python-Aufgaben 42, 44 und 47 betreffen einen Schritt im
Zeichenindex, eine gefilterte Summe und ein Vorzeichen.
Die Punktzahl bleibt nach dieser Sichtung unverändert.

Von den sechs freien Antworten enthält die E-Mail beide Uhrzeiten
und die Bitte um Bestätigung. Die Erklärung zur Wäsche nennt den
Abtransport feuchter Luft, führt aber unnötig die Sonne ein.
Die Zusammenfassung beschreibt die fehlenden Räder. Der Code erhält
die Reihenfolge und enthält zwei plausible Tests. Diese Sichtprüfung
führt keinen generierten Code aus. Die Antworten zur API und zur
Vorführung brechen nach 256 Tokens ab. Die praktische Eignung für
umfangreiche Programmieraufträge bleibt offen.

## Umfang des Vergleichs

Die Referenz ist ein bereits trainiertes Modell in Q4_K_M mit
ausgeschalteter Denkphase. Seine Ergebnisse können von der
[Originalfassung](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
abweichen. Der Versuch misst weder deren Niveau noch Claude.
Die offenen Fragen sind unbewertet. Eine Lösung des kleinen Tests
wäre ein Zwischenziel für breitere, unabhängige Untersuchungen.

Der lokale Server lief 467,57 Sekunden inklusive Start, davon
6,14 Sekunden bis zur Bereitschaft. Er verbrauchte 4.551,31
CPU-Sekunden mit zehn Threads je Rechenphase und zwei parallelen
Anfragen. Der höchste gemeldete residente Speicher lag bei
29.858.612 KiB. Der Prozess verarbeitete laut Server 4.431
Eingabe- und 1.465 Ausgabetokens. Er lief auf dem Ryzen 9 7900X
ohne GPU-Auslagerung. Parallel liefen NERVA-Versuche. Für den
[Prosagraphen](assistant/prose.json) dauerte Laden und Ablehnen der
Fragen 0,021 Sekunden bei 32.204 KiB. Diese Zeiten sind wegen der
fehlenden Generierung beim Prosagraphen kein Geschwindigkeitsvergleich.

## Wiederholung

Der [Runner](tools/assistant_run.py) prüft den Hash der Referenz,
verwendet nur die lokale Schnittstelle und beendet seinen Server nach
dem Versuch. Er lädt keine Modelle herunter. In `REFERENZ` liegen
die GGUF-Datei mit den gespeicherten Prüfsummen und der Quellbaum von
[llama.cpp im verwendeten Stand](https://github.com/ggml-org/llama.cpp/tree/b20d25c0039729d5377509de1e1cd3fb6fe7e910)
unter `llama.cpp`. Der Pfad zum Programm ist
`llama.cpp/build-cpu/bin/llama-server`. Wir bauten mit CMake im
Release-Modus, `GGML_NATIVE=ON`, `GGML_CUDA=OFF` und ohne Weboberfläche.
Die 19.403.678.976 Bytes Modellgewichte liegen außerhalb des Repositories.

~~~sh
python3 -B docs/benchmarks/tools/assistant_eval.py docs/benchmarks/assistant/*.json
python3 -B docs/benchmarks/tools/assistant_run.py referenz.json reference REFERENZ
python3 -B docs/benchmarks/tools/assistant_run.py prosa.json direct prose-16443 16443-21.nvt --plain
~~~

Die JSON-Dateien enthalten je Frage den unveränderten Text, die
Antwort, den Abbruchgrund und die Tokenzahlen. Die Prüfsummen von
Modell und Programm stehen im jeweiligen Dateikopf.
