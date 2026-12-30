# Gemeinsames Dialogtraining mit und ohne lokale Strukturentwicklung

Von den vier Graphen löst keiner mehr als **eine von 192
Achtergruppen**. Die primäre Bedingung `all` erreicht eine Gruppe
mehr als `fixed`. Das [vorab gesetzte Ziel](dialog-assistant-practice-protocol.md#welche-lernmechanismen-helfen-gemeinsam)
waren mindestens 20 zusätzliche. Die Aufgabe mit neuen Namen und
die Textfragen bleiben ebenfalls weit vom [übergreifenden Ziel](dialog-assistant-transfer-protocol.md)
entfernt. Das beste Einzelergebnis in vertrauten Satzformen hat der
Graph mit lokaler Oja-Regel bei fester Struktur.

## Vollständige freie Antworten

| Lauf | Geübt /832 | Neue Kombination /768 | Neu formuliert /768 | Beide Fassungen /768 | Alle acht /192 | Neue Namen /288 | Text /64 | Frühere Prüfung /60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`fixed`](dialog-assistant/fixed-17034.json.gz) | 412 | 365 | 140 | 90 | 0 | 49 | 0 | 1 |
| [`oja`](dialog-assistant/oja-17034.json.gz) | 480 | **427** | 143 | 94 | 0 | 48 | 0 | 0 |
| [`structure`](dialog-assistant/structure-17034.json.gz) | 406 | 365 | 131 | 101 | 1 | 48 | 0 | 2 |
| [`all`](dialog-assistant/all-17034.json.gz) | 410 | 374 | 141 | 94 | 1 | 40 | 0 | 2 |

Eine Achtergruppe erfordert vier richtige Antworten auf denselben
Inhalt und noch einmal alle vier richtigen Antworten bei geänderter
Formulierung. Von 72 Vierergruppen mit neuen Namen gelingt keinem
Netz eine vollständige. Die letzte Spalte ist ein bekannter
Regressionstest. Die 64 natürlichen Textaufgaben gehören zum
[Entwicklungsbereich](dialog-assistant-transfer-protocol.md#übungen) aus
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad).
Der reservierte Testteil blieb geschlossen.

## Wo die Unterschiede entstehen

Alle Graphen erhalten exakt dieselben 301.056 Fragen mit 9.278.208
Übergängen und 1.396.392 Zielereignissen. Sie starten mit denselben
642 Eingabe- und 642 Ausgabeports, 192 inneren Zellen und 58.410
Synapsen. Auch `fixed` lernt Gewichte und Zelleigenschaften. `oja`
ergänzt die lokale Gewichtsregel. `structure` ergänzt gegenüber
`fixed` Geburt, Synapsenbildung und Abbau. In beiden wachsenden
Graphen kommen 32 Zellen mit 64 Relaiskontakten hinzu. Es entstehen
außerdem 768 neue Verbindungen und 96 werden entfernt.

| Gebiet | `fixed` | `oja` | `structure` | `all` |
| --- | ---: | ---: | ---: | ---: |
| Wort | 67 / 1 | 66 / 15 | 62 / 0 | 65 / 4 |
| Änderung | 52 / 9 | 54 / 3 | 42 / 4 | 48 / 2 |
| Beleg | 48 / 48 | 51 / 48 | 47 / 48 | 46 / 48 |
| Vergleich | 54 / 48 | 56 / 48 | 50 / 48 | 50 / 49 |
| Python lesen | 41 / 34 | 44 / 29 | 50 / 31 | 43 / 38 |
| JSON | 24 / 0 | 60 / 0 | 16 / 0 | 20 / 0 |
| Ausdruck | 76 / 0 | 89 / 0 | 92 / 0 | 94 / 0 |
| Zusammengesetzter Name | 3 / 0 | 7 / 0 | 6 / 0 | 8 / 0 |

Je Zelle Treffer bei vertrauter und neuer Formulierung, jeweils
von 96. 36 der 62 zusätzlichen Treffer durch Oja bei fester Struktur
kommen aus JSON. Bei den umformulierten JSON-Fragen gelingt allen
zusammen kein Treffer. Bei Strukturentwicklung schrumpft der
Vorteil durch Oja in vertrauten Fragen auf neun. Die Differenz
der beiden Effekte ist −53. Bei der neuen Formulierung sind es
+3 und +10, also eine Differenz von +7. Der Versuch mit nur einem
Start erlaubt keine allgemeine Rangfolge der Mechanismen.

Auch der Vergleich `fixed` mit `all` zeigt, was eine bloße Summe
verdecken kann. Bei vertrauten Fragen bleiben 277 Treffer erhalten,
88 gehen verloren und 97 kommen hinzu. Bei Umformulierungen sind
es 93 gemeinsame, 47 verlorene und 48 neue Treffer. Die
[Entscheidung am ersten abweichenden Token](dialog-assistant-signal.md)
und die [Rolle der kurzzeitigen Spur](dialog-assistant-traces.md)
werden getrennt untersucht.

## Ressourcen

| Lauf | Training s | CPU s | RAM KiB | GPU MiB | Export Bytes | Vier Prüfungen s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed` | 576,75 | 561,94 | 348.016 | 906 | 3.808.047 | 31,47 |
| `oja` | 668,09 | 663,08 | 348.568 | 842 | 3.808.047 | 52,11 |
| `structure` | 623,36 | 598,56 | 466.656 | 906 | 3.860.800 | 40,30 |
| `all` | 694,51 | 652,63 | 471.672 | 842 | 3.860.795 | 30,76 |

Prozessspeicher und abgetasteter GPU-Speicher beziehen sich auf das
Training. Die vier Prüfungen je Netz benötigten zusammen je 28,98
bis 51,49 CPU-Sekunden bei höchstens 308.348 KiB Prozessspeicher.
Die RTX 3060 arbeitete zeitweise parallel an anderen Versuchen.
Diese Zeiten sind keine isolierten Geschwindigkeitsvergleiche.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_joint.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~

[Auswertungsprogramm](tools/dialog_assistant_joint.py) · [Tests](tools/test_dialog_assistant_joint.py) · [Nächster Lernversuch](dialog-assistant-contrast-protocol.md)
