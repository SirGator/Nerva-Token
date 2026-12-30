# Mehr Zeit für die Rückwirkung erzeugter Tokens

Der [vorab gewählte Vergleich](dialog-assistant-timing-protocol.md)
mit einem Leertakt nach jedem Antworttoken verfehlt das Ziel.
**Bei den drei mehrteiligen Aufgaben gelingen 124 statt 122 von
288 Antworten.** Der geforderte Gewinn betrug 36. Gegenüber
zusätzlicher Zeit vor der ersten Antwort sind es 21 zusätzliche
Treffer, drei unter der zweiten Grenze.

Die zweite zeitliche Variante `feedback2` erreicht den geforderten
Gewinn von 36 genau. Dabei geht der größte Teil auf JSON zurück.
Bei umformulierten Fragen verliert derselbe Graph insgesamt 24
Treffer. Alle Werte beruhen auf einem Anfangsgraphen je Plan.
Die zweite Variante ist ein weiterer Messpunkt. Für ihren möglichen
Vorteil braucht es eine unabhängige Wiederholung.

## Vollständige freie Antworten

| Taktung | JSON /96 | Einfacher Ausdruck /96 | Zusammengesetzter Name /96 | Zusammen /288 | Andere fünf Gebiete /480 |
|---|---:|---:|---:|---:|---:|
| `all` | 20 | 94 | 8 | 122 | 252 |
| `feedback1` | 31 | 84 | 9 | 124 | 252 |
| `feedback2` | 55 | 87 | 16 | 158 | 259 |
| `prepare3` | 2 | 92 | 9 | 103 | 241 |

`all` ist der [frühere gemeinsame Lauf](dialog-assistant-joint.md).
Alle Graphen erhalten zwei Takte Reiz pro Token. `feedback1` und
`feedback2` rechnen nach jedem erzeugten Token einen beziehungsweise
zwei Takte ohne äußeres Signal weiter. `prepare3` fügt stattdessen
drei Takte zwischen dem Antwortmarker und der ersten Wahl ein.
Dieselbe Einstellung gilt im Training und bei der Auswertung.

| Taktung | Geübt /832 | Neue Kombination /768 | Neu formuliert /768 | Beide Fassungen /768 | Alle acht /192 | Neue Namen /288 | Text /64 | Frühere Prüfung /60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all` | 410 | 374 | 141 | 94 | 1 | 40 | 0 | 2 |
| `feedback1` | 435 | 376 | 134 | 97 | 1 | 45 | 0 | 2 |
| `feedback2` | 463 | 417 | 117 | 88 | 0 | 48 | 0 | 1 |
| `prepare3` | 370 | 344 | 162 | 120 | 0 | 40 | 0 | 0 |

Jede Achtergruppe verlangt vier korrekte Antworten auf denselben Inhalt
in beiden Satzmustern. Bei den neuen Namen gelingt keinem Plan eine
der 72 Vierergruppen. Das [gemeinsame Qualitätsziel](dialog-assistant-transfer-protocol.md)
bleibt verfehlt.

Wie stark sich Antworten ändern, wird an den **gemeinsamen Treffern**
sichtbar. `feedback2` behält 287 der 374 Treffer von `all`, verliert
87 und gewinnt 130 neue hinzu. Bei Umformulierungen behält es 49
der 141, verliert 92 und gewinnt 68. `prepare3` trifft die meisten
Umformulierungen. Bei den natürlichen Textfragen erreicht es
63-mal die Längengrenze und setzt nur einmal das Endsignal.

## Reagiert der Graph rechtzeitig auf seine eigene Ausgabe?

Wir wiederholen die [Verzweigung nach dem ersten Zeichen](dialog-assistant-feedback.md)
mit zwei möglichen ersten Tokens auf demselben eingefrorenen Netz.
Die 556 Fragen wurden vorab aufgrund der verschiedenen ersten
Zielzeichen ausgewählt. Die Tabelle zeigt, wie oft bis zur zweiten
Entscheidung ein Ausgabewert oder der Gewinner von der Wahl des
ersten Tokens abhängt.

| Taktung | Takte zwischen den Wahlen | Werte geändert /556 | Gewinner geändert /556 |
|---|---:|---:|---:|
| `all` | 2 | 0 | 0 |
| `feedback1` | 3 | 556 | 12 |
| `feedback2` | 4 | 556 | 29 |
| `prepare3` | 2 | 0 | 0 |

Bis einschließlich Takt zwei gibt es in keinem Graphen einen
Unterschied der Ausgabewerte. Ein messbares Signal ab Takt drei
ändert selten sofort den Gewinner. Bei JSON ist die zweite Wahl
für beide Formen gleich. Der [Vergleich an der dritten Stelle](dialog-assistant-json-signal.md)
ist dafür aussagekräftiger.

## Was geschieht beim Lesen?

Auf den [64 deutschen Textfragen](dialog-assistant-reading-steps.md)
prüfen wir auch die Fortsetzung mit vorgegebenem korrektem Anfang.
Die unberührte Testmenge von [GermanQuAD](https://huggingface.co/datasets/deepset/germanquad)
wird weiterhin nicht verwendet.

| Taktung | Erstes Token /64 | Weitere Inhalte /485 | Ende /64 | Weitere Jahresziffern /27 |
|---|---:|---:|---:|---:|
| `all` | 14 | 27 | 20 | 0 |
| `feedback1` | 10 | 41 | 14 | 2 |
| `feedback2` | 14 | 47 | 30 | 0 |
| `prepare3` | 8 | 46 | 15 | 2 |

Auch auf den 256 geübten Texten gelingt keinem der vier Graphen eine
vollständige Antwort in allen Schritten. Die geänderte Taktung
reicht für die hier geübten Sprachaufgaben insgesamt noch nicht.

## Aufwand und Reproduktion

Jeder Plan umfasst 4.704 Updates mit denselben 301.056 Übungen,
1.396.392 Zielen und 642 direkten Portpaaren. Nach der Entwicklung
besitzen die Graphen 1.508 Zellen und 59.146 Synapsen. Die Werte für
die GPU sind beobachtete Prozessspitzen auf einem gemeinsam genutzten
Rechner. Die Zeitwerte bezeichnen einzelne Durchläufe und erlauben
keinen verlässlichen Geschwindigkeitsvergleich.

| Taktung | Neuronale Takte | Training s | Max. RSS KiB | GPU MiB | Freie Prüfung s |
|---|---:|---:|---:|---:|---:|
| `all` | 18.556.416 | 694,51 | 471.672 | 842 | 30,76 |
| `feedback1` | 19.651.752 | 741,58 | 475.688 | 938 | 30,87 |
| `feedback2` | 20.747.088 | 667,08 | 460.852 | 714 | 31,72 |
| `prepare3` | 19.459.584 | 692,70 | 492.188 | 938 | 31,04 |

Für die drei zusätzlichen Diagnosepaare brauchten die Verzweigungen
45,44 Sekunden und die Textschritte 98,20 Sekunden in Summe.
Die größte beobachtete Prozessgröße lag bei 308.120 KiB.
Das [Trainingsprotokoll](dialog-assistant-timing-protocol.md)
beschreibt die Wiederholung. Für die Kontrolle der archivierten
Antworten wird nur der dort angegebene deutsche Trainingsbestand
benötigt.

~~~sh
tools=docs/benchmarks/tools
dir=docs/benchmarks/dialog-assistant
python3 -B "$tools/dialog_assistant_timing.py" "$dir" --data "$GERMANQUAD"
python3 -B "$tools/dialog_assistant_timing_paths.py" "$dir" --data "$GERMANQUAD"
~~~

Der [zweite Prüfer](tools/dialog_assistant_timing_paths.py) gleicht
die freien Antworten mit dem ersten Schritt auf CPU und mit den
identischen Anfängen der erzwungenen Verläufe ab. Für neue Aufnahmen
mit demselben Programm sind `--root LAUFORDNER --binary PROGRAMM`
und die jeweiligen Modelle erforderlich.
