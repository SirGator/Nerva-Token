# Neue Programmieraufgaben mit genauer Ausgabevorgabe

Der [bisherige Vergleich](dialog-programs.md) verwendete auch
Anweisungen wie „Eine Zeile genügt.“ Damit kann ein korrekter
Ausdruck in einem Codeblock an der strengen Formprüfung scheitern.
Im [Versuch zum Wortlaut](dialog-wording-protocol.md) kam der
Netzstand `crossed` nach 18 von 24 Epochen auf 90 von 160 strenge
Treffer, der letzte auf 80. Die 90 sind nachträglich ausgewählt.
Die neue Messung verwendet den Stand aus Epoche 18 in beiden
Bedingungen. Sein SHA-256 lautet
`228fd87b2dce90dd3d82097bdca879d570299b13407134df9168624a890403d8`.

## Vor der Auswertung

Die [Aufgaben](tools/dialog_instructions.py) und der Modellstand
sind vor dem ersten Lauf festgelegt. Die lokale
[Qwen3.8-27B-Referenz](assistant-reference.md) läuft in derselben
Q4_K_M-Fassung wie zuvor ohne optionales Nachdenken. Beide Modelle
nutzen die CPU, je Frage einen neuen Verlauf, deterministische
Ausgabe, maximal 32 eigene Ausgabetokens und dieselbe Anweisung
als UTF-8-Text. Die jeweiligen Dialograhmen und Zerlegungen sind
verschieden. Es gibt keine Beispiele oder Zusatzhinweise.

Pro Gruppe werden vier Texte je Operation geprüft. Die 160
Ausdrücke sind paarweise verschieden. Zu jeder Aufgabe gibt es eine
Fassung mit „Nur der Ausdruck, bitte.“ und eine mit „Nur der Ausdruck,
ohne Markdown und ohne Erklärung.“ Ansonsten stimmen die Fragen
jedes Paars vollständig überein. Alle 320 Eingabetexte unterscheiden
sich von den bisherigen Entwicklungsfragen.

| Gruppe | 32 Ausdrücke je Gruppe |
|---|---|
| `known` | Bekannte Namen, eine Ziffer, bereits geprüfte Zielausdrücke |
| `number` | Bekannte Namen mit zurückgehaltenen zweistelligen Zahlen in neuer Zuordnung |
| `short` | Neue Namen aus je zwei Buchstaben |
| `word` | Neue ausgeschriebene Namen |
| `joined` | Zusammengesetzte bekannte Namen mit Unterstrich |

Die anderen 128 Zielausdrücke erscheinen weder auf dem alten
Fünfgruppen-Panel noch auf den 256 zusätzlichen Fragen zu neuem
Wortlaut. Kein Zielausdruck und keine Frage ist Bestandteil der
Trainingsdaten beider Varianten. Die Namen können als Wort oder
Wortteil in anderen Texten vorkommen. Das ist eine neue Prüfung
auf demselben engen Gebiet. Es gibt je Operation nur vier neue
Satzschablonen, also keine 320 unabhängigen Kompetenznachweise.

## Entscheidung

Primär zählt die strenge Syntaxbaumwertung bei ausdrücklichem
Ausschluss von Markdown. Sekundär zählen die kurze Anweisung,
beide korrekt im Paar, unveränderte Ausgaben, Längengrenze,
ungültige Bytes und richtige Ausdrücke mit reiner Markdown-Hülle.
Wir berichten alle Gruppen. Eine Gleichheit oder ein Vorsprung
auf der kurzen Bedingung allein gilt nicht als Erreichen der Referenz.
Wir führen die generierten Programme nie aus. Eine allgemeine
Qualitätsaussage über Programmierassistenten setzt deutlich
breitere, unabhängige Aufgaben voraus. Spätere Modelle, die wir in
Kenntnis dieser Ergebnisse entwickeln, werden getrennt ausgewiesen.

~~~sh
tool=docs/benchmarks/tools/dialog_instructions.py
bin=target/release/examples/neural_dialog
"$bin" freeze "$WORDING/crossed-16463/snapshots/epoch-000018.nvs" /tmp/e18.nvt
python3 -B "$tool" /tmp/e18.json.gz --checkpoint /tmp/e18.nvt
python3 -B "$tool" /tmp/qwen.json.gz --root "$REFERENCE"
~~~
