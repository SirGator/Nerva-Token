# Neue Wortpartner allein reichen selten für eine vollständige Antwort

**Mit wechselnden Partnern erzeugt das Netz drei der 192 neuen
zusammengesetzten Zielwörter korrekt.** Mit festem Partner gelingt
kein Treffer. Das [vorab gesetzte Ziel](dialog-assistant-name-learning-protocol.md)
lag bei mindestens 48 richtigen Antworten und einem Vorteil von 32.
Die überwiegende Schwierigkeit nach einem richtigen ersten Teil
ist weiterhin das zu frühe Ende.

## Was wird geschrieben?

Beide Netze beginnen mit denselben direkten Ein- und Ausgabeports
und erhalten 12.544 gemeinsame und 3.072 zusätzliche Aufgaben pro
Epoche. In den zusätzlichen Beispielen haben alle Wortteile dieselbe
Eingabe- und Zielhäufigkeit. In `single` folgt auf denselben Anfang
immer derselbe Partner, in `varied` stehen acht verschiedene Partner
zur Verfügung. Kein Netz übt die [geprüften Kombinationen](dialog-assistant-name-parts.md).
Jede Tabellenzeile umfasst 96 Aufträge zur Wortwahl und 96 zum
früheren oder jetzigen Namen.

| Situation | Richtiger Anfang `single` | Vollständig `single` | Richtiger Anfang `varied` | Vollständig `varied` |
|---|---:|---:|---:|---:|
| Zwei kurze Wörter | 136 | 135 | 135 | 135 |
| Nur gesuchtes Wort zweiteilig | 78 | 0 | 84 | 3 |
| Nur Ablenker zweiteilig | 108 | 93 | 113 | 96 |
| Beide Wörter zweiteilig | 72 | 4 | 73 | 9 |

Bei nur einem verlängerten Ziel folgen auf 78 korrekte Anfänge in
`single` 70 Endsignale und acht falsche Fortsetzungen. In `varied`
sind es bei 84 Anfängen 72 Endsignale, neun falsche Fortsetzungen
und drei vollständige Treffer. Alle drei betreffen die Wortwahl.
Wenn beide Wörter zweiteilig sind, endet `varied` nach einem
richtigen Anfang nur noch 18-mal sofort, schreibt aber 46-mal
einen falschen zweiten Teil. Auch das zweite Ziel von 48 vollständigen
Antworten mit 32 zusätzlichen Treffern ist verfehlt.

## Gemeinsame Kontrollaufgaben

| Training | Paar / 768 | Umformulierung / 768 | Alle acht / 192 | Neue Kunstwörter / 288 | Text / 64 | Frühere Prüfung / 60 |
|---|---:|---:|---:|---:|---:|---:|
| [`single`](dialog-assistant/partners-single-17034.json.gz) | 403 | 168 | 1 | 50 | 0 | 3 |
| [`varied`](dialog-assistant/partners-varied-17034.json.gz) | 409 | 158 | 1 | 49 | 0 | 2 |

Die Auswertung verwendet Startwert 17034 und den jeweiligen Endstand
nach 5.856 Updates mit 10.891.008 Übergängen und 1.593.000 Zieltoken.
Beide Graphen enden mit 1.508 Neuronen und 59.146 Synapsen.
Eine eigenständige Bestätigung oder ein breiter Sprachtransfer lässt
sich aus diesen zwei Läufen nicht ableiten.

## Ressourcen

| Lauf | Training s | CPU s | RAM KiB | GPU MiB | Vier Zwischenprüfungen s | Zusammensetzungen s |
|---|---:|---:|---:|---:|---:|---:|
| `single` | 791,14 | 679,93 | 420.016 | 810 | 32,66 | 1,97 |
| `varied` | 785,20 | 754,35 | 440.220 | 842 | 35,16 | 1,86 |

Die Speicherspalten beziehen sich auf das Training. Die
GPU-Speichernutzung ist abgetastet. Alle Auswertungen zusammen
brauchten 66,50 CPU-Sekunden bei höchstens 307.828 KiB je Prozess.
Andere Versuche liefen zeitweise parallel.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_name_learning.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~

[Auswertung](tools/dialog_assistant_name_learning.py) · [Tests](tools/test_dialog_assistant_name_learning.py) · [Versuch zur Zeiteinteilung](dialog-assistant-timing-protocol.md)
