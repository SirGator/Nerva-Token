# Wirkt der zuletzt geschriebene Buchstabe auf den nächsten?

**Ja, bei diesen vier Netzen trägt auch der Inhalt des Zeichens zur
nächsten Entscheidung bei.** Beim dritten Buchstaben des zweiten
Wortes gibt es nach korrektem Anfang 13.794 Treffer. Ersetze ich den
zweiten Buchstaben durch gleich lange Stille, bleiben 8.257 Treffer.
Die Zahl der neuronalen Schritte bleibt dabei gleich.

Diese nachträgliche Diagnose gilt für die vier eingefrorenen
`feedback`-Netze aus dem [Zeitvergleich](dialog-words-serial-tempo.md).
Alle Entscheidungen verwenden dieselben elf Ausgabeneuronen.

## Eingriff in die laufende Antwort

Nach `ABC|DEF1` folgen zwei Takte ohne äußeren Reiz. Zur Prüfung
des zweiten Buchstabens speisen wir `A` und zwei Leertakte ein.
Für den dritten Buchstaben folgt nach dem korrekten `A` noch
`B` mit zwei Leertakten. Geändert wird nur das jeweils letzte
eingespeiste Zeichen. Die Messung erfolgt in allen Varianten nach
genau 13 beziehungsweise 16 Takten, ohne einen Zustandsreset.

| Gewähltes Wort | Prüfposition | Korrekte Vorgabe / 14.160 | Stille / 14.160 | Vorgabe bei ungleichen Buchstaben / 12.000 | Buchstabe des anderen Wortes / 12.000 |
|---|---:|---:|---:|---:|---:|
| Erstes | 2 | 8.852 | 5.295 | 7.701 | 4.215 |
| Erstes | 3 | 11.629 | 5.337 | 9.932 | 3.735 |
| Zweites | 2 | 9.494 | 6.187 | 8.026 | 5.203 |
| Zweites | 3 | 13.794 | 8.257 | 11.682 | 5.966 |

Für den Tausch vergleichen wir nur Fälle, in denen sich die
entsprechenden Zeichen der Wörter unterscheiden. Bei identischen
Zeichen stimmen Gewinner, Rang und Abstand des Ziels jedes Mal
exakt überein. Das andere Wort liefert einen echten Buchstaben in
identischer Dauer und Stärke. Auch dabei gehen viele Treffer verloren.

## Wie oft erreicht das Netz die Stelle selbst?

Die obigen Werte verwenden richtige Antwortanfänge. In der freien
Generierung gibt es oft schon früher Fehler. Deshalb wiederholen
wir die Auswertung nur für den jeweils frei erreichten richtigen
Anfang. Auf diesen Fällen reproduziert die unveränderte Zeitfolge
alle frei gemessenen nächsten Entscheidungen.

| Gewähltes Wort | Prüfposition | Korrekt begonnen | Nächstes Zeichen richtig | Durch Stille verloren | Durch Stille gewonnen | Mit Stille richtig |
|---|---:|---:|---:|---:|---:|---:|
| Erstes | 2 | 8.370 | 4.781 | 2.450 | 132 | 2.463 |
| Erstes | 3 | 4.781 | 3.901 | 2.523 | 19 | 1.397 |
| Zweites | 2 | 6.047 | 3.991 | 2.075 | 328 | 2.244 |
| Zweites | 3 | 3.991 | 3.840 | 1.854 | 4 | 1.990 |

Beim zweiten Wort gelingen also 3.840 von 3.991 dritten Buchstaben
nach einem frei erzeugten richtigen Anfang. Die größere Hürde ist hier
schon der erste Buchstabe mit 6.047 von 14.160. Beim ersten Wort gehen
zwischen Anfang und zweiter Stelle 3.589 der bis dahin korrekten
Antworten verloren. Diese Unterschiede legen getrennte Prüfungen
von Auftragswahl und Reihenfolge nahe. Der Eingriff lokalisiert
weder eine bestimmte Nervenzelle noch die Speicherung der Reihenfolge
in einer bestimmten Synapse.

## Nachprüfung

Die 169.920 Auswertungen auf der CPU benötigten zusammen 69,06
Sekunden Laufzeit und 24,70 CPU-Sekunden. Der größte Einzelprozess
benötigte 45.688 KiB. Das [Archiv](dialog-words/serial-feedback.json.gz)
enthält für jeden Versuch Gewinner, Zielrang und Abstand zur Spitze.
Die [Prüfung](tools/dialog_word_serial_feedback.py) rekonstruiert
die Eingriffe, prüft die Fingerabdrücke und vergleicht die passenden
Entscheidungen mit der früheren freien Ausgabe.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_feedback.py \
  docs/benchmarks/dialog-words/serial-feedback.json.gz
~~~

Bei einer erneuten Messung mit den ursprünglichen Netzdateien
ein neues Zielarchiv und zusätzlich `--root tempo --binary target/release/examples/neural_dialog`
angeben.
