# Welche Zellgruppen vermitteln die Zeitabhängigkeit?

Die [beiden Eingabezellen können verschiedene Reihenfolgen unterscheiden](dialog-words-order-spacing.md).
Das trainierte Netz scheitert oft, wenn beide Silben einen Takt später kommen.
Hier verfolgen wir die Ursache im laufenden Netz. Ein wichtiges Ergebnis
ist, dass **389 von 403 verlorenen Entscheidungen** wieder gelingen,
wenn man direkt nach der Reizfolge nur die Eingabezellen aus dem
erfolgreichen Zeitverlauf in den erfolglosen kopiert.

## Gleicher Inhalt bei gleicher Gesamtdauer

Betrachtet werden die 20 Netze mit später Übung, Starts 16768–16787
aus dem [Zeitversuch](dialog-words-rhythm.md). Wir vergleichen A
`lu ko ·` und B `· lu ko`. Das Zeichen `·` steht
für einen stillen Takt. Jeder Test erfordert bei gleichbleibender
Frage das richtige erste Ausgabezeichen sowohl bei passender Definition
als auch bei vertauschten Endsilben in der Definition.

Von 1.920 solchen Tests gelingen 405 unter A und 41 unter B.
Nur zwei davon gelingen bei beiden. Der Wechsel A → B kostet 403
Treffer und bringt 39 neue. Auf den 403 verlorenen Tests bekommt B
nun genau eine Zellgruppe von A. Jeweils dieselbe Gruppe wird sowohl
im passenden Fall als auch bei der vertauschten Definition ersetzt.

| Zeitpunkt | Nur Eingabe | Nur innere Zellen | Nur Ausgabe | Nur Restzustand |
|---|---:|---:|---:|---:|
| Unmittelbar nach den drei Takten | 389 | 0 | 0 | 0 |
| Nach dem Definitionssatz | 319 | 1 | 0 | 0 |
| Unmittelbar vor dem Namen in der Frage | 203 | 88 | 50 | 0 |

Die Spalten sind getrennte Versuche und können sich überlappen.
Die 389 Fälle verteilen sich auf sieben Starts. Später greifen auch
die anderen Zellgruppen in die Entscheidung ein. Ein erfolgloser
Einzeltransfer schließt ihren Beitrag im Verbund nicht aus.

## Reagiert die Ausgabe auf die Reihenfolge?

Nun bleibt der Takt bei A oder B fest und der Name wechselt. Bei wie
vielen ursprünglich gelösten Paaren folgt die Entscheidung in **allen
16 Kombinationen** der Herkunft der Eingabezellen?

| Zeitpunkt | A von 405 | B von 41 |
|---|---:|---:|
| Nach dem Namen | 397 | 40 |
| Nach dem Satz | 376 | 34 |
| Vor dem Namen in der Frage | 221 | 33 |

Die hohe zeitliche Empfindlichkeit kann somit gerade dort liegen,
wo der Graph die Reihenfolge nutzt. Das spricht dafür, gezielt die
Verschiebung desselben Inhalts bei Erhalt der Unterschiede zwischen
den Inhalten zu trainieren. Wie [beim vorigen Zelltransfer](dialog-words-transfer-cells.md)
wechseln auch voriger und gegebenenfalls langsamer Zustand der Zellen.
Zum Rest gehören unter anderem die Synapsenspuren. Die Mischzustände
sind diagnostische Eingriffe, ihre natürliche Erreichbarkeit bleibt
offen. Bei der normalen Generierung wird kein Zustand kopiert.

## Nachprüfung

4 Vergleiche × 3 Zeitpunkte × 1.920 Fälle × 16 Kombinationen ergeben
368.640 erste Entscheidungen. Beide unvermischten Endpunkte jedes
Vergleichs reproduzieren das erste Zeichen und den Abstand zwischen
den beiden Zielwerten der unabhängigen Zeitmessung. Laufzeit der
20 Prozesse zusammen 221,28 Sekunden, 218,08 CPU-s, maximal
121.500 KiB RSS pro Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_clock_transfer.py dialog-words/suffix-check.json.gz \
    dialog-words/rhythm.json.gz dialog-words/clock-transfer.json.gz
~~~

Bei einer neuen Messung die letzte Datei durch einen freien Pfad
ersetzen und `--root VERZEICHNIS --binary NEURAL_DIALOG --jobs 4`
ergänzen. Für die Masken zählen die Bits Eingabe, Kern, Ausgabe und
Rest mit den Werten 1, 2, 4 und 8. Bei zeitlichem Transfer setzt
jedes gesetzte Bit den Verlauf B ein. Die vier Einzelübernahmen von A
entsprechen somit 14, 13, 11 und 7 in der Zeile `recover`.
