# Eine kurze Pause nach Eingabereizen verbessert die Übertragung

Der [vorab gewählte Plan](dialog-words-serial-confirm-protocol.md)
mit Eingabepause besteht beide Vergleiche an 20 neuen Startwerten.
**192 von 200 unbekannten Dreiermengen** gelingen in jeder der sechs
Reihenfolgen, gegenüber 33 bei durchgehender Anregung. Alle 20
Startpaare verbessern sich. Die Fähigkeit bleibt auf die untersuchte
Wortform begrenzt.

## Erwerb und Erhalt kürzerer Antworten

Jedes Netz hat 46 Neuronen und 713 Synapsen. Pro Start bleiben
Anfangsgraph, 36.000 Aufgaben und ihre Reihenfolge gleich. Die
[Zeitpläne](dialog-words-serial-clock-protocol.md) verändern lediglich
Dauer und Abstände der Reize. Ein Ausgabeneuron liefert jeweils das
nächste Zeichen, das als neuer Reiz in denselben Graphen eingeht.
Wir verlangen den exakten Abschluss mit Punkt. Die Tabelle zählt
nur Mengen, bei denen alle sechs Antworten stimmen.

| Taktung | Takte je Lauf | 375 Updates | 750 | 1.125 | 1.500 | Starts mit mindestens 7 von 10 /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zwei Takte Reiz | 432.000 | 0 | 1 | 21 | 33 | 0 |
| Ein Takt Reiz | 216.000 | 61 | 82 | 130 | 135 | 14 |
| Eingabepause | 342.000 | 2 | 106 | 171 | **192** | **20** |
| Ausgabepause | 306.000 | 31 | 188 | 195 | 198 | 20 |
| Beide Pausen | 432.000 | 1 | 30 | 98 | 123 | 9 |

Gegenüber dem kurzen Reiz ohne Pause gewinnt die Eingabepause
57 Mengen. 14 Startpaare gewinnen, fünf bleiben gleich und eines
verliert. Das erfüllt auch das zweite Kriterium. Dieser Vergleich
kostet 126.000 zusätzliche interne Takte pro Netz. Gegenüber zwei
Takten Reiz spart der Plan 90.000 Takte. Das ist eine Zählung von
Zustandsübergängen, keine Messung des Energieverbrauchs.

| Taktung | Geübte Einzelzeichen /120 | Paare /600 | Dreier /1.200 | Neue Dreier /1.200 | Falsche Mitte durch letztes Zeichen /1.200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zwei Takte Reiz | 120 | 597 | 1.065 | 864 | 299 |
| Ein Takt Reiz | 0 | 64 | 1.072 | 1.067 | 0 |
| Eingabepause | **120** | **600** | **1.200** | **1.191** | **5** |
| Ausgabepause | 20 | 600 | 1.200 | 1.198 | 0 |
| Beide Pausen | 120 | 600 | 1.190 | 1.086 | 81 |

Die Ausgabepause allein erreicht die beste Dreierleistung, verliert
dabei aber 100 von 120 Einzelzeichen. Mit Eingabepause stimmen in
1.197 neuen Antworten die erste Stelle, in 1.195 die zweite und in
1.199 die dritte. Bei allen 1.200 folgt der Punkt an der richtigen
Stelle. Diese Fragen betreffen ausschließlich verschiedene Zeichen.
Die Antworten auf Übungsfragen und neue Folgen stammen jeweils aus
demselben letzten Netz.

## Warum der Erfolg noch keine allgemeine Kopierregel ist

Keine Wiederholung war im Training enthalten. In einer nachträglichen
Diagnose ersetzen wir jedes verschiedene Zeichen **nur zur Darstellung**
durch A, B, C und D in der Reihenfolge des ersten Auftretens. So zählen
wir etwa `FFE?` und `CCD?` zum Typ AAB.

| Ungeübte Form | Häufigstes Ergebnis mit Eingabepause | Häufigkeit | Exakt |
| --- | --- | ---: | ---: |
| AAB | AB. | 598/600 | 0 |
| ABA | AA. | 197/600 | 0 |
| ABB | AA. | 546/600 | 0 |
| AAA | AA. | 116/120 | 0 |
| ABCD | AADD. | 1.221/7.200 | 2 |

Bei ABCD haben 4.221 Ausgaben die passende Länge. Der Punkt allein
erklärt die Fehler also nicht. Bei einer reinen Ausgabepause sind es
nur 309 Ausgaben der passenden Länge, dafür wird 2.903-mal genau
die letzte Dreierfolge ausgegeben. Kein Lauf mit diesem Plan löst
eine Viererfolge. Der [Folgeversuch](dialog-words-serial-neighbors-protocol.md)
verändert den Vergleich ähnlicher Beispiele während des Lernens.

## Nachprüfung

100 getrennte Trainingsläufe in 20 gepaarten Startblöcken,
606,77 CPU-Sekunden Training, 31,56 für freie Ausgaben und 1,29
für Exporte. Höchstens 35.548 KiB pro Prozess. Vier Messungen je Netz
mit 612 Fragen ergeben 244.800 freie Antworten. Die Prüfroutine
rekonstruiert den Trainingsplan und prüft je Start die Identität
von Übungsdaten und Reihenfolge über die fünf Taktungen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_confirm.py \
  docs/benchmarks/dialog-words/serial-confirm.json.gz
~~~

[Antworten und Kurven](dialog-words/serial-confirm.json.gz) · [Auswertung](tools/dialog_word_serial_confirm.py) · [Kontrolltests](tools/test_dialog_word_serial_confirm.py) · [Pilot](dialog-words-serial-clock.md)
