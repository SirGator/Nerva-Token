# Welche vorhandene Zellregel hilft bei wechselnden Abständen?

Mit längeren und gemischten Pausen entsteht im besten der 48 Pläne
eine Leistung, die im [ersten Versuch](dialog-words-delay-training.md)
ausblieb. **15 von 36 neuen Namen** werden bei allen neun Abständen
von null bis acht Takten vollständig richtig behandelt, darunter
vier ungeübte Abstände. Bei zwölf Takten scheitert jeder dieser Namen.
Im [unabhängigen Vergleich](dialog-words-delay-check.md) sinkt der Anteil.

## Auswahl an den drei Entwicklungsstarts

Alle 144 Graphen nutzen dieselben Eingaben, Reihenfolge und Ziele
je Start 16530–16532. Die Tabelle zählt Namen mit jeweils zwölf frei
erzeugten richtigen Antworten über alle Dauern der Spalte, einschließlich
Punkt. Die ersten vier Spalten prüfen null bis zwei Zusatztakte.
Die letzte Spalte verlangt null bis acht. Pro Feld sind 36 möglich.

| Zelle | plain 0–2 | outer 0–2 | within 0–2 | spread 0–2 | spread 0–8 |
|---|---:|---:|---:|---:|---:|
| learn | 1 | 13 | 2 | 0 | 0 |
| memory | 0 | 0 | 0 | 0 | 0 |
| bias | 0 | 0 | 0 | 0 | 0 |
| both | 0 | 0 | 0 | 0 | 0 |
| mild | 0 | 0 | 0 | 0 | 0 |
| more | 0 | 11 | 3 | 24 | 15 |
| language | 0 | 0 | 0 | 0 | 0 |
| negative | 2 | 18 | 19 | 1 | 0 |
| positive | 3 | 1 | 4 | 1 | 0 |
| after | 0 | 0 | 0 | 0 | 0 |
| trace | 0 | 0 | 0 | 0 | 0 |
| sustain | 0 | 0 | 0 | 0 | 0 |

Die [Trainingspläne](dialog-words-delay-training.md) enthalten bei
`plain` keine Pause, bei `outer` 0 oder 2, bei `within` 0, 1 oder 2 und
bei `spread` 0, 2, 4, 4, 6 oder 8 Takte vor dem Fragezeichen. Die
Zeitkosten unterscheiden sich zwischen diesen Spalten. Je Plan
reproduziert `learn` den früheren Endstand samt aller Antworten.

Die [Zellregel](../neural-dialog.md#zustandsabhängige-aktualisierung)
aktualisiert mit dem Anteil $\sigma(rx+az+c)$. Alle Zellen teilen
die drei trainierbaren Koeffizienten. Ihr Start ist bei `learn`
$(-4,8,-0{,}5)$, bei `more` $(-6,8,-0{,}5)$ und bei `mild`
$(-1,8,-0{,}5)$. Unter `language` gilt $(-1,4,-0{,}5)$.
`memory` belässt den Gedächtnisfaktor der Eingabezellen bei 0,3,
`bias` den Bias bei null und `both` beide Werte beim jeweiligen
Ausgangswert. `sustain` kombiniert `more` mit `bias`.

`negative` und `positive` ergänzen den bestehenden zweiten Zustand
mit Retention 0,95, Eingangsgewinn 0,05 und einer anfänglichen
Kopplung von −0,75 bzw. +0,75. `after` und `trace` kombinieren sie
in derselben Reihenfolge mit `both`. Die Startwerte sind keine nach
dem Training festgehaltenen Eigenschaften. Die 15 Erfolge unter
`spread-more` verteilen sich auf 3, 7 und 5. Wir haben diesen Plan
nach Einsicht in die Ergebnisse ausgewählt.

## Aufwand

Training 1.500,97 CPU-s, Prüfungen 23,32 CPU-s, Einfrieren 1,33 CPU-s,
1.161.216 zusätzliche freie Antworten in 199,11 CPU-s. Höchster RSS
49.068 KiB je Prozess. 54 Neuronen, 945 Synapsen, 2.448 Updates und
117.504 Zielzeichen je Graph.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_parameters.py dialog-words/delay-parameters.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_parameters.py'
~~~

[Programm](tools/dialog_word_delay_parameters.py) · [Daten](dialog-words/delay-parameters.json.gz)
