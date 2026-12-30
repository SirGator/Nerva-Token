# Hilft ein gemeinsamer Vorreiz vor dem ersten Namen?

**Ein einzelner neutraler Reiz hilft bei der Variante mit negativ
gekoppeltem langsamem Zustand.** Bei den gewöhnlichen Zellen mit
derselben Zeiteinteilung sinkt die Zahl vollständiger Namen. Das
Ergebnis hängt von der Zelldynamik ab. Es ist eine Erkundung mit
drei bereits verwendeten Startwerten 16530–16532.

[Churchland und Kollegen](https://pubmed.ncbi.nlm.nih.gov/20173745/)
untersuchten Veränderungen neuronaler Variabilität nach Reizbeginn.
Das motiviert eine Kontrolle mit einem gemeinsamen Anfangsreiz. Wir
messen hier den Vergleichserfolg des künstlichen Netzes. Ob seine
innere Variabilität sinkt, folgt daraus nicht.

## Derselbe Zeitpunkt für den ersten Buchstaben

Das Netz vergleicht zwei Namen aus je zwei Buchstaben, beispielsweise
`AB?AB` und `AB?BA`. In jeder Variante durchläuft es zunächst S stille
Takte, im Training gleich häufig 0, 1 und 2. Anschließend kommen
entweder L weitere stille Takte oder L Mal das neutrale Zeichen `|`
über einen vorhandenen Eingangsport. L beträgt 1 oder 4. Die erste
Namenszelle erhält ihren Reiz immer nach S+L Takten. Die Zeit D
zwischen erstem Namen und Fragezeichen bleibt beim Austausch
unverändert. Kein Reiz enthält die richtige Antwort.

Je Tabellenfeld zählt die linke Zahl die Namen, die **bei allen drei S
und D=0** bestehen. Die rechte Zahl fordert alle neun Kombinationen
von S und D aus 0, 1 und 2. Pro Bedingung sind zwölf vollständig
richtige Antworten inklusive Punkt erforderlich. Maximal 36 Namen.

| Training | 1 still | 1 Reiz | 4 still | 4 Reize |
|---|---:|---:|---:|---:|
| plain-learn | 0 / 0 | 0 / 0 | 10 / 0 | 14 / 0 |
| within-learn | 11 / 0 | 4 / 0 | 0 / 0 | 0 / 0 |
| within-negative | 3 / 0 | **18 / 5** | 7 / 1 | 7 / 0 |
| outer-learn | 9 / 0 | 2 / 0 | 0 / 0 | 3 / 0 |
| spread-more | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| spread-r10 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

`plain` übt D=0, `within` D=0,1,2 und `outer` D=0,2. `spread`
verteilt D=0,2,4,4,6,8. `learn` startet bei einem rekurrenten
Koeffizienten von −4. `negative` ergänzt den langsamen Zustand mit
Retention 0,95, Zuwachs 0,05 und Kopplung −0,75. `more` und `r10`
starten ohne langsamen Zustand bei −6 und −10.

Bei `within-negative` mit einem Reiz fällt das Ergebnis auf 0 / 0,
wenn man am fertig trainierten Netz den Reiz durch gleich lange
Stille ersetzt. Keines der 24 Verfahren löst einen Namen durchgehend
bei S=0,1,2 und D=0,1,2,4,8 oder bei allen sieben geprüften S bis 32
und D=0. Längere Vorreize stellen die Leistung nicht zuverlässig her.

## Aufwand und Kontrolle

72 Graphen mit je 54 Neuronen, 945 Synapsen, 2.448 Updates und je
117.504 Zielzeichen. Die Zusatzreize verändern die Eingabelänge.
Vergleiche bei gleichem L haben dieselbe physische Dauer. Training
1.081,50 CPU-s, Zwischenstände 13,85 CPU-s, Einfrieren 0,67 CPU-s,
Zeitraster 101,29 CPU-s, maximal 55.060 KiB RSS je Prozess.
Die Zeitprüfung berücksichtigt vorangestellte Zeichen auch bei der
Position des zweiten stillen Intervalls.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_preparation.py dialog-words/preparation.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_preparation.py'
~~~

[Programm](tools/dialog_word_preparation.py) · [Antworten und Aufwand](dialog-words/preparation.json.gz) · [Vorheriger Versuch zum Startzeitpunkt](dialog-words-delay-onset.md)
