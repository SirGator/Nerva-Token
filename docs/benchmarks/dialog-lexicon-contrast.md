# Eine gemeinsame Bewertung zweier Antwortanfänge löst das Namensproblem nicht

**0 von 256 neuen Paaren** bei allen sieben Lernplänen, auch nach
6 und 12 Epochen. Nicht ein Paar beginnt in beiden Richtungen mit
den beiden richtigen Buchstaben. Der [vorab gewählte Vergleich](dialog-lexicon-contrast-protocol.md)
aus `53ae161` verfehlt beide geforderten Zugewinne von 13 Paaren.
Die übrigen 160 Aufgaben verlieren bei `first` gegenüber `plain` vier
Punkte und liegen damit innerhalb der Toleranz von acht.

## Woran scheitert die Ausgabe?

Ein Paar verlangt z. B. dieselbe Rechenoperation mit `du` und `ud`.
Das Netz sieht bei der Prüfung jeweils nur die einzelne Frage. Die
Spalte „Name“ zählt ein korrektes Präfix nach 18 Epochen, auch wenn
danach die Operation oder das Ausgabeformat misslingt. Ein ganzer
Ausdruck muss die Prüfung von Syntax, Variablenname, Operation und
Zahl bestehen. Die Trainingspaare verwenden 5.376 bekannte Fragen.
„Weitere“ sind die 160 gemeinsamen Entwicklungsfragen.

| Plan | Neu /512 nach 6 | Nach 12 | Nach 18 | Name /512 | Bekannte Paare /2.688 | Weitere /160 |
|---|---:|---:|---:|---:|---:|---:|
| plain | 7 | 18 | 29 | 31 | 7 | 73 |
| first | 2 | 1 | 0 | 1 | 3 | 69 |
| unrelated | 17 | 11 | 25 | 28 | 25 | 79 |
| both | 3 | 6 | 9 | 10 | 4 | 71 |
| strong | 0 | 0 | 4 | 4 | 2 | 56 |
| sharp | 0 | 1 | 0 | 0 | 1 | 75 |
| coupled | 4 | 14 | 25 | 28 | 11 | 73 |

Bei `first` sind 465 der 512 Antworten syntaktisch lesbar, 456 haben
die passende Operation und 457 die passende Zahl. Nur eine beginnt
mit dem richtigen Namen, kein vollständiger Ausdruck stimmt. Schon
auf dem Trainingsfeld gelingen 145 von 5.376 einzelnen Ausdrücken mit
beiden Richtungen in nur drei Fällen. Die schlechte Leistung auf
neuen Namen lässt sich hier also nicht isoliert der Übertragung
zuschreiben. Die [Platzierung des Namens](dialog-identifier-distance.md)
ist in diesen Versuchen ein wichtiges Unterscheidungsmerkmal.

## Kontrolle und Kosten

Ein Entwicklungsstart 16464, 514 direkt zugeordnete Eingabe- und
Ausgabezellen, zwei Takte je Token. `first` vergleicht die Zuordnung
der ersten Ziel-ID zu zwei entgegengesetzten Anfragen, `unrelated`
paart andere Namen im selben Batch. Beide verwenden Gewicht 4 und
Temperatur 1. `plain` verwendet nur das ursprüngliche Trainingsziel.
Die Vorverarbeitung gleicht alle Texte je Doppelepoche mit der
Spiegelaufgabe ab. Pro Update erscheinen acht allgemeine Beispiele
je zweimal und acht Namenspaare. Jedes doppelte Beispiel erhält
keinen Zusatzverlust. Über alle neun Doppelepochen kontrolliert die
Auswertung die Zahl der ungleichen **Token-IDs** und die tatsächlich
abgerechnete Verlustmasse. Für den Vergleich der Lernziele sind rohe
Verlustwerte wegen unterschiedlicher Gewichtung ungeeignet.

Alle Varianten enden nach 6.048 Updates, 7.802.658 Übergängen und
1.314.774 Zielereignissen pro Graph bei 1.220 Neuronen und 47.620
Synapsen. Auf der RTX 3060 zusammen 3.694,35 s Laufzeit der sieben
Trainingsprozesse, 3.587,13 CPU-s, höchster RSS 397.948 KiB, größte
gemessene GPU-Belegung eines Prozesses 426 MiB. Die 28 Prüfprozesse
benötigen 384,45 s und 375,58 CPU-s, maximal 299.944 KiB RSS. Zeiten
zum gesonderten Einfrieren der Zwischenstände sind nicht enthalten.
GPU-Speicher ist stichprobenartig gemessen.

~~~sh
cd docs/benchmarks
for f in dialog-lexicon/contrast-*-16464.json.gz
do
    python3 -B tools/dialog_identifier_contrast.py "$f"
done
python3 -B -m unittest discover -s tools -p 'test_dialog_identifier_contrast.py'
~~~

[Programm](tools/dialog_identifier_contrast.py) · [Daten](dialog-lexicon/)
