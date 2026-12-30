# Die bisherige Regel behalten und eine neue übernehmen

**1.271 von 1.440 Gruppen bestehen alle 22 Verläufe.**
18 von 20 Netzen erreichen mindestens 54 der 72 Gruppen.
Damit ist das Hauptziel für die direkte neuronale Architektur
auf dieser synthetischen Aufgabe erreicht. Beim Übertragen auf
wechselnde Buchstaben und beim Vergleich der Rückkopplung
werden die [vorher festgelegten Ziele](dialog-words-rule-check-protocol.md)
aus `5670e41` verfehlt.

## Gemeinsame Prüfung

Die erste Ziffer legt fest, welche Position gilt. Eine weitere Ziffer
kann sie bestätigen oder ersetzen. Ein Netz muss z. B. nach `21`
den ersten und nach `12` den zweiten Buchstaben desselben Paares
erzeugen. Die neutralen Zwischenfragen enthalten je zwei gleiche
Buchstaben, sodass die richtige Antwort auf sie unabhängig von der
Regel ist. Das Netz verarbeitet seine selbst erzeugten Zeichen ohne
Neustart. Geprüft werden für jedes neue Paar und jede der sechs
Vorgeschichten alle folgenden Varianten zusammen.

* 2 mögliche Anfangsanweisungen, jeweils 15 Zwischenfragen
* 4 mögliche Folgen von zwei Anweisungen mit 3 Zwischenfragen
  vor der zweiten, danach jeweils 0, 1, 3, 7 oder 15 Zwischenfragen

Ein einziger Fehler im gesamten Verlauf einschließlich der Punkte
genügt zum Durchfallen der Gruppe. Die zwölf geordneten Testpaare
jedes Starts entsprechen sechs ungerichteten Paaren, die in keiner
Richtung trainiert wurden. Mit zwei Durchgängen und vier Rückwegen
pro Eingang gelingen an den Starts 16948 bis 16967 in dieser
Reihenfolge folgende Anzahlen von je 72.

~~~text
72 70  4 69 70 60 72 67 65 60
70 71 64 53 72 67 71 71 69 54
~~~

Die Spannweite von 4 bis 72 bleibt relevant. Die 1.440 Gruppen
sind keine unabhängigen Trainingsläufe.

## Ergebnisse auf denselben Aufgaben

| Übung | Gruppen /1.440 | Starts mit ≥54/72 | Eine Regel /2.880 | Drei Regeln /720 | CPU-s Training |
|---|---:|---:|---:|---:|---:|
| Ein Durchgang | 713 | 9 | 1.610 | 313 | 356,29 |
| **Zwei Durchgänge** | **1.271** | **18** | **2.364** | **567** | **714,15** |
| Zwei ohne Rückwege zu den Eingängen | 836 | 11 | 1.797 | 585 | 711,40 |
| Zwei mit fester Struktur ohne Oja | 1.189 | 17 | 2.129 | 585 | 497,52 |
| Zwei ohne kurzfristiges Schreiben | 1.175 | 17 | 2.410 | 588 | 709,24 |
| Drei Durchgänge | 1.276 | 18 | 2.314 | 613 | 1.066,16 |

Die letzten beiden Leistungsmaße verlangen bei wechselnden ungleichen
Buchstaben entweder beide vollständigen 16-Fragen-Verläufe oder
alle acht vollständigen Neun-Fragen-Verläufe mit drei Anweisungen.

| Vorab bestimmter Vergleich | Messung | Ergebnis |
|---|---|---|
| Hauptziel ≥1.080 Gruppen und ≥14 zuverlässige Starts | 1.271 und 18 | Erfüllt |
| Übertragung ≥2.304 und ≥576 | 2.364 und 567 | Verfehlt |
| Wiederholung ≥216 mehr und ≥14 Gewinne | +558 und 15 | Erfüllt |
| Rückkopplung ≥144 mehr und ≥14 Gewinne | +435 und 12 | Verfehlt |

Die zusätzliche Übung verschiebt auch die Phasengrenzen. Sie kostet
ungefähr die doppelte Trainingszeit. Die Rückkopplung verwendet
44 der 384 ursprünglich internen Kontakte. Die mittlere Verbesserung
hängt stark von den Starts ab. Bei drei Anweisungen schneidet
das Modell ohne Rückwege etwas besser ab. Auch der Verzicht auf
kurzfristiges Schreiben verschlechtert die Resultate nicht einheitlich.
Eine Notwendigkeit dieses Schreibens ist hier nicht gezeigt.

## Umfang und Reproduktion

120 Graphen. Ein Durchgang umfasst 2.160 Updates zu 24 Aufgaben,
267.084 Übergänge und 103.680 Zielzeichen. Die folgenden Durchgänge
mischen dieselben Trainingsblöcke erneut. Anfangs 54 Neuronen und
945 Synapsen, bei Wachstum zuletzt 86 Neuronen und 1.238 bis
1.323 Kanten. Training zusammen 4.054,76 CPU-s, Einfrieren und
Einzelmessungen 8,07 CPU-s, durchgehende Antwortfolgen 475,31 CPU-s.
Höchster Prozess-RSS 126.188 KiB. Die Kosten umfassen keine
erstmalige Kompilierung oder nachträgliche Auswertung.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_rule_check.py dialog-words/rule-check.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_rule_check.py'
~~~

[Programm](tools/dialog_word_rule_check.py) ·
[Messungen](dialog-words/rule-check.json.gz) ·
[Auswahl im Pilotversuch](dialog-words-rule-spacing.md) ·
[Diagnose einzelner Zellgruppen](dialog-words-rule-order.md).
Für neue Trainingsläufe eine neue Archivdatei als Ziel und
`--train NEUER_ORDNER --binary PFAD_ZU_neural_dialog --jobs 4` wählen.
