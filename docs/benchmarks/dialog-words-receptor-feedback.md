# Rückwege zu den Namenszellen bei veränderlichem Beginn

**Ein Rückweg pro Eingabezelle verbessert im aussichtsreichsten
Versuchsaufbau den Vergleich von 5 auf 13 vollständige Namen aus 36.**
Wenn man anschließend gleich viele Verbindungen innerhalb des Kerns
sperrt, sinkt der Wert genauso stark wie beim Sperren der Rückwege.
Es gibt bisher keinen Beleg für eine besondere Notwendigkeit dieser
Verbindungen während der Inferenz.

## Auswahl aus 225 Graphen

Drei Startwerte 16530–16532, 54 Neuronen, 945 Kontakte. Bei `f`
Rückwegen pro Eingang entfallen `11f` der 384 internen
Verbindungen. Alle übrigen Projektionen bleiben beim Start gleich.
Die Ausgangszellen wirken bereits in der Kontrolle auf den Kern.
Der [technische Pfad](../neural-dialog.md) verwendet gewöhnliche
Synapsen. [Messungen zu Rückprojektionen im visuellen System](https://elifesciences.org/articles/70469)
dienen als Vorbild für die Fragestellung.

Drei Zellkonfigurationen, ohne Vorlauf oder mit den vier
[Vorreizen und Zeitkontrollen](dialog-words-preparation.md).
Die beiden eintaktigen Varianten wurden den zunächst gerechneten
135 Graphen aufgrund des Vorversuchs hinzugefügt. Die Trainingsdaten
und ihre Reihenfolge bleiben innerhalb jeder Zeile gleich.
Ein Name muss auf alle zwölf Prüfungen bei sämtlichen neun
Kombinationen von Start S und innerer Pause D aus 0, 1 und 2 richtig
antworten. Die Werte zählen Namen aus drei Graphen, maximal 36.

| Zellkonfiguration und Vorlauf | f=0 | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| within-negative, kein Vorlauf | 3 | 0 | 0 | 0 | 1 |
| within-negative, 1 still | 0 | 0 | 0 | 0 | 1 |
| within-negative, 1 Reiz | 5 | **13** | 3 | 11 | 7 |
| within-negative, 4 still | 1 | 0 | 1 | 0 | 2 |
| within-negative, 4 Reize | 0 | 2 | 2 | 3 | 0 |
| within-learn, kein Vorlauf | 1 | 0 | 0 | 0 | 0 |
| within-learn, 1 Reiz | 0 | 1 | 0 | 0 | 0 |

Alle übrigen Zeilen sind null, auch für `spread-r10`. Ohne
Rückwege und mit einem Vorreiz stammen alle fünf Erfolge von einem
Start. Mit einem Rückweg ergeben sich 4, 4 und 5. Von diesen 13
bleiben bei Ausdehnung auf alle sieben Startzeiten bis 32 vier
Namen, alle aus dem dritten Start. Beim Ersetzen des neutralen
Zeichens durch Stille am fertigen Netz bestehen zwei Namen über
die neun Kombinationen.

## Akute Eingriffe

`within-negative` mit einem Vorreiz. Verglichen werden dieselben
eingefrorenen Netze nach Abschalten aller Rückwege oder ebenso vieler
innerer Synapsen mit festem Auswahlstart 17. Die Klammer zählt, wie
viele bereits vorher erfolgreiche Namen dabei erhalten bleiben.

| f | Intakt | Rückwege aus | Kontakte im Kern aus |
|---|---:|---:|---:|
| 1 | 13 | 6 (3) | 6 (4) |
| 4 | 3 | 0 (0) | 3 (1) |
| 8 | 11 | 0 (0) | 0 (0) |
| 16 | 7 | 0 (0) | 0 (0) |

Diese Kontrolle gleicht die Anzahl an. Sie gleicht weder Gewicht
noch Bedeutung der entfernten Synapsen an. Das Ergebnis lässt offen,
ob die andere Startstruktur das Lernen erleichtert. Eine Wiederholung
mit unabhängigen Starts muss die Auswahl aus 75 Konfigurationen
berücksichtigen.

## Reproduktion

Je Graph 2.448 Updates und 117.504 Zielzeichen. Training 2.933,78
CPU-s, Zwischenstände 39,31 CPU-s, Einfrieren 1,99 CPU-s,
Zeitraster 259,77 CPU-s. Maximal 94.452 KiB RSS je Prozess.
180 Graphen mit Rückwegen, je zwei Eingriffe zu je 1.296 freien
Antworten. 33,21 CPU-s, maximal 48.404 KiB.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_receptor_feedback.py dialog-words/receptor-feedback.json.gz
python3 -B tools/dialog_word_receptor_blocks.py dialog-words/receptor-blocks.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_receptor_feedback.py'
~~~

[Training](tools/dialog_word_receptor_feedback.py) · [Antworten](dialog-words/receptor-feedback.json.gz)
· [Eingriffe](tools/dialog_word_receptor_blocks.py) · [Eingriffsmessungen](dialog-words/receptor-blocks.json.gz)
