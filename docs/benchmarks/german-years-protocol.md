# Welche Jahreszahl beantwortet die Frage?

Nach [0 von 72 exakten Antworten](german-reading.md) schränken wir
die Zielmenge auf Jahreszahlen ein. Es bleiben vollständige Absätze
und natürlich gestellte Fragen. Zwei Fähigkeiten werden getrennt
gemessen. Gibt das Modell überhaupt eine Jahreszahl aus dem Absatz
wieder? Und wechselt es zur richtigen Jahreszahl, wenn wir zum selben
Absatz eine andere Frage stellen?

## Aufteilung vor der ersten Generierung

[GermanQuAD von Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741),
[Datensatzkarte](https://huggingface.co/datasets/deepset/germanquad),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Die
[fixierte Eingabe und lokale Einrichtung](german-reading-protocol.md)
bleiben gleich. Die [Aufbereitung](tools/german_years.py) verwendet
aus der Liste der Referenzen mindestens eine alleinstehende
vierstellige Jahreszahl zwischen 1000 und 2099. Alle so qualifizierten
Referenzen pro Frage stimmen überein. Die Zahl kommt als eigene
Ziffernfolge im Absatz vor und steht nicht in der Frage.

Die ersten 79 Absätze der 395 geeigneten Trainingsabsätze nach
SHA-256 von `NERVA-years-1/` gefolgt vom Text dienen als
Entwicklungsmenge. Eine wortgleiche Frage in einem anderen
Trainingsabsatz entfällt dort aus dem Training. Die übrigen
Trainingsfragen bleiben erhalten. Aus der offiziellen Testmenge
entfallen alle Absätze der bisherigen 72 Fälle. Fragen und Absätze
sind zwischen allen drei Gruppen disjunkt. Die Auswahl nach dem
Antworttyp macht dies zu einem eigenen Teiltest. Er eignet sich nicht
für eine Aussage zur offiziellen Gesamtwertung.

| Menge | Fragen | Absätze | Mit einer einzigen verschiedenen Jahreszahl, Fragen | Absätze mit unterschiedlichen richtigen Jahren |
|---|---:|---:|---:|---:|
| Training |421|316|47|73|
| Entwicklung |104|79|11|20|
| Test |95|70|6|18|

Der vorberechnete Fingerabdruck der 95 Fälle lautet
`21a25b46b062301dac7c3aa65c184ece20ab0b9b7dd4f275e1bde961c8e77d05`.
Der längste Prompt hat 11.997 UTF-8-Bytes. Alle Modelle erhalten
die Anweisung „Bitte antworte nur mit einer vierstelligen Jahreszahl.“,
den ganzen unveränderten Absatz und die Frage am Schluss. Genau eine
gierige Antwort, höchstens 16 Ausgabetokens, eine neue Sitzung je Fall.
Kein Heraussuchen relevanter Stellen, keine Antwortliste und keine
nachträgliche Zahlenextraktion.

## Maßstab

Primär zählt die **exakte Jahreszahl mit regulärem Stopp** nach
Entfernen äußeren Leerraums. Zusätzlich zählen wir das passende
Format, eine im Text enthaltene Jahreszahl, Aufgaben mit mehreren
verschiedenen Jahren sowie Absätze, bei denen mindestens zwei
unterschiedliche oder alle gefragten Jahreszahlen richtig sind.

Einfache Kontrollen auf den Testtexten ergeben 39 Treffer für das
erste Jahr, 17 für das letzte und einen für das häufigste Trainingsjahr.
Eine Gleichverteilung über die unterschiedlichen Jahreszahlen des
jeweiligen Absatzes ließe 24,69 Treffer erwarten. Diese Verfahren
werden ausschließlich für den Vergleich nach der Generierung verwendet.
Ein erstes Entwicklungsziel für den Test sind mehr als 39 richtige
Antworten **und** mindestens zwei verschiedene richtige Jahre in
mindestens neun der 18 geeigneten Absätze. Das ist eine gewählte
Hürde und keine allgemeine Qualitätsgrenze.

Die [lokale Qwen-Referenz](assistant-reference.md) läuft mit 24.576
Kontextplätzen für zwei gleichzeitige Anfragen auf der CPU. Ihre
Antworten gehen weder ins Training noch in die Modellauswahl ein.
Für NERVA werden die Trainingsrezepte an den 104 Entwicklungsfragen
verglichen. Die Testmenge bleibt für das vor der Testausführung
benannte Modell reserviert. Per-Frage-Messwerte und Prüfsummen
werden veröffentlicht. Texte und Antworten bleiben lokal.

~~~sh
run=docs/benchmarks/tools/german_years.py
py="$GERMANQUAD/.venv/bin/python"
"$py" -B "$run" /tmp/reference.json.gz reference "$REFERENCE" "$GERMANQUAD" /tmp/raw.json test
"$py" -B "$run" /tmp/reference.json.gz replay "$GERMANQUAD" /tmp/raw.json test
python3 -B "$run" /tmp/reference.json.gz
~~~

## Technische Vorprüfung und erster Trainingslauf

Für die [Zeitmessung](tools/german_year_train.py) verwenden wir die
ersten 32 Trainingsfragen in der fixierten Reihenfolge. Die
SHA-256-Prüfsumme der maskierten Trainingsdatei ist
`dbaa63b67a5ddbf4040a1b05d92db6b9c8444a4aab2c39ebda65361e7a6abb94`.
Zwei Epochen mit Batchgröße acht, je zweimal mit und ohne Bündelung
unterschiedlicher Längen. Die Reihenfolge der Obergrenzen ist
0, 128, 128, 0. Wir prüfen die Zahl der echten Übergänge,
Zielgewichte, Verluste, Zeit, RSS, GPU-Speicher in Stichproben
und die Wiederholbarkeit der Exporte.

Anschließend werden alle 421 Trainingsfragen mit zwölf Epochen,
Batchgröße 16, höchstens 128 zusätzlichen Perioden pro Beispiel und
Zwischenständen alle drei Epochen trainiert. Für beide Versuche gelten
256 mögliche Verschmelzungen, getrennte Leerzeichen, 160 Kernzellen,
Grad 40, drei Takte, 0,005 Lernrate, Startgraph 16460, das dreiphasige
Training und dieselbe Zell- und Schreibregel wie im
[Ausdruckstest](dialog-programs-protocol.md). Pro Frage werden vier
Ziffern und das Endsignal überwacht. Der erste Maßstab ist die freie
Generierung auf den 104 Entwicklungsfragen mit dem letzten Stand.

~~~sh
train=docs/benchmarks/tools/german_year_train.py
"$GERMANQUAD/.venv/bin/python" -B "$train" /tmp/padding.json \
  --train /tmp/padding --data "$GERMANQUAD" --pilot
"$GERMANQUAD/.venv/bin/python" -B "$train" /tmp/year-training.json \
  --train /tmp/year-training --data "$GERMANQUAD"
python3 -B "$train" /tmp/padding.json
~~~

## Folgediagnose nach dem ersten Trainingslauf

Der erste Graph gibt bei allen Entwicklungsfragen nur Einsen aus.
Die [bedingte Messung](tools/german_year_teacher.py) setzt vor der
Antwortmarke wahlweise die Zellaktivität oder die synaptischen Spuren
zurück. Die vollständige und die beidseitig gelöschte Vorgeschichte
sind Kontrollen. Vor jedem nächsten Ziel messen wir die Antwort des
eingefrorenen Graphen, bevor die korrekte Ziffer als nächster Reiz
eingeht. Ein hoher Aktivitätswert ab 0,999 bezeichnet die Nähe zur
oberen Grenze. Wir haben die Schwelle nach Sichtung von vier Logits
gewählt. Es ist eine beschreibende Diagnose.

Während der Wiederholung des ursprünglichen Trainings mit korrigierter
[Gruppierung der Summen](german-padding.md) legen wir den nächsten
Vergleich fest. Beide Läufe nutzen die korrigierte Summenbildung,
Startgraph 16460, identische Eingaben, Budgets, Zellregel und
strukturelle Entwicklung. In `ordered-full` lernt der Versatz jeder
Zelle mit SGD. In `adam` erhält er wie der Rückkopplungskoeffizient
einen eigenen AdamW-Zustand mit dem Faktor 1. Der Vergleich untersucht,
ob die Art der zeitlichen Skalierung der Versatzgradienten für den
Kollaps relevant ist. Im ersten Fenster der Wiederholung haben sich
die trainierten Zellparameter bereits gegenüber dem alten Lauf
verändert. Für die Zuweisung eines Effekts an den Optimierer ist daher
der zeitgleiche Kontrollgraph entscheidend.

Erste Hürde sind mindestens 94 von 104 gültige Jahresangaben und
mindestens zwei verschiedene Antworten auf der Entwicklungsmenge bei
freier Generierung. Zusätzlich berichten wir korrekte Antworten,
Abdeckung der im Text genannten Jahreszahlen und bedingten Verlust
samt Anteil der stärksten Ausgänge ab 0,999. Eine Verbesserung nur
des Formats erreicht das eigentliche Ziel der kontextabhängigen
Jahreswahl noch nicht.

~~~sh
train=docs/benchmarks/tools/german_year_train.py
py="$GERMANQUAD/.venv/bin/python"
"$py" -B "$train" /tmp/ordered-full.json --train /tmp/years-ordered-full --data "$GERMANQUAD"
"$py" -B "$train" /tmp/adam.json --train /tmp/years-adam --data "$GERMANQUAD" --adam
"$py" -B docs/benchmarks/tools/german_year_teacher.py /tmp/decisions.json \
  --data "$GERMANQUAD" --checkpoint /tmp/years-adam/12*.nvt --device 0 --signals
~~~
