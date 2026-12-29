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
