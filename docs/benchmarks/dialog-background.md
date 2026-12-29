# Wann stört ein irrelevanter Vorspann die nächste Antwort?

Die Kombination aus lokaler Schreibhemmung und kurzen Vorspännen
beim Training erreicht **125 von 160** nach 1.024 Tokens Fließtext.
Das erfüllt die drei [vorab festgelegten Bedingungen](dialog-background-protocol.md)
für diesen Entwicklungsversuch. Der [Gegentest](dialog-interruption.md)
zeigt zugleich, wie leicht eine **benötigte** frühe Angabe verloren geht.

## Gleiche 160 Fragen pro Bedingung

Je Zelle zählen vollständige richtige Antworten samt Stopp. Das Netz
beantwortet alle Fragen aus demselben vorher erreichten Zustand in
getrennten Fortsetzungen. Die Zeilen verwenden den gleichen Startgraphen
16452 und jeweils die endgültigen Gewichte. Mit `plain` entsteht
derselbe Export wie im [ersten Versuch](dialog-gate.md), SHA-256
`9a1bd6926a43a04d11d829632daa15abb93fd484aab6771deade0fae16523a4c`.

| Einstellung | Aus Ruhe | Fließtext 16 | 64 | 256 | 1.024 | Wiederholung 256 | 1.024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain |131|29|25|0|0|0|0|
| local, nur Schreibhemmung |130|56|50|49|49|107|107|
| history, nur Vorspanntraining |121|121|122|110|59|13|0|
| combined, beides |125|126|125|125|125|123|123|

Bei 1.024 Tokens Fließtext löst `combined` 73 Fragen zusätzlich
zu `history`, verliert sieben und löst 52 in beiden Einstellungen.
Gegenüber dem eigenen Start aus Ruhe gibt es einen Gewinn und einen
Verlust. 156 der 160 vollständigen Ausgaben bleiben identisch.
Beim [reinen Eingriff nach dem Training](dialog-writes.md)
waren mit derselben lokalen Schreibhemmung nur vier Antworten richtig.

## Was kostet die Robustheit?

| Lauf | Neue Kombinationen / 786 | Anderer Wortlaut / 738 | Python-Ausdruck / 96, bekannte Form | Andere Form / 36 | Trainingsverlust, letzte 288 Updates |
|---|---:|---:|---:|---:|---:|
| plain |538|43|87|0|0,333|
| local |520|56|81|0|0,359|
| history |520|109|67|0|0,382|
| combined |513|90|82|0|0,390|

Die beiden Bedingungen mit Vorspann kosten 552.232 zusätzliche
Eingabeübergänge zu den ursprünglichen 951.144. Die überwachten
255.000 Übergänge, 4.608 Updates und die Reihenfolge der 6.130
Aufgaben bleiben gleich. Alle vier Graphen schließen mit 1.732
Neuronen und 69.386 Synapsen ab. Die Auswirkung auf neue Kombinationen
ist ungünstig. Für neue Formulierungen gelingen in jeder Variante
weniger als 15 Prozent.

| Lauf | Training CUDA s | RSS KiB | GPU Stichprobe MiB | Test der Vorgeschichte CPU s | RSS KiB |
|---|---:|---:|---:|---:|---:|
| plain |217,06|378.000|298|61,94|67.160|
| local |221,58|380.092|330|62,01|67.384|
| history |348,74|419.076|394|81,98|67.516|
| combined |388,20|422.100|362|61,77|66.992|

Laufzeiten am gemeinsam genutzten Arbeitsplatz. Der CPU-Test enthält
auch die Eingriffe aus der [Diagnose](dialog-history.md). Die Prüfung
verwendet zwei bekannte, für längere Folgen wiederholte Texte und
einen Graphen je Einstellung. Wie gut neue Texte, neue Initialisierungen
oder längere inhaltliche Abhängigkeiten funktionieren, bleibt offen.

[Aufzeichnung](dialog-background.json.gz) mit den Kurven,
Antworten, Prüfsummen und Laufzeiten. Der [Prüfplan](dialog-background-protocol.md)
enthält den Aufruf für das vollständige Training.

~~~sh
python3 -B docs/benchmarks/tools/dialog_background.py docs/benchmarks/dialog-background.json.gz
~~~
