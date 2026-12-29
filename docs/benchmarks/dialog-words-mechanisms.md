# Welche schon vorhandenen Mechanismen helfen der Zuordnung?

Die [Eingriffe am fertigen Netz](dialog-words-interactions.md)
lassen die Rolle des Trainings offen. Wir trainieren deshalb die
[frühe Konfliktfolge](dialog-words-binding.md) bei denselben 20
Startzahlen und Symbolpermutationen erneut. Die größte Veränderung
unter den festen Graphen entsteht beim gemeinsamen Abschalten des
neuronalen Update-Gates und der kurzfristigen synaptischen
Schreibvorgänge. Diese Graphen erreichen 58 von 240 vollständigen
neuen Achtergruppen. Mit beiden Mechanismen sind es 180.

## Training mit und ohne Zustandsänderungen

Das Zellupdate richtet sich bei aktivem Gate nach dem bisherigen
Zustand und dem eintreffenden Strom. Ohne Gate bleibt die
ungesteuerte neuronale Rekurrenz. Die Schreibintervention setzt
die Stärke der lokalen kurzfristigen Spuren über das gesamte
Training und die Prüfung auf null. Die Optimierung der langfristigen
Parameter läuft weiter. Jede Gruppe verlangt beide abgefragten
Namen, alle vier Wertepaare und jeweils den Punkt.

| Zell-Gate | Kurzzeitspuren | Übung / 360 | Neue Antworten / 1920 | Neu vollständig / 240 | Zuverlässig / 20 | Training CPU-s |
|---|---|---:|---:|---:|---:|---:|
|An|An|304|1839|180|15|215,10|
|An|Aus|307|1824|173|16|216,28|
|Aus|An|360|1721|117|2|207,85|
|Aus|Aus|164|1568|58|0|204,17|

Bei aktivem Gate fallen beim Abschalten der Spuren acht Starts
zurück, sechs verbessern sich und sechs bleiben gleich. Ohne das
Gate gewinnen die Graphen durch die Spuren in der Summe über
20 Starts 59 statt sieben Gruppen. Der Unterschied der beiden
Effekte beträgt damit 52 Gruppen oder 2,6 pro Graph. Diese Zahlen
sind deskriptiv. Pro Start gilt die frühere Zuverlässigkeitsgrenze
von mindestens 17/18 geübten und 8/12 neuen Gruppen. Die Zahl der
Treffer in der Übung allein würde einen anderen Graphen bevorzugen.

## Strukturelle Entwicklung und feste Vergleichsgraphen

Zell-Gate und Spuren sind nun aktiv. Die zusätzliche Entwicklung
schließt lokales Lernen nach Oja, neue Relais, Synapsenbildung
zwischen vorhandenen Zellen und Pruning ein. Die 32 neuen
Relaiszellen erhalten insgesamt 64 Kanten. Dazu kommen 382 bis
408 weitere Verbindungen, 95 bis 96 werden entfernt. 22 der
Zellen jedes Graphen bilden die festen Ein- und Ausgabeports.
Die Kontaktzahl k beeinflusst auch die Dichte der inneren und
rücklaufenden Verbindungen.

| Graph | Zellen | k zu Beginn | Kanten zuletzt | Übung / 360 | Neu / 240 | Zuverlässig / 20 | Training CPU-s |
|---|---:|---:|---:|---:|---:|---:|---:|
|Referenz|54|24|945|304|180|15|215,10|
|Mit Entwicklung|54 → 86|24|1295–1322|337|209|17|335,48|
|Fest|86|24|1329|111|40|1|350,34|
|Fest|86|23|1307|82|30|2|351,06|
|Fest|58|32|1324|293|176|14|296,99|
|Fest|54|32|1260|207|141|9|269,25|

Gegenüber dem festen Ausgangsgraphen löst die Entwicklung 29 mehr
neue Gruppen und benötigt in dieser Messung rund 56 Prozent mehr
CPU-Zeit. Zehn Starts verbessern sich, vier fallen zurück, sechs
bleiben gleich. Die feste Variante mit 86 Zellen und 1.307 Kanten
hat ein ähnliches Endbudget. Eine ähnliche Zellen- und Kantenzahl
allein erklärt den Vorteil hier schlecht. Die Verdrahtung, die
Verteilung der Eingänge, das lokale Lernen und die Geschichte der
Optimierung bleiben mögliche Ursachen. Die Laufzeiten sind bei
unterschiedlicher gleichzeitiger Rechnerlast gemessen.

Die Startzahlen 16568 bis 16587 waren schon für den
Reihenfolgevergleich verwendet worden. Die [nächste Prüfung](dialog-words-plasticity-protocol.md)
trennt die vier Verfahren an frischen Graphen. Diese Befunde
betreffen die engen Aufgaben mit Namen aus einem Zeichen.

## Reproduktion

[Referenz](dialog-words/confirmation.json.gz),
[80 Läufe der Mechanismen](dialog-words/mechanisms.json.gz) und
[80 feste Kontrollgraphen](dialog-words/structure.json.gz).
Alle Varianten verwenden pro Lauf 51.840 Folgen in 2.160 Updates,
362.880 Übergänge und 103.680 überwachte Entscheidungen. Vier
eingefrorene Auswertungen pro Graph. Die Mechanismenserie benötigt
zusätzlich zum Training 10,34 CPU-Sekunden für die Prüfung und
0,63 für die Exporte, die Größenkontrolle 14,05 und 0,78.
Höchster registrierter Prozess-RSS jeweils 41.380 und 41.472 KiB.
Je Serie bis zu fünf parallele Prozesse.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_mechanisms.py" "$d/confirmation.json.gz" "$d/mechanisms.json.gz"
python3 -B "$tools/dialog_word_structure.py" "$d/structure.json.gz"
~~~

Zum Neutraining zunächst die [Referenz](dialog-words-binding.md)
mit demselben eigenen Programm erzeugen. Das erste Skript gleicht
die Programmdatei beider Läufe ab.

~~~sh
python3 -B "$tools/dialog_word_mechanisms.py" "$root/test.gz" "$root/mechanisms.gz" --train "$root/mechanisms" --binary "$bin"
python3 -B "$tools/dialog_word_structure.py" "$root/structure.gz" --train "$root/structure" --binary "$bin"
~~~
