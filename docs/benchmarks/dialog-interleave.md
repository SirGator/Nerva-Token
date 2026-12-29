# Die Anordnung der Kanten in einem Trainingsbatch

Die [neue Anordnung im Framework](https://github.com/SirGator/NERVA/blob/93cb80a/docs/research/cuda-activity.md)
legt die kurzzeitigen Zustände derselben Synapse aus 32 unabhängigen
Beispielen direkt nebeneinander. Das Ziel ist ein höherer Durchsatz
bei unverändertem Modell. Für jede Variante trainieren wir einen
eigenen Graphen und vergleichen die exportierten Dateien, die
Lernkurve und alle Entwicklungszähler.

## Vorversuch bei laufendem Training

256 vorab per Hash aus [crossed](dialog-wording.md) ausgewählte
Beispiele, vier Epochen, 32 Lernschritte auf einer RTX 3060.
Der [Vorversuch](dialog-interleave/pilot.json.gz) liefert bei
40.548 Übergängen und 6.484 Zielen in beiden Aufrufen denselben
Export mit 3.053.258 Bytes, 1.196 Neuronen und 47.074 Synapsen.

| Reihenfolge | Prozesslaufzeit s | Spitzen-RSS KiB | Beobachtetes GPU-Maximum MiB |
|---|---:|---:|---:|
| Zuerst neu |9,05|369080|426|
| Dann bisherig |13,05|371012|426|

Alle 16 Protokollzeilen stimmen bis auf die Zeit überein.
Das Verhältnis 1,44 ist eine erste Beobachtung bei gleichzeitiger
GPU-Last. Nur eine Messung pro Variante, feste Reihenfolge.

## Vorab festgelegte Wiederholung

Gleiche GPU ohne paralleles eigenes Training. Wir testen je 512
Beispiele der deutschen Python-Aufgaben und der
[Jahreszahlaufgabe](dialog-year-drift.md) mit anfangs negativer Kopplung.
Wir sortieren die Zeilen der Trainingsmenge anhand des SHA-256-Werts
von `packed/` gefolgt von ihrem nullbasierten Dezimalindex. Wir
verwenden die ersten 512 Zeilen in dieser Reihenfolge. Vier Epochen
mit Batchgröße 32 ergeben je Aufruf 64 Schritte in drei Phasen.
Vier Wiederholungen pro Variante und Aufgabe in der Reihenfolge
ABBA BAAB, A bisherig, B mit `--cuda-interleave`. Die Zeit umfasst
Prozessstart, Tokenzerlegung, CUDA-Einrichtung, Aufzeichnung, lokales
und globales Lernen, Strukturentwicklung und Export.

Die primäre Messgröße ist der Quotient der Medianzeiten A/B.
Für einen praktischen Vorteil auf diesem Rechner verlangen wir je
Aufgabe mindestens 1,10 und identische Exporte und Protokolle
abgesehen von Zeitangaben. Diese Prüfung erfasst keine Sprachqualität.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_interleave.py" docs/benchmarks/dialog-interleave/pilot.json.gz
python3 -B "$tools/dialog_interleave.py" /tmp/paired.json.gz --train /tmp/paired --device 0
~~~

## Welche Berechnung ändert sich?

Der Befehl `--device 0 profile MODELL.nvt PAARE.tsv 8` trennt
Vorwärts- und Rückwärtsrechnung. Er wählt die mittleren 32 nach
Länge sortierten Trainingsbeispiele ohne Hintergrundtext. Auf
Zielpositionen verwenden wir feste synthetische Ableitungen, auf
Frage und Auffüllung null. Ein Aufruf mit lokalem Lernen schließt
das Ermitteln der Oja-Summen über die gültigen Präfixe ein.
Es gibt keine Optimierungsschritte oder Strukturänderungen.

Vor der Zeitmessung müssen je Paar die Prüfsummen der beobachteten
und inneren Aktivitäten, Freigaben, letzten Synapsenzustände und
aller Gradientengruppen übereinstimmen. Bei lokalem Lernen gehen
zusätzlich die lokal veränderten Gewichte einer **Kopie** ein. Dann
rotieren vier Varianten achtmal durch die Startpositionen. Die Werte
sind Mediane in Millisekunden. Die letzte Spalte verwendet die Summe
jedes einzelnen Messpaars.

| Graph | Kantenanordnung | Oja | Vorwärts | Rückwärts | Zusammen |
|---|---|---|---:|---:|---:|
| [Python](dialog-interleave/shared-python-29.tsv) | bisher | aus |83,50|244,92|329,46|
| Python | neu | aus |72,74|133,09|202,80|
| Python | bisher | an |138,90|241,27|380,57|
| Python | neu | an |125,43|134,11|260,07|
| [Jahre](dialog-interleave/shared-years-29.tsv) | bisher | aus |34,42|94,43|129,76|
| Jahre | neu | aus |33,63|61,57|96,03|
| Jahre | bisher | an |65,17|92,88|158,53|
| Jahre | neu | an |61,60|62,43|123,47|

Gemessen bei gleichzeitigem Training auf der RTX 3060. Der
[Python-Graph](dialog-labels-protocol.md) war `tied` nach 24 Epochen,
1.220 Neuronen, 47.620 Synapsen, 42 Eingaben zu je drei Schritten.
Der [Jahresgraph](dialog-year-drift.md) war `drift-negative`
nach 48 Epochen, 800 Neuronen, 29.770 Synapsen, 25 Eingaben
zu je drei Schritten. Die Änderung wirkt sich hier vor allem auf die
Rückrechnung aus. Die Messung des Vorwärtslaufs mit Oja enthält
auch die Rückübertragung der lokalen Summen. Der Abstand zur
Variante ohne Oja ist keine isolierte Kernelzeit.

~~~sh
python3 -B docs/benchmarks/tools/dialog_profile.py docs/benchmarks/dialog-interleave/shared-*.tsv
~~~

## Weitere Felder in derselben Reihenfolge

In der nächsten Version werden auch die Ableitungen nach den
Zellaktivitäten umgeordnet. Im
[derzeitigen Framework](https://github.com/SirGator/NERVA/blob/cb5f134/docs/research/cuda-activity.md)
stehen zusätzlich die Zellaktivitäten und letzten Freigabezeitpunkte
benachbart. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/65e06d3/docs/interleaved.md)
beschreibt die Bedingungen für die Gleichheit unabhängiger Folgen.

| Aufzeichnung mit lokalem Lernen | Median bisher ms | Median umgeordnet ms | Verhältnis |
|---|---:|---:|---:|
| [Python, mit Ableitungen](dialog-interleave/shared-python-30.tsv) |365,39|250,46|1,46|
| [Jahre, mit Ableitungen](dialog-interleave/shared-years-30.tsv) |155,44|117,46|1,32|
| [Python, mit Zellverlauf](dialog-interleave/shared-python-31.tsv) |388,52|250,00|1,55|
| [Jahre, mit Zellverlauf](dialog-interleave/shared-years-31.tsv) |159,08|106,69|1,49|

Die Prüfwerte des ungemessenen Durchgangs sind auch **zwischen**
den drei Programmständen gleich. Die geänderte Reihenfolge
ausschließlich der Ableitungen bringt im Python-Versuch keinen
klaren zusätzlichen Gewinn. Das [erneute kurze Training](dialog-interleave/pilot-31.json.gz)
liefert bei beiden Anordnungen den gleichen Export wie der erste
Vorversuch. Beide neuen Aufrufe brauchten 13,05 s und 9,04 s,
bei 368.680 und 370.392 KiB RSS. Das abgetastete GPU-Maximum
betrug 426 bzw. 490 MiB. Die Anzahl reservierter Treiberblöcke
wurde nicht getrennt gemessen. Alle diese Werte sind unter
gleichzeitiger Last entstanden.

Die vorab geplante Wiederholung prüft das vollständige Layout mit
Zellverlauf. Die Eingaben, Vergleiche und Rotationen bleiben wie oben.

## Ergebnis der Wiederholung

Alle 16 Trainingsläufe auf derselben RTX 3060 sind abgeschlossen.
Es lief kein anderes eigenes GPU-Training parallel. Alle acht
Exporte **je Aufgabe** stimmen byteweise überein. Sämtliche 16
Verlaufszeilen pro Lauf sind nach Ausschluss des Zeitfelds identisch.
Beide Aufgaben übertreffen damit die vorab gesetzte Mindestbeschleunigung
um den Faktor 1,10.

| Aufgabe | Median bisher s | Median `--cuda-interleave` s | Faktor | maximale RSS KiB bisher / neu | beobachtete GPU MiB bisher / neu |
|---|---:|---:|---:|---:|---:|
| Python | 14,30 | 10,04 | 1,42 | 373.204 / 372.724 | 554 / 618 |
| Jahreszahlen | 6,03 | 4,53 | 1,33 | 317.284 / 317.648 | 330 / 330 |

Die vier Aufrufe je Variante enthalten Prozessstart, Messung und
Export. Die Überwachung tastet die Speicherbelegung in Intervallen
ab. Die Zeitwerte sind durch diese Abfrage gerastert. Die Messung
liefert keinen Nachweis eines geringeren Speicherverbrauchs. Beim
Python-Graphen ist der höchste abgetastete Wert um 64 MiB gestiegen.
Eine Übertragung des Geschwindigkeitsverhältnisses auf andere
Batchgrößen oder eine Million Neuronen ist offen.

| Aufgabe | Übergänge | Ziele | Endgröße Zellen / Kanten | Bytes im Export | SHA-256, Anfang |
|---|---:|---:|---:|---:|---|
| Python | 81.084 | 12.932 | 1.204 / 47.258 | 3.066.427 | `1342822cfa8b` |
| Jahreszahlen | 47.508 | 10.240 | 784 / 29.408 | 1.881.079 | `7bba9014c79f` |

[Alle Wiederholungen und vollständige Prüfsummen](dialog-interleave/repeat.json.gz)

~~~sh
python3 -B docs/benchmarks/tools/dialog_interleave.py docs/benchmarks/dialog-interleave/repeat.json.gz
~~~
