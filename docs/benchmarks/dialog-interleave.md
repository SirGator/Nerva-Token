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
