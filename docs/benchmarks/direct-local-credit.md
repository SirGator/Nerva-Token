# Lokale Quellwahl beschleunigt das spätere Lernen in der Wortwelt

Alle 20 neuen Grundgraphen erreichen die Marke von 50 % Wahrscheinlichkeit
für eine gültige Fortsetzung früher als bei Zufallsquellen gleicher
Polarität. **Selbst nach Rücksetzung der neuen Gewichte und Grundströme
bleibt ein Vorteil der lokal gewählten Struktur.** Bei 256 Epochen
beträgt er 8,35 Prozentpunkte. Mit Übernahme dieser Parameter sind es
21,38 Punkte. Beide Differenzen sind auf allen 20 Graphen positiv.

## Versuch

[Vorab festgelegter Vergleich](direct-local-credit-protocol.md) auf
16390 bis 16409. Die zwei Verbzuordnungen pro Grundgraph werden über
dieselben acht Tiernamen gleich gewichtet. Auf jeden Namen folgen drei
freie Entscheidungen. Das Netz hat 21 direkte Eingänge und Ausgänge.
Wir summieren die [Wahrscheinlichkeit aller gültigen Folgen](direct-local-starts.md)
mit vier möglichen Modalverben und allen 21 Wörtern im Nenner jeder
Entscheidung. Die Temperatur bleibt 0,125.

Die ersten 64 Epochen wählen neue Kontakte aus lokaler Aktivität.
Die zufällige Vergleichsgruppe übernimmt nur die **Zielzelle, Polarität
und Entstehungszeit** jedes Kontakts, lernt aber eigene Gewichte und
Grundströme. Beide Gruppen starten wahlweise mit diesen Parametern
oder setzen sie vor dem gemeinsamen Training auf null. Die inneren
Gewichte des Ausgangsgraphen bleiben beim Übergang in allen Bedingungen
erhalten. Weitere 128 Epochen Konsolidierung mit Lernrate 0,002,
danach Feinabstimmung mit 0,0008. Entsprechend der vorherigen Auswahl
je zwei Sätze pro Verlauf und gleiche Zielgewichte. Die Messungen
erfolgen auf separaten eingefrorenen Kopien.

## Verläufe in Prozent

| Epochen | Lokal | Zufall | Lokale Liste, null | Zufallsliste, null | I vor Training vertauscht | I im Betrieb gesperrt |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0,47 | 0,13 | 0,04 | 0,04 | 0,45 | 0,46 |
| 80 | 3,21 | 0,29 | 0,16 | 0,13 | 3,14 | 3,10 |
| 96 | 10,23 | 0,65 | 0,53 | 0,24 | 10,04 | 9,84 |
| 128 | 25,50 | 5,27 | 10,66 | 1,61 | 24,91 | 24,18 |
| 160 | 43,46 | 21,97 | 29,30 | 16,09 | 42,35 | 40,44 |
| 192 | 59,25 | 38,37 | 43,41 | 35,21 | 57,99 | 54,18 |
| 224 | 64,19 | 43,09 | 48,42 | 40,43 | 63,03 | 58,36 |
| 256 | 68,48 | 47,10 | 53,10 | 44,75 | 67,47 | 61,91 |
| 384 | 79,97 | 59,24 | 68,14 | 57,60 | 79,77 | 71,10 |
| 512 | 85,99 | 67,17 | 77,64 | 65,86 | 86,14 | 75,57 |

Die Marke von 50 % fällt bei lokaler Wahl einmal bei 160 Epochen und
19 Mal bei 192. Bei Zufall einmal bei 224, dreimal bei 256 und
16 Mal bei 384. Das sind die **ersten gemessenen** Überschreitungen.
Je Epoche werden dieselben 24 Sätze mit 72 Lernzielen genutzt. Die
mittleren beiden Grundgraphen erreichen die Marke lokal nach 13.824
und bei Zufall nach 27.648 dargebotenen Zielen. Zwischen den
Messpunkten ist der genaue Zeitpunkt unbekannt. Die Anzahl
unterschiedlicher Sätze ändert sich nicht. Für die Vergleichsgruppe
wird zusätzlich die Referenzentwicklung ausgeführt, damit ihre
Kontakte zum richtigen Zeitpunkt entstehen. Die Laufzeit dieses
Kontrollaufwands ist kein Maß der Dateneffizienz.

## Welche Rolle spielt die Hemmung?

Bei Epoche 256 ergeben sich über ganze Graphen die folgenden
Differenzen in Prozentpunkten. Die 95-%-Intervalle beruhen auf
10.000 Wiederziehungen der 20 Graphen mit beiden Zuordnungen zusammen.

| Lokale Regel gegenüber | Gewinn | Intervall | Positive Graphen | Vorgabe |
|---|---:|---:|---:|---|
| Zufallsquellen mit Mitnahme | 21,38 | 19,85 bis 22,96 | 20 | erfüllt |
| Zufallsquellen, beide ohne Mitnahme | 8,35 | 7,37 bis 9,37 | 20 | erfüllt |
| Sperre der neuen I im Betrieb | 6,56 | 5,00 bis 8,28 | 20 | erfüllt |
| Vertauschung der neuen I vor dem gemeinsamen Training | 1,01 | 0,42 bis 1,59 | 14 | verfehlt |

Die Differenz der ersten beiden Zeilen beträgt 13,03 Punkte. Der
Nutzen der lokal erlernten Gewichte und Grundströme hängt damit
stark von der Auswahl der Quellen ab. Die letzten beiden Zeilen
unterscheiden zwei Fragen. Der fertig trainierte Graph nutzt die
hemmenden Verbindungen. Welche dieser Quellen ursprünglich gewählt
wurden, kann das gemeinsame Training hier weitgehend ausgleichen.
Nach 512 Epochen kostet die Sperre 10,43 Punkte, die vorherige
Vertauschung gewinnt im Mittel 0,15 Punkte. Die Vertauschung verwendet
eine feste Zuordnung je Graph. Sie bewahrt Zahl, Beträge und die
Gruppierung von Kontakten mit derselben Quelle.

## Grenzen des Qualitätsziels

Bei Epoche 512 erfüllt das lokale Modell das Ziel von mindestens 80 %
gültiger Masse und erreicht bei stärkster Wahl 320 von 320 freien
Starts sowie 320 von 320 Fortsetzungen nach ausgeschlossenen Paaren.
Auch alle Kontrollen erfüllen bei stärkster Wahl beide Aufgaben
fehlerfrei. Das Modell legt im Mittel 89,06 % auf irgendein Modalverb,
aber nur 3,42 % auf das beim Lernen mit diesem Tier ausgelassene.
Wird dieses vorgegeben, beträgt die Wahrscheinlichkeit für das richtige
Verb und den Punkt 95,87 %. Die Zuordnung wird damit zuverlässig
fortgesetzt, wenn sie im Reiz vorliegt. Eine gleichmäßige Verteilung
der Modalverben oder die Übertragung auf natürliche Sprache folgt
daraus nicht. Alle Verläufe in dieser Untersuchung beginnen aus Ruhe.

## Reproduktion

[Messdaten](direct-local-credit) mit 200 Prozessen, insgesamt
1.445,82 CPU-Sekunden, maximaler RSS 26.300 KiB je Prozess.
Für jede Messung 72 unterschiedliche Präfixe mit je 21 Logits.
Der Prüfer rekonstruiert die Wahrscheinlichkeiten, die bisherigen
Trainingsverluste und die Rangfolge der Antworten. Er kontrolliert
Kontakte, Vorzeichen, abgebildete Quellen und Gewichte der Kopien.

~~~sh
cargo build --release --example neural_signal --locked --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_credit.py
python3 -B docs/benchmarks/tools/direct_local_credit.py --collect /tmp/new-credit --jobs 8
~~~
