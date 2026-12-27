# H101 · Was lernen die direkten Tokenzellen?

**Direct sagt in allen 4.224 Testpositionen der Geschichten den Punkt voraus.**
Die Wahrscheinlichkeiten ändern sich beim Lernen, die häufigste Klasse bleibt
im Test durchgehend vorn. Ein Bias je Zelle senkt hier den Verlust bei
allen drei Initialisierungen. Die Tierverben bleiben falsch. Bei Buchtext
liegt Direct nahe an einer Schätzung aus den Tokenhäufigkeiten.

## Vergleich nach gleicher Trainingsmenge

Das [Protokoll](h101-training-protocol.md) legt Graph, Phasen,
Testzeitpunkt und Schwellen fest. Die Modelle starten mit 1.000 Zellen,
16.000 Kanten und je 135 Ein- und Ausgängen. Matrix erhält lernbare
Tabellen für Einbettung und Ausgabe samt kalibrierten Merkmalen. Direct
reizt eine Eingabezelle und liest die Ausgabezellen direkt aus. Fixed
verwendet denselben direkten Pfad mit fester Topologie. Alle drei lernen
die Kantengewichte. Bias ist ein separater explorativer Zusatz zu Direct.

Jeder Lauf sieht 5.632 Zielpositionen in 16 Durchgängen, also 90.112
Trainingsziele mit 360.448 Vorwärtsticks. Die Tabelle zeigt mittlere
negative Log-Likelihood (NLL) in Nats je Ziel, die Treffer des jeweils
höchsten Scores bei vorgegebenem Präfix und die Zahl lernbarer Parameter
am Ende. Jede Initialisierung sieht dieselben 1.408 Testziele je Aufgabe.

| Daten | Arm | Validierung bei 0 / 256 / 512 / 1.024 Updates | Test-NLL | Top 1 | Parameter |
|---|---|---:|---:|---:|---:|
| Geschichten | Matrix | 5,223 / 0,787 / 0,756 / 0,749 | 0,7013 | 72,99 % | 51.960–51.962 |
| | Direct | 4,905 / 4,208 / 4,176 / 4,152 | 4,0839 | 18,18 % | 15.372–15.373 |
| | Fixed | 4,905 / 4,221 / 4,198 / 4,176 | 4,1078 | 18,18 % | 16.002 |
| | Bias | 4,905 / 4,111 / 3,900 / 3,733 | 3,6505 | 20,03 % | 16.435–16.436 |
| Buchtext | Matrix | 5,182 / 3,732 / 3,843 / 3,999 | 4,1779 | 14,16 % | 51.960–51.962 |
| | Direct | 4,905 / 4,570 / 4,568 / 4,566 | 4,5364 | 3,13 % | 15.373–15.374 |
| | Fixed | 4,905 / 4,570 / 4,568 / 4,566 | 4,5367 | 3,13 % | 16.002 |
| | Bias | 4,905 / 4,594 / 4,580 / 4,571 | 4,5511 | 3,13 % | 16.436 |

**Direct verfehlt die Gleichstandsschwelle** von maximal 0,03 Nats
Mehrverlust gegenüber Matrix in jedem einzelnen Lauf. Die Abstände
betragen 3,304–3,427 Nats bei Geschichten und 0,324–0,386 bei Büchern.
Die Schnittstellen unterscheiden sich zugleich bei Parameterzahl,
Reiznorm und Ausgabeskalierung. Die Messung isoliert daher keine dieser
Ursachen. Matrix erreicht bei Büchern bereits nach 256 Updates die beste
gemessene Validierung. Der Test bleibt bei den vorab gewählten 1.024.

**Strukturelles Lernen** bringt gegenüber Fixed keinen konsistenten
Vorteil. Bei Geschichten ändert Direct die Test-NLL um −0,08054,
−0,00296 und +0,01194 Nats, bei Büchern um weniger als 0,00045 im
Betrag. Alle veränderlichen Graphen ergänzen in der Entwicklung 64
Zellen und 128 Kanten. Bis zum Ende der Stabilisierung entfernen sie
insgesamt 753–758 Kanten und 0–4 Zellen. Die Struktur bleibt danach
konstant. Bei ausgeschalteter Fast-Schreibung allein im Test steigt
die mittlere Direct-NLL um 0,05725 bei Geschichten und 0,00179 bei Büchern.

## Welche Informationen bestimmen die Ausgabe?

- **Verben mit vorgegebenem Präfix.** Matrix trifft 21 von 192
  Tierverben, alle direkten Varianten 0. Kein Arm löst beide Varianten
  eines der 96 Paare. Das vorab geforderte Plus von vier Paaren je
  Initialisierung bleibt aus.
- **Freie Fortsetzung.** Nach elf vorgegebenen Tokens erzeugt das
  Modell bis zu zwölf weitere mit Rückführung der eigenen Wahl.
  Fehlende Positionen nach vorzeitigem Ende zählen als Fehler. Bei
  Geschichten erzielt Matrix 1.101 von 2.304 Positionstreffern, drei
  vollständig richtige Fortsetzungen von 192 und drei richtige
  Verbpaare von 96. Hier können sich die selbst erzeugten Präfixe
  unterscheiden. Direct und Fixed erzeugen ausschließlich Punkte
  und treffen damit 576 Positionen. Bias trifft 582. Bei Büchern
  gelingt keinem Arm eine vollständige Fortsetzung.
- **Lernbare Zellbiaswerte.** Bei Geschichten verbessert Bias den
  Verlust gegenüber Direct um 0,425 / 0,463 / 0,413 Nats. Das erfüllt
  die zusätzliche 0,03-Schwelle. Von 4.224 Vorhersagen fallen 4.070
  auf den Punkt, höchstens zwei Tokens gewinnen pro Seed. Bei Büchern
  steigt der Verlust um 0,014–0,017 Nats. Dort gewinnt `t` bei Direct
  3.812-mal und bei Bias 4.223-mal. Beide treffen je Seed 44 von 1.408
  Positionen.

Die [Häufigkeitskontrollen](h101-frequencies.tsv) verwenden nur die 5.632
Trainingsübergänge der jeweiligen Aufgabe. Bei Geschichten erzielt das
geglättete Unigramm 4,197 Nats, das Bigramm 1,281. Bei Büchern erreicht
das Unigramm 4,533 Nats und dieselben 44 Treffer wie Direct. Das Bigramm
erreicht 3,872 Nats und 182 Treffer. Es hat auf diesem kurzen Ausschnitt
sogar einen niedrigeren Verlust als Matrix, bei weniger Top-1-Treffern.

Beim [Buchkorpus](../../examples/fast_language/prose.rs) sind Training,
Validierung und Test nach Werk getrennt und umfassen 11.065 / 2.550 /
2.630 normierte Zeichen. Die ersten Tokens der Fenster dienen als
Eingabe. Für die 2.516 vorhergesagten Testzeichen ergeben sich
3,373 / 3,663 / 3,663 / 3,674 Bits je Zeichen für Matrix, Direct,
Fixed und Bias. Die drei Seeds sind Wiederholungen auf denselben Texten.
Die zwei Aufgaben mit unterschiedlichen Tokenisierungen sind getrennt
zu beurteilen.

## Nachvollziehen

Der [Trainingslauf](../../examples/neural_training.rs) schreibt vier
Validierungsstände und zwei Testbedingungen pro Lauf. Im zweiten
Durchgang mit Histogrammen reproduzierten alle 18 Hauptläufe die
ursprünglichen 23 Felder in allen 108 Zeilen exakt. Die Laufzeit hängt
von der Parallelität ab. Bei gleichen Scores gewinnt die höhere Token-ID.

Die [Hauptdaten](h101-training.tsv) und die [Bias-Messung](h101-bias.tsv)
lassen sich ohne Buchdateien mit Python ab 3.10 prüfen.

```bash
python3 -B docs/benchmarks/tools/h101_training.py docs/benchmarks/h101-training.tsv \
    --bias docs/benchmarks/h101-bias.tsv
```

Der [vollständige Lauf](tools/h101_training_reproduce.sh) prüft
SHA-256 der lokalen Rohdateien und vergleicht alle 29 Felder außer
der Laufzeit mit dem Archiv. Das Verzeichnis muss `pg11.raw`,
`pg12.raw` und `pg55.raw` aus den im Protokoll verlinkten Ausgaben
enthalten. Die Buchtexte sind separat bereitzustellen.

```bash
CORPUS=../../Messungen/token-text/gutenberg-prose JOBS=6 \
    bash docs/benchmarks/tools/h101_training_reproduce.sh
```
