# Mehr verschiedene Trainingsbeispiele bei gleichem Budget

Das direkte Netz erzeugt mit **1.024 Trainingsgeschichten** in allen
drei Läufen für dieselben 64 neuen Satzpaare zwei gültige Fortsetzungen
mit den passenden Tierverben. Die Vielfalt ist begrenzt. Je nach
Initialisierung kommen nur **zwei bis vier von 16** erlaubten
Zwischensätzen vor. Bei natürlicher englischer Prosa hilft mehr
Trainingsmaterial in allen drei Starts. Ein geglättetes Bigramm
erreicht dort weiterhin den geringeren Verlust.

[Versuchsplan und Auswahl](direct-data-protocol.md) ·
[Messwerte](direct-data-test.tsv) · [Freie Ausgaben](direct-data-test-free.tsv) ·
[Häufigkeitsmodelle](direct-data-frequencies.tsv)

## Geschichten

Das einzige geänderte Wort im Eingabepaar ist der Tiername. Im
Test mit vorgegebenem Satzrahmen unterscheiden sich die Eingaben
danach bis zur Verbentscheidung nicht mehr. Die freie Fortsetzung
beginnt bereits nach dem Tier. Das Modell speist jede eigene
Entscheidung wieder ein. Die Grammatikprüfung betrachtet erst das
fertige Ergebnis. Sie erlaubt jeden vollständigen Zwischensatz der
Testwelt und jeden der vier Übergänge, fordert das passende Verb
und prüft Satzabschluss und Ende.

| Verschiedene Folgen | Wiederholungen | NLL | Verbpaare mit Vorgabe / 192 | Verbpaare ohne Schreiben / 192 | Freie Verbpaare / 192 | Gültige freie Paare / 192 | Zwischensätze je Start |
|---:|---:|---:|---:|---:|---:|---:|---|
| 256 | 16 | 0,8082 | 167 | 169 | 184 | 173 | 14, 11, 12 |
| 1.024 | 4 | 0,6757 | 190 | 143 | 192 | 192 | 2, 4, 3 |
| 2.048 | 2 | 0,6514 | 181 | 142 | 187 | 187 | 4, 3, 3 |

Die 192 Bewertungen pro Spalte stammen aus 64 Paaren und drei
Initialisierungen. Es gibt 128 eindeutige Eingaben mit je 16
Vorkommen jedes Tiers. Sämtliche Eingaben einschließlich Tier
fehlen in Training, Validierung und den 320 früheren Testfolgen.
Die verwendeten Wörter und Schablonen sind bekannt. Das Ergebnis
beschreibt die Kombination bekannter Bestandteile. Der beste
Umfang von 1.024 für freie Paare fiel beim Vergleich der drei
Datenmengen auf. Vorab ausgewählt wurden nur die Modellparameter.

Ein frei erzeugtes Paar von Start 13601 mit 1.024 Trainingsfolgen
zeigt, wo die beiden Messungen auseinanderfallen. Der Text bis
einschließlich Tier ist jeweils vorgegeben.

- Ida sitzt auf der Mauer. Draußen ruht ein **Kater**. Auf dem Weg raschelt Laub. Jetzt **miaut** er.
- Ida sitzt auf der Mauer. Draußen ruht ein **Spatz**. Der Himmel färbt sich rot. Sofort **tschilpt** er.

In genau einer von 384 freien Fortsetzungen dieser Variante stimmt
auch die zufällig gezogene komplette Vorlage. Andere gültige
Zwischensätze können ebenso zum Tier passen. Der Rückgang von 190
auf 143 Paare beim Abschalten neuer synaptischer Spuren betrifft
denselben trainierten Graphen ab Sequenzbeginn. Das spricht für eine
funktionale Beteiligung der Kurzzeitplastizität bei diesem Training.
Bei 256 Beispielen tritt der Verlust nicht auf.

## Natürliche Prosa

Die drei Modelle je Zeile sehen dieselben 256 neuen, jeweils 23
BPE-Tokens langen Passagen aus einem anderen Buch. Die NLL wird in
Nats pro Ziel gemittelt. Die Trefferquote zählt, wie oft das Token mit der
höchsten Modellwahrscheinlichkeit mit dem tatsächlichen Ziel übereinstimmt.

| Verschiedene Folgen | NLL direkt | Ohne Schreiben | NLL Bigramm | NLL Unigramm | Treffer direkt | Treffer Bigramm |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4,4735 | 4,4730 | 3,9452 | 4,5767 | 11,58 % | 10,94 % |
| 1.024 | 3,9453 | 3,9451 | 3,7073 | 4,5561 | 13,51 % | 12,04 % |
| 2.048 | 3,9142 | 3,9142 | 3,6028 | 4,5522 | 13,65 % | 12,23 % |

Die direkte Architektur gewinnt 0,5593 Nats, wenn die Zahl
verschiedener Beispiele von 256 auf 2.048 steigt. Das Bigramm liegt
bei 2.048 Beispielen noch um 0,3114 Nats vorn. Ein Modell kann
häufiger richtig liegen und dennoch für die tatsächlich vorkommenden
Tokens im geometrischen Mittel weniger Wahrscheinlichkeit vergeben.
Die Ursache ist mit diesem Vergleich offen. Auch der Effekt der
Kurzzeitplastizität auf den mittleren Buchverlust ist sehr klein.
Ein einzelnes Testbuch mit kurzen Passagen erlaubt keine Aussage
über allgemeine Sprachqualität oder Langzeitkontext.

## Kosten und Reproduktion

Jeder direkte Durchlauf verwendet 90.112 Trainingsziele und 360.448
neuronale Schritte bei 1.000 Zellen, 16.000 Synapsen und 135 festen
Ein- und Ausgabe-IDs. Bei 2.048 verschiedenen Folgen sind es 45.056
einmalig gezählte Trainingspositionen, bei 256 nur 5.632. Die drei
Lernphasen ändern die Lernrate. Um die Datenwirkung zu isolieren,
bleibt der Graph strukturell unverändert. Die Trainingszeiten aller
18 Bestätigungsläufe summieren sich auf 1.685,40 s. Der maximale
Speicher pro Prozess war 28.428 KiB RSS. Die Häufigkeitsmodelle
zählen jede Position einmal und haben einen anderen Rechenaufwand.

Die Befehle setzen die drei lokalen Bücher mit den im Skript
geprüften Dateihashes voraus. Das Validierungsgitter umfasst
weitere 48 Läufe. Der Prüfer vergleicht auch die einzelnen freien
Generierungen. Zeit- und Speichermessungen dürfen abweichen.

```bash
d=docs/benchmarks
python3 -B "$d/tools/test_direct_data.py"
python3 -B "$d/tools/direct_signal.py" --volumes --jobs 10 \
  --archive "$d/direct-data-validation.tsv" --free-archive "$d/direct-data-validation-free.tsv"
python3 -B "$d/tools/direct_signal.py" --jobs 10 \
  --fresh "$d/direct-data-validation.tsv" "$d/direct-data-validation-free.tsv" \
  --archive "$d/direct-data-test.tsv" --free-archive "$d/direct-data-test-free.tsv"
target/release/examples/neural_signal --fresh-frequencies ../../Messungen/token-text/gutenberg-prose \
  | diff -u "$d/direct-data-frequencies.tsv" -
python3 -B "$d/tools/direct_data.py"
```
