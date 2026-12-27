# Direkte Kontextentscheidungen nach Änderung des Trainings

Mit Lernrate 0,004 und trainierbarem Stromoffset je Zelle löst das
direkte Netz **91 von 96 Tierpaaren**. Das setzt voraus, dass es bei
gleichem Präfix bis auf das Tier beide unterschiedlichen Verben aus
allen 135 Möglichkeiten auswählt. Nach dem Tier folgen acht gleiche
Eingaben bis zur Entscheidung. Bei freier Fortsetzung stimmen die
beiden Verben in **88 von 96 Paaren** an der vorgesehenen Position.

[Protokoll](direct-signal-protocol.md) · [Validierung](direct-signal-validation.tsv) ·
[Testdaten](direct-signal-test.tsv) · [Programm](../../examples/neural_signal.rs)

## Getrennte Ziele

Zunächst liefen 16 Einstellungen je Korpus auf Seed 13501.
Das kleinste Mittel der beiden Validierungsverluste ergab sich bei
dreifachen Startgewichten, Temperatur 0,02 und Lernrate 0,004 mit
Einzelbias. Ein zweiter Kandidat fiel durch seine 31 von 32
korrekten Validierungspaaren auf. Vor der Bestätigung legten wir
diese explorative Kontextwahl und die Vergleichsbedingungen fest.

Jeder Testlauf verwendet 1.000 Zellen, 16.000 plastische Kanten,
dieselben festen Tokenports und drei Lernratenphasen ohne Umbau.
Bei Einzelbias lernt die Zelle selbst einen zusätzlichen Eingangsstrom
vor der Tanh-Aktivierung. Das gilt auch für die Eingabe- und
Ausgabezellen. Der Graph lernt aus den gewöhnlichen nächsten Tokens.
Die Verbposition hat dasselbe Gewicht wie jede andere Position.
Der spezifische Aufbau der Trainingsgeschichten und ihre paarweise
Anordnung bleiben Hilfen der Datenorganisation.

| Lernrate | Bias | Startfaktor / Temperatur | Geschichten NLL | Treffer / 4.224 | Verben / 192 | Paare / 96 | Freie Verbpaare / 96 | Prosa NLL | Treffer / 4.224 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0,001 | geteilt | 1 / 0,125 | 4,107 | 768 | 0 | 0 | 0 | 4,537 | 132 |
| 0,001 | einzeln | 1 / 0,125 | 3,652 | 870 | 0 | 0 | 0 | 4,551 | 132 |
| 0,004 | geteilt | 1 / 0,125 | 1,649 | 2.303 | 30 | 2 | 2 | 4,518 | 145 |
| 0,004 | einzeln | 1 / 0,125 | 1,234 | 2.651 | 187 | 91 | 88 | 4,515 | 209 |
| 0,004 | einzeln | 3 / 0,02 | 0,795 | 3.021 | 61 | 5 | 21 | 4,886 | 299 |

NLL in Nats pro Ziel, Mittel über drei Trainingsstarts. Die
Testpassagen sind für alle Starts dieselben. Die vorab gewählte
NLL-Konfiguration gewinnt in jedem Start bei Geschichten mehr als
0,02 Nats gegenüber der ersten Zeile, bei Prosa verliert sie in
jedem Start. Mit 94 von 96 positiven Zuordnungsmargen und nur fünf
richtigen Paaren zeigt sie auch den Unterschied zwischen einer
Verschiebung zugunsten der richtigen Wörter und tatsächlichen Siegern
im Gesamtvokabular. Niedrigere Temperatur beeinflusst im Training
auch die Gradienten. Für einen festen Zustand ändert sie die
Reihenfolge der Ausgabeneuronen mathematisch nicht.

Die [Matrixreferenz](h101-training.md) erreichte 0,701 auf Geschichten
und 4,178 auf Prosa, das [geglättete Bigramm](h101-frequencies.tsv)
1,281 und 3,872. Die direkte Kontextvariante erreicht 4,515 auf
Prosa. Ihr Gewinn gegenüber dem eigenen Startwert ist im ersten Seed
mit 0,015 Nats kleiner als die Schwelle von 0,02. Die Geschichten
und die englische Prosa haben unterschiedliche Tokenisierungen.

## Was trägt den Kontext?

| Seed | Verben / 64 | Paare / 32 | Freie Verbpaare / 32 | Paare ohne Schreibung / 32 | Erlernter Zustandsfaktor |
|---|---:|---:|---:|---:|---:|
| 13501 | 63 | 31 | 30 | 29 | 0,931 |
| 13502 | 64 | 32 | 31 | 31 | 0,966 |
| 13503 | 60 | 28 | 27 | 20 | 0,938 |

Alle drei Starts übertreffen die geforderten 16 vollständigen Paare.
Der gemeinsame Zustandsfaktor beginnt bei 0,3. Ohne Kurzzeitschreibung
im Test bleiben 80 von 96 Paaren richtig. Die NLL steigt von 1,234
auf 1,267. Ein Großteil des gemessenen Effekts bleibt also allein
mit der gelernten rekurrenten Dynamik erhalten. Ob der hohe
Zustandsfaktor dafür nötig ist, bleibt separat zu prüfen.

Bei freier Fortsetzung steuert das Netz ab dem Tier jede Eingabe selbst.
Auch der Zwischen- und Übergangssatz darf sich dadurch zwischen zwei
Tieren unterscheiden. Nur zwei von 192 freien Ausgaben in der
Kontextvariante stimmen vollständig mit dem einen vorgegebenen
Zieltext überein. Der Zwischensatz ist zufällig und deshalb aus der
Eingabe nicht eindeutig bestimmt. Der [H103-Versuch](h103-protocol.md)
prüft, ob alternative Fortsetzungen die Testgrammatik einhalten.

## Reproduktion

Jeder CPU-Prozess trainiert auf 90.112 Zielübergängen in 1.024
Updates mit 360.448 Vorwärtsticks. Die 32 Auswahlläufe benötigten
jeweils 70,6–86,5 Sekunden, die 30 Bestätigungsläufe inklusive
zusätzlicher Tests 69,7–90,9 Sekunden. Die höchste gemessene
Speicherbelegung eines einzelnen Prozesses lag bei 28.132 KiB.
Das Skript prüft die Buchdateien und vergleicht alle Ergebnisspalten
außer Laufzeit und Prozessspeicher. Der Buchordner ist mit
`--books` wählbar.

~~~bash
python3 -B docs/benchmarks/tools/direct_signal.py --archive docs/benchmarks/direct-signal-validation.tsv
python3 -B docs/benchmarks/tools/direct_signal.py --confirm docs/benchmarks/direct-signal-validation.tsv --archive docs/benchmarks/direct-signal-test.tsv
~~~
