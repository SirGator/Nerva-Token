# Wann hilft der Vergleich zweier Verben beim Korrigieren einer Anweisung?

Die 80 zusätzlichen Trainingsläufe erklären die Schwankung zwischen
[zwei früheren Serien](dialog-words-rule-replay.md) nur zum Teil.
Das Anfangsnetz samt Entwicklungszufall trägt in der Summe mehr zum
Unterschied bei. **Welcher Faktor überwiegt, bleibt offen.** Der
[vorab bestimmte Bereich](dialog-words-rule-factors-protocol.md) für
die Differenz der Beiträge umfasst null. Bei 15 der 20 Blöcke
ändert sich die Wirkung eines Faktorwechsels deutlich mit dem anderen.

## Ergebnisse auf denselben Aufgaben

Jede Zeile fasst 20 Kombinationen aus Netz und Übungsplan zusammen.
Pro Kombination trainierten wir ein Netz mit und eines ohne
zusätzlichen Vergleich von „Gib“ und „Lass“. Eine Korrekturgruppe
verlangt sämtliche Wechsel zwischen vier Anweisungen zu allen drei
Abständen. A und D sind die schon bekannten Ergebnisse. Bei B und C
haben wir die beiden Faktoren gekreuzt. Jede Übungsfolge umfasst auch
die dazugehörige Prüfmenge.

| Netz | Erfahrung | Ohne /1.440 | Mit /1.440 | Gewinn | Achtergruppen ohne → mit /2.880 | Einzelgruppen ohne → mit /240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 (A) | 684 | 1.214 | +530 | 1.536 → 2.526 | 202 → 239 |
| 1 | 2 (B) | 597 | 1.123 | +526 | 1.526 → 2.436 | 205 → 240 |
| 2 | 1 (C) | 460 | 776 | +316 | 1.721 → 2.550 | 216 → 230 |
| 2 | 2 (D) | 762 | 883 | +121 | 2.053 → 2.182 | 237 → 230 |

Die beiden Beiträge zum Unterschied von 409 Korrekturgruppen
betragen G = 309,5 für das Netz und E = 99,5 für die Erfahrung.
Beim erneuten Ziehen von 20 ganzen Blöcken ergeben sich für
G − E = 210 über 20.000 Stichproben die mittleren 95 % von −228
bis +666 Gruppen. Die mittlere Wirkung über alle Kombinationen
und die Zuordnung der Schwankung sind verschiedene Fragen.

## Wie stabil ist der Gewinn?

| Größe | Summe | Summe der Beträge | Summe der Quadrate |
| --- | ---: | ---: | ---: |
| Netz G | 309,5 | 546,5 | 25.362,25 |
| Erfahrung E | 99,5 | 482,5 | 16.184,25 |
| Wechselwirkung I | −95,5 | 658,5 | 28.009,25 |

In 15 Blöcken erreicht der Betrag von I mindestens 24. Zum
Beispiel gewinnt Netz 16997 bei beiden Übungsplänen jeweils 72
Gruppen. Netz 17017 verliert unter dem ersten Plan 72, beim zweiten
bleibt der Wert gleich. Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/eefbf7a/docs/crossed-learning.md)
erklärt, wie sich die drei Quadratsummen zur Streuung innerhalb der
Blöcke addieren. Die Quadratsummen und folgende Zählung haben wir
erst nach der Hauptauswertung ergänzt.

* In 37 Kombinationen hilft der Vergleich, in 37 ändert sich die
  Gruppenzahl nicht, in sechs schadet er. Gleiche Gruppenzahlen
  lassen Verschiebungen zwischen Einzelfällen zu.
* Von 40 Netzwerten profitieren sieben bei beiden Übungsplänen.
  Drei gewinnen in beiden Fällen mindestens 24 Gruppen. Vier
  wechseln zwischen positivem und negativem Effekt.
* Von 40 Erfahrungswerten profitieren acht mit beiden Netzwerten.
  Zwei gewinnen in beiden Fällen mindestens 24 Gruppen.

Damit ist der mittlere Gewinn von 1.493 Gruppen bei 5.760 möglichen
kein zuverlässiger Indikator für einen bestimmten Trainingslauf.
Die Zerlegung trennt Startgewichte, Verschaltung und spätere
Synapsenbildung innerhalb des Netzwerts noch nicht.

## Aufwand und Kontrolle

80 neue Trainingsläufe, 10.990,020 CPU-Sekunden. Dazu 50,877
für die Einzelprüfungen, 3,484 für Exporte und 2.006,218 für
laufende Dialoge. Der größte Prozess belegte 100.848 KiB.
Das Prüfprogramm vergleicht auch die Identität der Programme, der
festen Tokenports, der Fragen, Zeitpläne und Trainingszeilen.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_rule_factors.py" "$d/dialog-words/rule-factors.json.gz"
~~~

[Archiv](dialog-words/rule-factors.json.gz) · [Prüfung](tools/dialog_word_rule_factors.py) · [Tests](tools/test_dialog_word_rule_factors.py)
