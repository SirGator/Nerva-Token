# Die Reihenfolge als eigene Anforderung

Das Netz kann bei neuen Tierkombinationen beide Laute in fester Reihenfolge erzeugen. Es lernt auch die umgekehrte Reihenfolge in einem getrennten Lauf. Bei variabler Frage bleibt die Zuordnung unzuverlässig. Das zeigt ein Vergleich mit exakt denselben beiden Zielverben für jede Zeile jedes Updates.

| Durchgehende Vorgabe im Training | Ganze Antwort bei gleicher Regel /48 | Bei umgekehrter Regel /48 | Beide Fragen richtig /48 |
|---|---:|---:|---:|
| Erst das Tor beschreiben | 29 | 4 | 6 |
| Erst nach dem Tor fragen | 38 | 0 | 0 |
| Zuerst genanntes Tier antwortet zuerst | 44 | 0 | 0 |
| Zuletzt genanntes Tier antwortet zuerst | 46 | 0 | 0 |

Die beiden unteren Zeilen erreichen den [vorab gewählten Diagnosewert](direct-binding-order-protocol.md) von 43. Die Fälle mit gleicher Regel sind unbekannte Kombinationen bekannter Tiere. Zu jedem Fall gibt es eine Gegenfrage über dasselbe Tierpaar. In der ersten Zeile können beide Fragen zur selben Regel gehören, da dort nur die Reihenfolge der Ortsbeschreibungen festliegt.

## Erst vereinfachen, dann beide Reihenfolgen üben

| Erste 756 Updates | Ganze Fortsetzungen /96 | Beide Fragen /48 | Beide Fragen in beiden Beschreibungsfolgen /24 | Verb-NLL |
|---|---:|---:|---:|---:|
| Unbeschränkt, Referenz | 42 | 0 | 0 | 0,727 |
| Erst das Tor beschreiben | 47 | 5 | 0 | 0,505 |
| Erst nach dem Tor fragen | 34 | 1 | 0 | 0,759 |
| Erstes Tier zuerst | 42 | 1 | 0 | 0,699 |
| Letztes Tier zuerst | 42 | 0 | 0 | 0,741 |

Alle fünf Trainingsläufe sehen in der zweiten Hälfte dieselben 756 vollständigen Updates. In der [Referenz](direct-binding-batches.md) war auch die erste Hälfte vollständig gemischt. Der beste gestufte Lauf erfüllt die vorgegebene Hürde von 34 vollständigen Fragepaaren noch nicht. Die Befunde sind explorativ mit Netzwerkstart 14701. Der getrennte Test bleibt geschlossen.

Alle acht neuen CPU-Läufe haben je 453.600 Ziele und 1.360.800 Vorwärtsschritte. Summiert benötigen sie 2.988,54 Prozesslaufsekunden bei maximal 22.804 KiB RSS pro Prozess. Der anschließende [Dauerversuch](direct-binding-practice-protocol.md) prüft, ob der zeitliche Verlauf der Reihenfolge bei längerer Übung weiterhilft.

[Messungen](direct-binding-order/results.tsv) · [Antworten](direct-binding-order/free.tsv) · [Erzeugung und Prüfung](tools/direct_order.py)

~~~bash
python3 -B docs/benchmarks/tools/direct_order.py --jobs 8
python3 -B docs/benchmarks/tools/direct_order.py --report docs/benchmarks/direct-binding-order
~~~
