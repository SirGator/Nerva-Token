# H97 · Reicht es, Gegenbeispiele gemeinsam zu trainieren?

**Für die geprüfte Tieraufgabe reicht die gemeinsame Präsentation im
Batch nicht aus.** Bei keiner der drei Anordnungen traf der native
Fast-Kopf beide Verben eines Testpaars. Damit erreichten 0 von 3
Initialisierungen die vorab festgelegte Verbesserung um vier Paare
gegenüber beiden Kontrollen.

[Versuchsplan](h97-pair-order-protocol.md) ·
[Trainingslauf](../../examples/context_pair_order.rs) ·
[Gemeinsame Sortierregel](../../examples/fast_language/pair_order.rs) ·
[Alle 72 Messpunkte](h97-pair-order.tsv)

## Dieselben Geschichten, andere Batches

Je zwei Geschichten unterscheiden sich nur bei Tier und Verb.
Acht Tokens liegen dazwischen. Die Reihenfolge der 256 Geschichten
wird zu Beginn jeder Epoche wie in [H95](h95.md) gemischt. Fisher-Yates
verwendet einen fortlaufenden SplitMix64-Strom ab Seed 94100. Jede
neue Epoche beginnt mit der vorigen Permutation vor der Gruppierung.

| Arm | Erstes Update | Zweites Update | Gemeinsam trainierte Paare je Lauf |
|---|---|---|---:|
| Shuffle | Vier Geschichten in gemischter Reihenfolge | Nächste vier | 22/2.048 |
| Paired | A1 A2 B1 B2 | C1 C2 D1 D2 | 2.048/2.048 |
| Split | A1 B1 C1 D1 | A2 B2 C2 D2 | 0/2.048 |

A bis D bezeichnen vier Paare in der Reihenfolge ihres ersten
Auftretens im Shuffle. Die 1 steht für die zuerst erschienene Variante.
Bei Paired und Split stimmen die acht Geschichten jedes Doppelupdates
exakt überein. Das Training jeder Geschichte beginnt mit leeren
Spuren. Ein Update verwendet den mittleren Vorhersageverlust über
alle 88 Zielübergänge des Viererbatches. Innerhalb des Batches
bleiben die Gewichte bis zur gemeinsamen Aktualisierung gleich.

Je Arm und Seed ergeben 16 Epochen mit 1.024 Updates insgesamt 90.112
Trainingsziele. Der Versuch verwendet den Fast-Graphen mit 1.000
Neuronen, vier Ticks und 16.000 Kanten. Für Shuffle stimmen die
Verluste und sämtliche bereits erfassten Trefferzahlen an allen 24
Prüfpunkten exakt mit den [H95-Verlusten](h95-weighted.tsv) und
[H95-Paarzahlen](h95-pairs.tsv) bei Gewicht eins überein.

## Ergebnisse auf anderen Satzkombinationen

Die Tabelle bündelt die Seeds 13501–13503 auf denselben 64
Testgeschichten. Die Entscheidung erfolgt über alle 135 Wörter bei
korrektem Präfix. Eine Beschränkung auf die acht Tierverben ergibt
dieselben Einzeltrefferzahlen.

| Arm | Nats je Ziel | Verben richtig | Paare vollständig | Antwort wechselt | Richtiges Verb in beiden Varianten bevorzugt |
|---|---:|---:|---:|---:|---:|
| Shuffle | 0,71979 | 24/192 | 0/96 | 0/96 | 0/96 |
| Paired | 0,75346 | 22/192 | 0/96 | 1/96 | 2/96 |
| Split | 0,75207 | 21/192 | 0/96 | 1/96 | 0/96 |

Die letzte Spalte prüft, ob für beide Varianten das passende Verb
jeweils einen höheren Score erhält als das Verb der anderen Variante.
Ein drittes Wort kann weiterhin gewinnen. Beide Erfolge bei Paired
stammen aus Seed 13503.

Als zusätzliche Diagnose betrachten wir den mittleren Score des
richtigen Verbs abzüglich des Gegenverbs. Wenn beide Varianten
denselben Scorevektor erhalten, heben sich ihre Differenzen auf.
Bei Paired ist dieser Mittelwert in allen drei Initialisierungen
größer als bei den beiden anderen Anordnungen. Er beträgt über die
Seeds 0,00732 gegenüber 0,00653 bei Shuffle und 0,00572 bei Split.
Schalten wir die Schreibung für den gesamten Test bei unveränderten
Gewichten aus, liegen die Beträge aller drei Mittelwerte unter
0,000001. Auch dabei gelingt kein vollständiges Paar.

Die kleine Verschiebung der Scores zeigt eine Reaktion auf den
Hinweis. Die gemeinsame Präsentation führt unter dieser Lernregel
selten zu einer anderen Wortwahl. Das Ergebnis gilt für den
ungewichteten Sprachverlust und das feste Trainingsbudget.

## Reproduktion

```bash
python3 -B docs/benchmarks/tools/h97_pair_order.py docs/benchmarks/h97-pair-order.tsv
python3 -B -m unittest discover -s docs/benchmarks/tools -p test_h97_pair_order.py
JOBS=9 bash docs/benchmarks/tools/h97_pair_order_reproduce.sh
```

Der letzte Befehl prüft die Korpusaufteilung und die Reihenfolge
jeder Epoche, trainiert die neun Modelle und vergleicht die
Messdatei byteweise mit dem Archiv.
