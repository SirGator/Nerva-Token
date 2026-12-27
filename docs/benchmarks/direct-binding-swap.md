# Wie viel von der Ortsentscheidung tragen die aktuellen Synapsenspuren?

Beim [Training in Ortsblöcken](direct-binding-blocks.md) beantwortete
der ausgewählte Graph 40 von 48 Fragepaaren vollständig richtig.
Ohne synaptisches Schreiben ab dem ersten Wort gelangen ihm nur drei.
Tauscht man die entstandenen Spuren **erst unmittelbar vor der Frage**,
folgen die beiden ersten Verben jedoch selten der jeweils anderen Szene.
In keinem der 13 eingefrorenen Graphen erfüllte der Austausch die
[vorab festgelegten Kriterien](direct-binding-swap-protocol.md) für
eine starke Übertragung.

## Was ändert der Tausch?

Alle Ergebnisse stammen von Start 14701 auf denselben 96 kurzen
Validierungsszenen. Vor der Frage standen die beiden Tiere an
unterschiedlichen Orten. Zwei Läufe desselben Graphen tauschten nach
13 Eingaben einschließlich des Startsymbols nur die kurzlebigen
Kantenzustände. Die Aktivität, die lokalen Detektoren und die Zeit liefen
unverändert weiter. Die Logits direkt beim Eingriff blieben identisch.
Dann folgten drei identische Fragewörter. Die unbehandelten Läufe
reproduzierten alle ursprünglichen ersten Verben.

Die Tabelle zählt nur das **erste Verb**. Pro Zeile gibt es 48 Paare.
In den letzten drei Spalten betrachten wir nur Paare, bei denen zuvor
beide ersten Verben richtig waren.

| Training | Unterschiede zwischen den Szenen | Veränderte Einzelantworten von 96 | Vorher beide richtig | Beide folgen dem Spender | Beide bleiben richtig | Übrige |
|---|---|---:|---:|---:|---:|---:|
| blocks, 6.048 Updates | Tierwörter | 6 | 41 | 0 | 35 | 6 |
| blocks | Ortswörter | 3 | 37 | 0 | 35 | 2 |
| gate27, 12.096 Updates | Tierwörter | 10 | 42 | 1 | 36 | 5 |
| gate27 | Ortswörter | 7 | 41 | 0 | 34 | 7 |

Wird bei unveränderter Zuordnung die Satzreihenfolge vertauscht,
bleiben bei blocks 32 von 37 zuvor richtigen Paaren richtig, bei gate27
33 von 41. Auch in dieser Kontrolle wirkt sich der Eingriff aus.

## Zerlegung der Wirkung

Die erste Szene verlangt das Verb A, die zweite B. Wir betrachten den
Abstand zwischen ihren Logits auf allen Paaren. Die Effekte der Spuren
und des übrigen Zustands sind jeweils über beide Einstellungen der
anderen Komponente gemittelt. Die letzte Spalte misst, wie stark der
Spureneffekt vom übrigen Zustand abhängt.

| Training | Tausch | Gesamtkontrast | Spur | Übriger Zustand | Mittlere absolute Wechselwirkung |
|---|---|---:|---:|---:|---:|
| blocks | Tiere | 8,1968 | 0,2286 | 7,9682 | 1,6403 |
| blocks | Orte | 8,1968 | 0,2166 | 7,9802 | 1,4971 |
| gate27 | Tiere | 8,9842 | 0,4947 | 8,4895 | 1,6717 |
| gate27 | Orte | 8,9842 | 0,4458 | 8,5384 | 1,4537 |

[Interaction.lean](https://github.com/SirGator/NERVA_Math/blob/a6b6dbb/src/NERVA/Dynamics/Interaction.lean)
beweist die Addition der beiden mittleren Effekte zum Gesamtkontrast
und verknüpft den Spenderwechsel mit den beiden Entscheidungsmargen.
Die Zerlegung gilt auch bei wechselndem Vorzeichen. Sie liefert keine
Prozentanteile gespeicherter Information. Eine positive Marge gegenüber
dem jeweils anderen Verb reicht außerdem noch nicht für einen Sieg
gegen sämtliche 109 Ausgänge.

Die Daten sind mit einer frühen Wirkung der Schreibvorgänge auf spätere
Zellzustände vereinbar. Der Austausch lässt diese Wirkung bestehen.
Wie sie zeitlich entsteht und welche Rolle die Detektoren spielen,
bleibt offen. Die Eingriffe sind ausschließlich Diagnosefunktionen.

## Nachvollziehen

Die Prüfung vergleicht auch die Prüfsummen der Graphen mit der
eingefrorenen Wiederholung. Die CPU-Prozesse benötigten summiert 22,60 s
für die sechs und 24,17 s für die sieben Graphen, bei höchstens
27.304 bzw. 27.316 KiB RSS pro Prozess.

```sh
python3 -B docs/benchmarks/tools/direct_binding_swap.py \
  --report docs/benchmarks/direct-binding-swap/practice/results.tsv
python3 -B docs/benchmarks/tools/direct_binding_swap.py \
  --training docs/benchmarks/direct-binding-blocks \
  --report docs/benchmarks/direct-binding-swap/interval/results.tsv
```

Mit `--models VERZEICHNIS` anstelle von `--report DATEI` werden die
Graphen der jeweiligen Übungsstudie neu ausgewertet. Die Rohwerte und
Zusammenfassungen liegen unter [practice](direct-binding-swap/practice)
und [interval](direct-binding-swap/interval).
