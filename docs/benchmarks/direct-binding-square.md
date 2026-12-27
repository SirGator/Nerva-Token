# Die Nachfrage verändert die Ausgabe, die Zuordnung gelingt kaum

Vier eingefrorene Graphen sahen je 96 Szenen in vier Varianten.
Alle 768 ersten Entscheidungen der ursprünglichen Nachfragepaare
stimmen mit den [gespeicherten Fortsetzungen](direct-binding-period.md)
überein. Bei allen vier Modellen beeinflussen sowohl der vertauschte
Ort im ersten Abschnitt als auch die Nachfrage den Logitvektor.
**Kein Graph löst für eine Szene alle vier Varianten zugleich.**

| Schritte | Passender Tierlaut aus beiden Möglichkeiten von 192 | Andere Wahl bei neuer Frage von 96 | Beide ersten Verben richtig von 96 | J positiv von 96 | Mittel J | Mittlerer Betrag von J |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 192 | 6 | 3 | 44 | 0,00044 | 0,01410 |
| 3 | 192 | 2 | 2 | 43 | 0,00162 | 0,04177 |
| 4 | 158 | 5 | 1 | 55 | 0,01396 | 0,03987 |
| 6 | 124 | 14 | 2 | 65 | 0,06961 | 0,11994 |

Die ersten drei Messspalten betreffen nur die ursprünglichen Präfixe.
Die erste zählt den Laut eines der beiden genannten Tiere unabhängig vom
erfragten Ort. Die dritte betrachtet ausschließlich das erste Verb
beider Nachfragen. Bei der strengeren Bewertung vollständiger
Fortsetzungen können weitere Fehler hinzukommen.

## Zwei Faktoren trennen

Das [Protokoll](direct-binding-square-protocol.md) definiert J als
Wechselwirkung der beiden Ortsangaben mit der Nachfrage, gemessen
an der Differenz der Logits der zwei richtigen Tiere. Die folgenden
Werte sind mittlere quadratische Mittelwerte der zentrierten
Logitänderung über alle 109 Ausgabeneuronen. Wir bilden den RMS je
Paar und mitteln anschließend über beide Richtungen und alle Szenen.

| Schritte | Nachfrage geändert | Zuordnung geändert | Zuordnung nach Löschen der Spuren | Zuordnung nach Löschen der Zellaktivität |
|---:|---:|---:|---:|---:|
| 2 | 0,3940 | 0,3126 | 0,2515 | 0,1193 |
| 3 | 0,8177 | 0,5070 | 0,3874 | 0,1809 |
| 4 | 0,8540 | 0,3579 | 0,2603 | 0,1244 |
| 6 | 1,0461 | 0,4423 | 0,3054 | 0,2315 |

Nach gemeinsamer Löschung verschwindet die Wirkung der früheren
Ortszuordnung exakt. Bei drei Schritten lässt die isolierte Löschung
der Spuren die Auswahl eines der zwei beteiligten Tiere in 192 von
192 Fällen intakt. Nach Löschen der Zellaktivität und der lokalen
Freigabedetektoren sind es 30. Das Löschen erfolgt unmittelbar vor
„Vom“. Die untersuchten Zustände können sich bis zur Ausgabe erneut
gegenseitig beeinflussen.

Bei sechs Schritten fällt das mittlere J nach Löschen der Spuren
von 0,06961 auf 0,00561. Nach Löschen der Zellen verbleiben 0,06905,
obwohl nur 32 von 192 Ausgaben überhaupt zu einem der Tiere passen.
Der korrekte Unterschied im Mittel und eine richtige Entscheidung
gegenüber allen Rivalen sind verschiedene Kriterien. Die Diagnose
gilt für einen Trainingsstart. Sie motiviert ein Training an echten
Vierergruppen und liefert noch keinen Beleg für dessen Nutzen.

## Reproduktion

Jeder CPU-Prozess lud einen eingefrorenen Graphen, die Schrittzahl
und die Reihenfolge der 109 Wörter aus demselben Archiv. Die vier
Prozesse liefen parallel insgesamt 63,02 Prozesslaufsekunden bei
maximal 21.788 KiB RSS je Prozess. Der Bericht kontrolliert auch
die unveränderten Antworten und das vollständige Verschwinden der
früheren Zuordnungswirkung nach gemeinsamer Löschung.

~~~bash
python3 -B docs/benchmarks/tools/direct_square.py --report docs/benchmarks/direct-binding-square.tsv
~~~

Zum Neumessen vier Archive der Folge kurz vor lang in aufsteigender
Schrittzahl als Argumente von `--models` übergeben. Die
[Einzelmessungen](direct-binding-square.tsv) enthalten deren Prüfsummen,
alle vier Entscheidungen, Logitdifferenzen und Rechenzeiten.

## Mathematische Grenze

Das [allgemeine Modell in Lean](https://github.com/SirGator/NERVA_Math/blob/a157785/src/NERVA/Dynamics/Interaction.lean)
zeigt, wie additive Einflüsse der beiden Faktoren und beliebige
gemeinsame Verschiebungen der Ausgabewerte aus J herausfallen.
Ein gleich großer Vorsprung m bei allen vier Entscheidungen setzt
J ≥ 4m voraus. Bei J ≤ 0 und positiver Temperatur ist das
[Produkt der vier richtigen Wahrscheinlichkeiten](https://github.com/SirGator/NERVA_Math/blob/a157785/Token/Stability/AssignmentSquare.lean)
höchstens 1/16. Die Aussage gilt für die vier Einzelverteilungen.
Sie erfordert keine statistische Unabhängigkeit der Geschichten.
