# Die passende Kombination ist oft vorhanden und kommt trotzdem nicht zum Zug

Bei den drei gate27-Netzen führt die *gemeinsame* Wirkung von Tierzuordnung
und Frage in allen 72 Vierergruppen im Mittel in die richtige Richtung.
In 25 Gruppen scheitert mindestens eine der vier ersten Entscheidungen.
Wir nutzen jeweils die Differenz der zwei konkurrierenden neuronalen
Eingänge vor tanh. Die [Ableitung in Lean](https://github.com/SirGator/NERVA_Math/blob/616a05d/src/NERVA/Dynamics/MixedMargin.lean)
bestimmt exakt, welche Stärke der gemeinsamen Wirkung für vier richtige
Rangfolgen erforderlich ist. Die [Auswertungsregel](direct-binding-margin-protocol.md)
unterscheidet fünf einander ausschließende Fälle.

| Training | Spuren | Richtung falsch oder null | Zu hohe Streuung | Grenze verschoben | Anderes Wort | Alle vier richtig |
|---|---|---:|---:|---:|---:|---:|
| mixed | aktiv | 6 | 29 | 20 | 0 | 17 |
| mixed | aus | 11 | 25 | 22 | 0 | 14 |
| gate27 | aktiv | 0 | 8 | 17 | 0 | 47 |
| gate27 | aus | 0 | 7 | 23 | 1 | 41 |

Bei 17 der 25 fehlerhaften gate27-Gruppen lägen die Werte für beide
Antworten weit genug auseinander, wenn man den Mittelpunkt für diese
vier Situationen nachträglich wählen dürfte. Das ist eine Diagnose mit
Kenntnis aller vier Zielwörter. Sie zeigt weder, dass ein einzelner
Bias für alle Kontexte ausreicht, noch dass andere Vokabeln nach einer
solchen Änderung ausgeschlossen blieben. Die Inferenz bleibt unverändert.

Der mittlere gemeinsame Effekt D beträgt 0,44155 gegenüber 0,17440 bei
mixed. Auch die mittleren nötigen Abstände K steigen von 0,26038 auf
0,35278. Ein positiver Mittelwert von D − K bei gate27 kann also mit
einzelnen deutlichen Fehlern einhergehen. Eine analytische Konstruktion
in derselben Lean-Datei zeigt, wie die Differenz zweier gewöhnlicher
tanh-Zellen bei passender Verschaltung trennt, obwohl jede für sich
diese Aufgabe mit einer Schwelle verfehlt.

## Sind dieselben Quellen an beiden Beschreibungsfolgen beteiligt?

Wir wählen zwei innere Neuronen pro Gruppe. Die folgende Rechnung nimmt
ausschließlich ihren gemeinsamen Effekt aus der letzten Übertragung
heraus. Sie zählt danach die Vergleiche der beiden Kandidaten. Der
Ausgangswert mit gate27 und aktiven Spuren beträgt 47 von 72. Die
144 Quellplätze können dieselbe Zelle in verschiedenen Gruppen enthalten.

| Auswahl der Quellen | Übereinstimmungen / 144 | Mittlere Abnahme von D | Vier richtige Rangfolgen / 72 |
|---|---:|---:|---:|
| Größter Beitrag in derselben Gruppe | 144 | 0,14882 | 31 |
| Größter Beitrag in umgekehrter Reihenfolge | 106 | 0,13601 | 32 |
| Höchste mittlere Signalstärke in umgekehrter Reihenfolge | 101 | 0,13489 | 33 |
| Zwei zufällige verbundene Quellen, Mittel über 32 Ziehungen | 3,16 | 0,00474 | 46,63 |

Viele relevante Quellen bleiben bei vertauschter Reihenfolge dieselben.
Die Signalstärke allein liefert in diesem Vergleich fast die gleiche
Wirkung. Der Zufallsvergleich kontrolliert nur die Zahl der Quellen.
Eine spezifische Spezialisierung für die Bindung lässt
sich daraus noch nicht ableiten.

Die Auswertung verwendet die [gespeicherten Messungen der sechs Graphen](direct-binding-selectivity.md)
ohne erneutes Training oder zusätzliche Netzwerkdurchläufe. Die Aussagen
gelten für die erste Verbwahl in den bekannten synthetischen Testfällen.
Die [nächste Untersuchung](direct-binding-tail-protocol.md) verändert
die Zusammenstellung der Beispiele im Fine-Tuning.

[Rohwerte pro Vierergruppe](direct-binding-margin/margins.tsv)

```bash
python3 -B docs/benchmarks/tools/direct_margin.py --recordings /tmp/nv-recordings
python3 -B docs/benchmarks/tools/direct_margin.py --report docs/benchmarks/direct-binding-margin
```
