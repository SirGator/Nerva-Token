# Ergänzende lokale Auswahl von Sensory auf Token übertragen

Die [Bildaufgabe](https://github.com/SirGator/NERVA_Modell/blob/845acfc/research/token_ports/refinement-residual.md)
ergab mit einem lokalen Abzug von 1/16 einen Vorteil beim Einbau vieler
Kontakte zum selben Zeitpunkt. Beide Modelle sollen dafür dieselbe
[Framework-Regel](https://github.com/SirGator/NERVA/blob/7bb5700/src/development/complementary.rs)
nutzen. Bei Token entscheidet die frühe freigesetzte Aktivität einer
möglichen Quelle gemeinsam mit der Abweichung der freien Antwort von
der halben Aktivität des zugehörigen Eingangs beim nächsten Wort.
Die bisherigen Zellparameter, die Regularisierung 0,0001 und die
Lehrsignale bleiben wie bei der Einstellung 60/50/1 im
[Versuch mit Pausen](direct-local-delay.md).

## Entscheidung vor Sichtung der Ergebnisse

20 neue Grundgraphen 16006 bis 16025 mit beiden Zuordnungen.
16 freie Kontaktplätze je Ausgang. Bei gleichzeitiger Auswahl aller
16 im ersten Lernfenster vergleichen wir den Abzug von 1/16 mit
0. In zwei weiteren Varianten bilden sich bis zu vier Kontakte pro
Empfänger alle 128 Epochen mit denselben beiden Abzügen. Die bisherige
Einzelwahl alle 32 Epochen bleibt als Referenz. Die Ausbildung gewährt
höchstens 16 Plätze je Empfänger und 1.024 Epochen. Die Gruppen von
vier und 16 erhalten früher mehr Aktualisierungen pro Kontakt. Nur
Vergleiche bei gleicher Gruppengröße isolieren den Abzug. Wenn weniger
Quellen die lokale Schwelle überschreiten, bleiben Plätze frei.

Für die Prüfung mischen wir 16 Kopien jeder Kombination aus vier
Eingaben und vier Pausenlängen 0, 1, 2 und 4. Fisher-Yates mit SplitMix64
ab 910000 + Grundgraph. Eine fortlaufende Sitzung je Modell und Eingriff,
256 Aufgaben, selbst erzeugte Antwort und selbst erzeugtes Satzende.
Gleichstände und alle danach ausgebliebenen Aufgaben zählen als Fehler.
Die Ausführungsregel bleibt `signed`. Der Lernalgorithmus erhält keine
Auswertung. Wir protokollieren alle Entscheidungen, die Reihenfolge,
alle neuen Kontakte und die Endgewichte.

Hauptvergleich ist der Effekt von 1/16 gegenüber 0 bei gleichzeitiger
Auswahl aller 16. Ein Gewinn erfordert mindestens 512 zusätzliche
vollständige Antworten von 10.240 und positive Differenzen auf mindestens
14 von 20 Grundgraphen. Vorab festgelegtes Qualitätsziel sind 95 %
vollständige Antworten insgesamt sowie bei jedem der vier Abstände.
Wir berichten die Werte auch für vier Kontakte und die Einzelwahl.
Bei der gleichzeitigen Auswahl mit 1/16 testen wir die getrennte
Sperre neu gewachsener erregender und hemmender Kontakte sowie vier
Vertauschungen der hemmenden Quellen. Gleiches Gewinnkriterium von
512 und 14 positiven Graphen gegenüber dem Mittel der Vertauschungen.
Die fünf Zeichen und vier bekannten Eingaben bleiben eine enge Testwelt.
