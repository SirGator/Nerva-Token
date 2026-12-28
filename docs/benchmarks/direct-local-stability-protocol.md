# Stabile Wechselwirkung auf einem bereits aktiven Graphen

[Die zweite Entscheidung](direct-local-continuity.md) scheitert trotz
guter erster Antworten. Sind schon die inneren Quellen unempfindlich
für die neuen Eingaben? Die Aufzeichnung läuft auf eigenen Kopien
vor oder nach dem Lernen. Sie ändert keine Verbindung.

## Messung

Wie bei der lokalen Regel messen wir die übertragenen Quellaktivitäten
u aller 246 inneren Zellen zum letzten Übergang der zweiten Eingabe.
Wir messen einmal ab Ruhe und einmal nach jedem von vier vorgegebenen
vollständigen ersten Sätzen. Für die passive Messung ist die
Vorgeschichte fest, für die Entscheidungsprüfung wird sie frei erzeugt.

* M₀ ist die quadratische Mittelwurzel der gemischten Komponente
  (u₀₀ − u₀₁ − u₁₀ + u₁₁)/4 ab Ruhe über die Zellen.
* M₁ ist dieselbe Größe nach Mittelung der Quellantworten über die
  vier Vorgeschichten. H ist die quadratische Mittelwurzel der
  Abweichungen zur jeweiligen Antwort ab Ruhe über alle 16 Paare
  und alle Quellen.
* Wir erfassen zusätzlich den Anteil innerer Zellen mit |x| > 0,95
  und die Streuung der vier neuen Antworten bei gleicher Vorgeschichte.
  Diese Messung verlangt keine einzelne Zelle mit trennender Schwelle.

Wir wiederholen die Diagnose auf den trainierten 40 Schaltungen des
letzten Versuchs. Anschließend prüfen wir auf sechs untrainierten
Graphen 15862 bis 15867 alle 252 Kombinationen. Anfangsverstärkung der
festen Eingänge 7, 12 oder 17, der inneren E-Quellen 1 bis 7, der
inneren I-Quellen 7, 12 oder 17, bei 4, 5, 6 oder 8 Ticks. Identische
Übertragung sigmoid(−2 + 16x). Die abgetrennten Ausgänge sind vor
der Bildung stumm. Feste Vorgeschichten verwenden Zuordnung 0.

Für M = min(M₀,M₁) wählen wir nach dem höchsten Median von
M²/(M + H + 0,000001), danach größerem Median M, weniger Ticks,
kleinerer E-Verstärkung, kleinerer I-Verstärkung, schwächerem
Eingang. Der Messwert ist eine Arbeitshypothese für die Nützlichkeit
der Quellen. Es werden nur die gemeinsamen Einstellungen übernommen.

## Prüfung auf 15868 bis 15887

Alte Einstellung (7,7,17,6) und gewählte Einstellung jeweils mit zwei
Rückkopplungsstärken der Ausgabezellen. Der erste Faktor stimmt mit
den inneren E-Quellen überein, der zweite ist eins. Beide sind
positiv. Hauptbedingung ist die gewählte Variante mit unveränderter
Kopplung an die E-Stärke. Bei identischen Einstellungen entfällt
die Wiederholung. Unverändertes Lernen der einzelnen Sätze aus
[der letzten Studie](direct-local-maturation.md). Wir messen die
innere Aktivität vor und nach dem Training sowie die freien Paarfolgen
mit und ohne Neustart. Für die Hauptbedingung wiederholen wir alle
Zustandseingriffe. Die Kriterien aus dem
[Stromversuch](direct-local-continuity-protocol.md) bleiben bestehen.
Für einen Fortschritt gegenüber der alten Einstellung verlangen wir
mindestens 64 zusätzliche Paare und 14 Siege, für eine eigenständige
Rolle schwächerer Rückkopplung dasselbe innerhalb einer Einstellung.
