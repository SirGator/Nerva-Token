# H84 · Kehrt ein alter Wert ohne weiteren Schlüsselreiz zurück?

**Vor der Leistungsmessung festgelegt.** In [H83](h83.md) machte die
erneute Präsentation des ersten Schlüssels den alten Wert nach einem
neuen Reiz wieder besser auslesbar. Kann das Netz diesen Effekt auch
ohne erneute Eingabe erreichen? Wir prüfen, ob der alte Wert wieder für
eine feste Auslese zugänglich wird und der zuletzt eingegebene Wert
dabei erhalten bleibt.

## Ausgangszustand und Zeitachse

Zehn neue Initialisierungen (12101–12110) derselben Ringtopologie mit 128
Neuronen und 2.048 Kanten. Wir verwenden die [gekreuzten H83-Fälle](h83-decode-protocol.md)
mit vier Zuordnungen, 64 gemischten oder periodischen Ablenkungen, dem
ersten Schlüssel und einem Wert. Alle drei alten und alle drei letzten
Werte kommen in jedem Kontext und jeder Rotation vor. Der letzte Wert
bestätigt die Zuordnung in einem Drittel der Fälle. Je Initialisierung
und Ablenkungsart sind es 972 Folgen. Bis einschließlich des letzten
Reizes läuft Fast mit Skala 0,65 und passiver Prognose wie in H83.

Der vierte Schritt des letzten Wertes ist Zeitpunkt 0 (Start). Sein
Eingabepuls ist vollständig abgeklungen. Aufgezeichnet werden weitere
4, 8, 16, 32 und 64 Schritte. Die Uhr läuft weiter. Bei den Kontrollen
mit eingefrorenen Spuren kopieren wir den Zustand einmal je Zweig direkt
bei Start. Der laufende Fast-Zweig behält auch die lokalen Detektoren.
Eine Kontrollkopie dient nur dem Vergleich. Im normalen Lauf werden
weder ein früherer Zustand noch frühere Tokens erneut eingespeist.

| Zweig | Eingang nach Start | Lesen der Spuren | Schreiben | Übertragung |
|---|---|---|---|---|
| Hold | keiner | an | aus | alle Kanten |
| Fast | keiner | an | lokal | alle Kanten |
| Off | keiner | aus | aus | alle Kanten |
| NoInhib | keiner | an | aus | ohne hemmende Kanten |
| NoInhibOff | keiner | aus | aus | ohne hemmende Kanten |
| Isolated | keiner | an | aus | keine Kanten |
| Key | erster Schlüssel | an | aus | alle Kanten |
| Other | zweiter Schlüssel | an | aus | alle Kanten |
| Marker | identischer Abfragemarker 7 | an | aus | alle Kanten |

Die drei externen Kontrollen erhalten nur in den ersten vier Schritten
denselben Rechteckpuls wie beim Präfix, jeweils mit ihrem eigenen
Embedding. Other prüft hier genau einen anderen Schlüssel. Marker gibt
keine Auskunft über den Fall. Kein Kontrollreiz zählt als selbstständige
Reaktivierung. Die Kanalinterventionen skalieren die Amplituden während
der Übertragung. Die vorhandenen Spuren werden erhalten, das neuronale
Eigengedächtnis bleibt auch bei Isolated aktiv. Das Entfernen der Hemmung
verändert zugleich die gesamte übertragene Signalstärke.

## Auslese und Messgrößen

Alle Köpfe nutzen nur die 128 aktuellen Ausgänge. Die drei
Kreuzvalidierungsgruppen aus H83 trennen die 27 Kontexte nach der
Summe ihrer drei übrigen Werte modulo drei. Jede Gruppe enthält
alle Rotationen und Enden eines Kontextes. Pro Graph und Durchgang
trainieren wir ein festes Paar linearer Ridge-Köpfe für alten und
letzten Wert auf den 18 Trainingskontexten, gemeinsam über beide
Ablenkungsarten, Start und sämtliche fünf Zeitpunkte von Hold.
Das sind 7.776 Zeilen pro Kopf. Derselbe Kopf inklusive Normierung
wertet alle Zweige und Zeitpunkte der neun Testkontexte aus. Er erhält
keine Uhr, keinen Schlüssel, keine Fallnummer und keine Rückmeldung
über den Eingriff. Die Ergebnisse wirken nie auf das Netz zurück.

Zusätzlich trainieren wir die Köpfe wie in H83 separat je Messpunkt,
Zweig und Ablenkungsart auf 648 Trainingszeilen. So prüfen wir, ob sich
noch Information linear auslesen lässt, wenn eine eigene Normierung und
Abbildung erlaubt ist. Wir zählen richtige alte, richtige letzte und
gemeinsam richtige Werte. Zufallsreferenzen bei gleichverteiltem Raten
sind ein Drittel pro Wert und ein Neuntel für beide.

Wir messen die quadratische Mittelamplitude aller Ausgänge (RMS).
Als Abstand zwischen Vorgeschichten verwenden wir die RMS-Abweichung
vom Schwerpunkt der drei Verläufe mit exakt gleichem Kontext, gleicher
Rotation und gleichem letzten Wert, aber verschiedenem altem Wert.
Die Normierung erfolgt in beiden Fällen über sämtliche Folgen und
Komponenten. Diese Abstände haben die Einheit der neuronalen Aktivität.
Ein Kopf, der je Zeitpunkt neu normiert, kann noch sehr kleine
Abstände verstärken.

## Entscheidung

Der vorab gewählte Prüfzeitpunkt ist Schritt 16. In **beiden**
Ablenkungsarten muss Hold mit der festen Auslese je Initialisierung

- den alten Wert in mindestens zwei Dritteln der Fälle treffen,
- beim alten Wert mindestens fünf Prozentpunkte über Start und jeweils
  fünf Punkte über Off und Isolated bei Schritt 16 liegen,
- bei beiden Werten gemeinsam mindestens fünf Punkte gegenüber Start
  gewinnen und beim letzten Wert höchstens zwei Punkte verlieren.

Mindestens acht der zehn Initialisierungen müssen alle Anforderungen
zusammen erfüllen. Für Fast berichten wir die gleiche Prüfung ergänzend.
Fast unterscheidet sich von Off und Isolated auch beim Schreiben.
Bei Schritt 16 berichten wir für die alte Information die Wechselwirkung
$(Hold-Off)-(NoInhib-NoInhibOff)$ mit festem und separat trainiertem Kopf.
Die übrigen Zeitpunkte, Abstände und Eingabekontrollen sind diagnostisch.
Es gibt keine Auswahl des besten Zeitpunkts anhand der Testdaten.
