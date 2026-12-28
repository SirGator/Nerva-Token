# Wie wahrscheinlich ist eine vollständige Fortsetzung?

Die [größere Quellmenge](direct-local-pool.md) liefert fast immer
den richtigen ersten Platz ab Tier und Modalverb. Ein hoher mittlerer
Verbverlust und der geringe Effekt der I-Vertauschung lassen zwei
Fragen offen. Wie viel Wahrscheinlichkeit tragen gültige Folgen ab dem
Tiernamen? Verbessert die konkrete Wahl der hemmenden Quellen diese
Verteilung, wenn sich die erste Wahl kaum ändert?

## Feste Trainingsbedingungen und ein gemeinsamer Skalar

Wir verwenden 214 mögliche Quellen und 16 freie Kontakte je Ausgang.
Lang mit c = 0,5 und 256 Durchgängen bleibt die Referenz. Kurz mit
c = 1 und 64 Durchgängen löste auf den vorigen Entwicklungsgraphen
ebenso viele Beispiele. Dieser Vergleich verändert zwei Faktoren.
Daher messen wir zusätzlich c = 0,5 bei 64 sowie c = 1 bei 256.

Die unveränderte native Temperatur der direkten Ausgänge beträgt
0,125. Wir prüfen genau einen gemeinsamen Faktor beim Ziehen aus
den 21 Ausgängen. Entwicklung 15696 bis 15700. Wir wählen für jede
der vier Bedingungen den Faktor aus 1, 0,75, 0,5, 0,375, 0,25,
0,1875, 0,125, 0,09375, 0,0625, 0,046875 und 0,03125 mit geringster
mittlerer NLL über die drei Übergänge der 24 geübten Sätze beider
Zuordnungen. Gleichstand bevorzugt den größeren Faktor. Keine Anpassung
an einzelne Graphen, Wörter oder Satzpositionen. Die Reihenfolge
der Logits und die Dynamik bei gleicher Eingabe bleiben erhalten.

## Unabhängige Prüfung und Eingriffe

15701 bis 15720 mit beiden Zuordnungen pro Start. Bei der langen
Referenz wiederholen wir alle [Eingriffe](direct-local-transfer-protocol.md)
einschließlich der vier Vertauschungen mit ihrem unveränderten
Temperaturfaktor. Jeder Graph liefert auf jeden vorgegebenen Anfang
seine **vollständige** Verteilung. Für jeden Tiernamen summieren wir
über die vier disjunkten Möglichkeiten

    P(Modalverb | Tier) · P(Verb | Tier, Modalverb) · P(Punkt | Tier, Modalverb, Verb).

Das ist die Wahrscheinlichkeit beim freien Ziehen. Der Nenner jedes
Faktors enthält alle 21 Ausgänge. Die vier Terme werden allein für
die Auswertung gemessen. Keine Maske, kein Rücksetzen innerhalb des
Satzes. Zusätzlich berichten wir die Wahrscheinlichkeit von Verb und
Punkt bei vorgegebenem unbekanntem Anfang, den mittleren Verbverlust
und den Anteil der vier Modalverben nach dem Tiernamen. Die Zahl der
vollständigen greedy gelösten Paare auf unbekannten Anfängen bleibt
Kontrolle. Den Hauptlauf prüfen wir auch durch direkte Stichproben
auf dem gespeicherten Graphen.

Ziel der langen Referenz sind mindestens 0,70 mittlere Wahrscheinlichkeit
ab Tier und 0,80 ab unbekanntem Anfang. Ein nützlicher Temperatureffekt
erfordert mindestens +0,10 ab Tier und Zuwachs auf mindestens 14 der
20 Graphen. Ein spezifischer I-Effekt erfordert +0,03 ab Tier und
mindestens 14 Siege gegenüber dem Mittel der vier Permutationen.
Ein kurzer Lauf gilt als brauchbar, wenn er beide absoluten Ziele
erreicht und beim ersten Wert höchstens 0,03 hinter der langen
Referenz liegt. Alle Schwellen auf Mittelwerten über beide Wörterbücher.
