# Tragen die Synapsenspuren die Zuordnung zwischen Tier und Ort?

Das [Abschalten neuer Spuren](direct-binding-practice.md) verschlechtert
die Generierung. Es verändert zugleich die gesamte Vorgeschichte. Wir
tauschen deshalb zum Zeitpunkt direkt vor der Frage nur die momentanen
Spuren zweier bis dahin ungestörter Verläufe aus.

## Kontrollierter Eingriff

Wir verwenden die sechs eingefrorenen Trainingsläufe der Übungsstudie
und die sieben Läufe der längeren Intervallstudie mit Start 14701,
jeweils auf denselben 96 kurzen Validierungsbeispielen. Pro Eingriff
gibt es 48 Paare aus zwei Ausführungen desselben Graphen. Beide kennen
genau dieselben zwei Tiere und dieselbe erste Frage. Jedes Paar erhält
eine unbehandelte Wiederholung. Der Austausch erfolgt nach der
Beschreibung beider Orte und vor dem ersten Token der Frage.

* Wir vertauschen in den beiden Geschichten nur die Tierwörter.
* In einer zweiten Paarung ändern sich nur die beiden Ortswörter.
* Der Tausch der kompletten Satzreihenfolge lässt die Zuordnung
  zwischen Tier und Ort bestehen und dient als Kontrolle.

Wir übertragen ausschließlich die vorübergehenden synaptischen Spuren
je Kante. Zellzustände, Freisetzungsdetektoren, Zeit, Eingangsreize,
Parameter und Portbelegung müssen unverändert bleiben. Ohne weitere
Rechenschritte dürfen sich die beobachteten Logits nicht ändern.
Nach dem Eingriff verarbeiten beide Netze dieselben drei Fragetokens.
Es gibt keine Zielvorgabe. Wir messen das **erste Verb** und den Abstand
der beiden passenden Verb-Logits. Die unbehandelten Entscheidungen
müssen die ursprünglichen ersten Verben der freien Generierung exakt
reproduzieren.

## Auswertung

Bei widersprechenden Zuordnungen verwenden wir die erste Geschichte
als Bezug A und die zweite als B. Das Kürzel d(X,Y) steht für den
Logit von As Antwort abzüglich des Logits von Bs Antwort mit den
übrigen Zuständen von X und der Spur von Y. Der Gesamtunterschied
beträgt d(A,A) − d(B,B). Wir teilen ihn in zwei mittlere Effekte.

* Spuranteil = [d(A,A) − d(A,B) + d(B,A) − d(B,B)] / 2
* Übriger Anteil = [d(A,A) − d(B,A) + d(A,B) − d(B,B)] / 2

Die Summe muss den Gesamtunterschied ergeben. Beide Terme können
negativ sein. Die Wechselwirkung d(A,A) − d(A,B) − d(B,A) + d(B,B)
berichten wir zusätzlich als mittleren absoluten Wert.

Für jede Paarung zählen wir, wie oft zunächst beide ersten Verben
stimmten. Innerhalb dieser Paare berichten wir, wie oft anschließend
beide Entscheidungen der getauschten Spur folgen, beide der eigenen
Geschichte folgen oder ein anderes Ergebnis eintritt. Bei gleicher
Zuordnung zählt der Erhalt beider richtigen Antworten. Wir berichten
auch die unbedingten Anzahlen und den Einfluss auf alle 96 Entscheidungen.

Eine starke Übertragung im jeweiligen Graphen erfordert je mindestens
zwölf ursprünglich korrekte Paare, bei beiden Konfliktarten in mindestens
zwei Dritteln davon die zwei passenden Spenderantworten und bei gleicher
Zuordnung mindestens 90 % Erhalt. Die Auswertung ist eine mechanistische
Diagnose auf bekannten Validierungsbeispielen. Sie wählt keine neuen
Einstellungen für die unabhängige Prüfung und führt keinen Austausch
während des Modellbetriebs ein.
