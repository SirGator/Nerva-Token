# H83 · Sind die beiden Werte im Muster noch unterscheidbar?

**Explorative Anschlussdiagnose nach der [Hauptmessung](h83.tsv).**
Ein fast gleicher mittlerer Schreibfaktor bei Korrektur und Bestätigung
lässt offen, wie viel Information noch im ganzen Muster steckt.
Wir trennen die Fragen, ob zwei Werte ablesbar sind und ob ihr
Unterschied direkt linear ablesbar ist. Keine neue Modellentscheidung.

## Gekreuzte Bedingungen

Dieselben zehn festen Graphen laufen mit der lokalen Regel Fast im
Beobachtungsmodus. Wir setzen die Schreibskala vorab auf 0,65 wie im
[H82-Beispiel](h82.md), damit für diesen Test keiner der 81 Wertevektoren
zur Kalibrierung gebraucht wird. Die Schätzung wirkt sich auf keine
Schreibung aus. Alle Eingaben folgen regelmäßig mit vier Schritten Abstand.

Für jede der vier zyklischen Schlüsselreihenfolgen variieren wir die
drei übrigen Werte vollständig ($3^3=27$ Kontexte). Für jeden Kontext
kombinieren wir alle drei alten Werte der ersten Zuordnung mit allen drei
abschließend gezeigten Werten. Nach den vier Paaren folgen entweder
keine Ablenkungen, 64 gemischte oder 64 periodische Schlüssel. Für
Kontext $(a,b,c)$ verwenden wir die H82-Folgen mit Seed $11800+a+3b+9c$.
Dann folgen der erste Schlüssel und der abschließende Wert. Die zehn
Graphen sehen in jeder Umgebung jeweils 972 Folgen. Davon sind 324
Bestätigungen und 648 Korrekturen. Weder der alte noch der letzte Wert
allein kann beide Klassen unterscheiden.

## Was wird ausgelesen?

| Merkmal | Zeitpunkt |
|---|---|
| Before | Neuronale Ausgänge nach dem letzten Schlüssel, vor dem letzten Wert |
| After | Neuronale Ausgänge nach dem letzten Wert |
| Gains | Zuletzt gemerkter Vorschlag $q$ jeder Quelle nach dem letzten Wert |

Jeder Vektor hat 128 Komponenten. Gains umfasst auch Quellen, die während
des Wertes keine Synapse freigeben. Es ist eine Messung des Schätzers.
Die reguläre Modellausgabe hat keinen Zugriff auf diese Faktoren.

Die Kreuzvalidierung trennt Kontexte nach $(a+b+c)\bmod 3$. Pro Durchgang
dienen 18 Kontexte zum Training und neun zum Test. Alle Kombinationen
der beiden Werte und alle vier Schlüsselreihenfolgen eines Kontextes
bleiben in derselben Gruppe. Der Kontext bezieht sich auf die Reihenfolge
der Präsentation. Ein Testfall kann einer anderen Reihenfolge derselben
physischen Zuordnung im Training entsprechen.

Pro Graph, Umgebung, Durchgang und Merkmal passen wir die bestehende
standardisierte Ridge-Auslese getrennt für den alten und den letzten
Wert an. Wir vergleichen zwei Diagnosen auf demselben Merkmal.

- **Direkt** lernt ein weiterer linearer Kopf die binäre Entscheidung.
  Bestätigungen werden im Training doppelt gewichtet, indem wir die
  Beispiele duplizieren. Nur die beiden zugehörigen Scores zählen.
- **Vergleich** prüft außerhalb des Netzes, ob die zwei vorhergesagten
  Werte gleich sind. Kein wahrer Wert geht in diesen Vergleich ein.
  Diese Auswertung hat zwei Mehrklassenköpfe und einen vorgegebenen
  Vergleich. Sie ist eine Diagnose möglicher Information, kein fairer
  Effizienzvergleich mit dem binären Kopf.

Für beide berichten wir die Trefferquote pro Klasse und deren Mittel.
Die Referenz beträgt 50 %, bei drei Werten 33,33 %. Jede Before-Messung
muss für alle drei künftigen Werte identisch sein. Dadurch ergeben
sich für den letzten Wert und die ausgeglichene Klassifikation exakt
die jeweiligen Referenzwerte. Die Köpfe werden nur für diese Diagnose
trainiert. Weder Entscheidungen noch Zielwerte fließen zurück ins Netz.
