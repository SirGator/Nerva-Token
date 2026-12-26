# H82 · Lokale Schreibzeitpunkte bei fortlaufender Berechnung

**Versuchsplan vor der Leistungsmessung.** In [H75–H81](h75.md) war die
Verarbeitung bei identischen Übergängen unabhängig von der Segmentierung.
Bei vier Schreibvorgängen statt einem pro Eingabe fielen schon die
unverzögerten Treffer deutlich ab. Kann das Abklingen lokaler Aktivität
einen sinnvollen Schreibzeitpunkt bestimmen und andere Spuren schützen?

## Eine lokale Hypothese

Jede Quelle $i$ verfolgt nach jedem Rechenschritt die Bewegung ihres
Ausgangs und einen abklingenden Spitzenwert.

$$d_i=|h_i(t)-h_i(t-1)|,\qquad p'_i=\max(d_i,\rho p_i).$$

Eine Bewegung über $\epsilon=10^{-5}$ mit $d_i=p'_i$ aktiviert die
Schreibbereitschaft. Eine bereits bereite Quelle gibt ihre ausgehenden
Synapsen frei, sobald $d_i\leq 0{,}5p'_i$. Dann endet die Bereitschaft.
Die nächste Freigabe erfordert erneute Aktivierung. Der Spitzenwert läuft
weiter. Er beginnt bei null, die Bereitschaft ist anfangs aus.

Jede Quelle hält die eigene Aktivität bei ihrer letzten Schreibung fest,
anfangs die Aktivität beim Start. Die bereits verwendete synaptische
Regel kombiniert diese Referenz mit der aktuellen Zielaktivität und der
vorhandenen Spur. Anschließend wechselt nur die Referenz der schreibenden
Quelle. Die erste Freigabe aus Ruhe mit Referenz null schreibt noch
keinen von null verschiedenen Beitrag. Wir zählen freigegebene und
tatsächlich veränderte Kanten getrennt.

Die **Regel ist vorgegeben**. Welche Quelle wann schreibt, soll aus dem
Aktivitätsverlauf entstehen. Der Detektor hat keinen Zugriff auf Token,
Rolle, Eingabepuls, Uhrphase, Zielantwort oder spätere Aktivität. Er
unterscheidet keine Vorzeichenwechsel bei gleich großen Bewegungen.
Eine Freigabe ist kein direkter Nachweis für die Relevanz eines Reizes.

## Kontrollen

Alle Varianten verwenden `EventStream` mit vier Schritten pro Eingabe
und beobachten am Ende. Der Graph wird nur zwischen unabhängigen
Durchläufen zurückgesetzt. In allen Varianten ist die Retention 1 und
die zusätzliche Schreibdämpfung aus. Nicht beteiligte Spuren sollen
bitgenau erhalten bleiben. Das weicht von der Retention 0,9995 in H75 ab.

| Modus | Schreibzeitpunkt |
|---|---|
| End | Alle Quellen nach Schritt 4, 8, 12, … |
| Half | Alle Quellen nach Schritt 2, 6, 10, …, gleich viele Freigaben wie End |
| Local | Lokale Freigabe mit $\rho=0{,}875$ |
| Late | Dieselbe Entscheidung auf dem eigenen Verlauf, einen Schritt später ausgeführt |
| Fast | Lokale Freigabe mit schnellerem Spitzenzerfall $\rho=0{,}5$ |

Late verwendet die Aktivitäten zum tatsächlichen Schreibzeitpunkt.
Durch Rückkopplung können spätere Entscheidungen abweichen. Am Ende
ausstehende Freigaben werden nicht vorgezogen. Half beginnt mit einem
kürzeren ersten Intervall und endet zwei Schritte nach der letzten
Schreibung. Es wird keine künstliche Ruhe vorangestellt.

Alle fünf Varianten erhalten den Rechteckreiz `[1, 1, 1, 1]` ohne
zusätzliche Hemmung. End und Local werden außerdem im vollständigen
2×2-Vergleich mit dem überlappenden Reiz `[0.5, 0.5, 1, 1, 0.5, 0.5]`
und zusätzlicher präsynaptischer Hemmung 0 oder 0,5 getestet. Die
vorhandenen inhibitorischen Kanten bleiben erhalten. Die drei übrigen
optionalen Übertragungsmechanismen haben Stärke null.

## Budget, Training und Diagnosen

Zehn neue Graphen (11101–11110) mit je 128 Neuronen und 2.048 Kanten.
Die Referenz End mit Rechteckreiz und ohne Zusatzhemmung verwendet
Skala 0,5 als Reserve zum Angleichen schwächerer Schreibungen. Die
anderen Bedingungen passen auf den getrennten H75-Kalibrierbelegungen
einen Faktor pro Graph und Bedingung an. Sechs Iterationen ab 0,5 teilen
den Faktor durch das mittlere Verhältnis der tatsächlichen Schreibmengen
zur Referenz über beide Ablenkungsarten, höchstens bis zur Skala 1.
Gemessen wird $\sum |s'_{ij}-s_{ij}|$ nach Begrenzung auf $[-0{,}9,0{,}9]$.
Ein Scheitern der Mengenkontrolle wird ausgewiesen.

Wir übernehmen die [Aufteilung, die lokale Schreibregel und den
linearen Lesekopf aus H75](h75.md). Der Kopf wird für jede Bedingung
neu auf 2.592 Antworten trainiert. Die zugrunde liegenden Gewichte
bleiben fest. Test je Graph und Bedingung sofort (60 Fälle), nach
64 gemischten und 64 periodischen Schlüsseln (je 120 Fälle).
Ein Fall verlangt die beiden ursprünglichen Antworten und nach einer
Korrektur die richtige geänderte sowie die richtige unbeteiligte Antwort.
Wir prüfen den Erhalt der zweiten Zuordnung vor **und** nach der Korrektur.
Im separaten Paarversuch variiert nur der erste Wert. Wir messen vor
der Abfrage den Abstand der Aktivität und der Synapsenspuren sowie den
korrekten Abruf beider Werte. Die Paardiagnose zählt nicht zum Schreibbudget.

## Entscheidung

Local muss bei Rechteckreiz ohne Zusatzhemmung in **beiden** 64er-
Umgebungen mindestens zwei Prozentpunkte mehr vollständige Fälle als
End, Half und Late lösen. Die Teilquoten für beide ursprünglichen
Antworten, die Korrektur und die durchgehend richtige zweite Antwort
dürfen je höchstens einen Punkt verlieren. Die tatsächliche Schreibmenge
muss jeweils innerhalb von ±10 % der Kontrolle liegen. Alle Vorgaben
müssen gemeinsam auf mindestens acht der zehn Graphen erfüllt sein.

Zusätzlich berichten wir die Einzelvergleiche, die Verteilung der
Freigaben über die vier Phasen, den Einfluss der Zeitskala und je
Schreibverfahren die Wechselwirkung zwischen Überlappung und Hemmung
als Differenz der Hemmungseffekte bei überlappendem und rechteckigem
Reiz. Die Anzahl neuronaler Schritte ist gleich. Die Rechenkosten der
lokalen Entscheidungen und die Anzahl ausgeführter Schreibvorgänge
können sich unterscheiden. Es gibt keine Auswahl anhand der Testwerte
und keine Umstellung der Standardarchitektur.
