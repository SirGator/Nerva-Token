# H70-O · Welcher Eingang trägt zum Vorhersagefehler bei?

[H70-N](h70-prediction.md) zeigte bei einer wiederhergestellten Erwartung
mehr erfolgreiche Korrekturen und mehr Schäden an unbeteiligten
Zuordnungen. Wir prüfen, ob eine Verteilung innerhalb eines Zielneurons
die übrigen Zuordnungen besser schützt. Der Versuch ist ein kontrollierter
Eingriff an einem einzelnen Schreibschritt.

## Lokaler Beitrag

Alle Schritte bis zur Intervention und das Training des Lesekopfs
verwenden Predict aus N. Für ein Zielneuron sind $x_i$ die vorherigen
Eingangsaktivitäten, $b_i$ die bis dahin gelernten Vorhersagekoeffizienten,
$z=\sum_i b_i x_i$ die rohe Erwartung und $y$ die tatsächliche Aktivität.
Wir berechnen für jede Kante mit $c_i=b_i x_i$

$$s_i=|y-\operatorname{clip}(z)|-|y-\operatorname{clip}(z-c_i)|.$$

Clip begrenzt auf $[-1,1]$. Ein positiver Wert bedeutet, dass ohne diesen
Term der absolute Vorhersagefehler kleiner wäre. Dabei bleibt $y$ fest.
Es wird nur ein Term des Prädiktors entfernt. Die tatsächliche Verbindung
bleibt im Graphen. Der Score verwendet keine Tokenrolle, Zielantwort
oder externe Fehlermeldung. Wir prüfen die Hypothese, dass ein größerer
Score einen höheren Anteil der verfügbaren Schreibung erhalten sollte.

## Gleiche Schreibmenge am selben Zustand

Wir berechnen pro Kante die drei möglichen Spuren nach Zerfall und
Begrenzung auf $[-0.9,0.9]$. $D_i$ bezeichnet reine Depression,
$F_i$ die volle F-Regel und $P_i$ den Predict-Schritt aus N mit
gemeinsamem Freigabefaktor je Zielneuron. Sei $w_i=|F_i-D_i|$ und
$a_i=|P_i-D_i|$. Die zusätzliche Schreibung ist $a_i$, ihr Spielraum
in beiden Richtungen ist $\min(a_i,w_i-a_i)$.

Wir gruppieren nach Zielneuron und Vorzeichen von $F_i-D_i$.
Innerhalb einer Gruppe sortieren wir Kanten mit positivem Spielraum
absteigend nach diesem Spielraum, bei Gleichstand nach Kantenindex.
Je zwei Nachbarn bilden ein Paar. Eine einzelne übrige Kante bleibt
unverändert. Bei ungleichen Scores ist der Betrag der Verschiebung

$$\delta=\min(a_1,w_1-a_1,a_2,w_2-a_2).$$

| Arm | Verteilung der zusätzlichen Schreibung |
|---|---|
| Predict | Unverändert wie in N |
| Credit | $\delta$ von der Kante mit kleinerem Score zur Kante mit größerem Score |
| Reverse | Genau die entgegengesetzte Richtung |
| RandomA | Pseudozufällige Richtung pro Paar |
| RandomB | Gegenrichtung zu RandomA |

Bei gleichen Scores bleiben beide Kanten in allen Armen unverändert.
Die Zufallsrichtungen stammen aus SplitMix64 mit reproduzierbarem
Startwert pro Graph und Eingabefall. Beide Kontexte verwenden dieselben
Startwerte. Die vier Eingriffe verschieben bei gleichem Zustand exakt
den gleichen Betrag. Pro Ziel und Vorzeichen bleibt die Summe der
zusätzlichen Schreibbeträge erhalten. Wir prüfen pro Gruppe nach
Rückwandlung in f32 eine maximale absolute Abweichung von $10^{-5}$.
Der Betrag wird nach Spurenbegrenzung gemessen. Spätere Änderungen
am Markertoken sind Teil der Wirkung des Eingriffs.

Pro Ereignistyp protokollieren wir die Zahl der Schritte, aktive Paare,
$\sum a_i$, die einseitig verschobene Menge $\sum\delta$, den
Unterschied der gewichteten Beiträge von Credit gegenüber Reverse
$\sum 2\delta|s_1-s_2|$ und die größte Abweichung der Gruppensummen.
Ein positiver gewichteter Unterschied folgt bereits aus der Regel.
Er ist kein Nachweis einer besseren Gedächtnisleistung.

## Vergleich am festgehaltenen Lesekopf

Zehn neue Graphen (9101–9110) erhalten je einen Predict-Lesekopf mit dem
ersten D216-Plan aus N über 0, 16 und 64 Fülltokens. Wir prüfen sofort,
nach 64 gemischten Schlüsseln (9201–9204) und nach 64 periodischen
Schlüsseln (9301–9304, vier Phasen des Blocks 3, 4, 6, 5). Die
Testbelegungen und die 16 Präsentationsreihenfolgen bleiben wie in N.

**Live** verwendet die durchgehend gelernten Vorhersagekoeffizienten.
**Restore** stellt direkt nach den Fülltokens nur diese Koeffizienten
auf den Stand vor der Ablenkung zurück. Der Eingriff ist wie in N
diagnostisch. Ohne Ablenkung müssen beide Kontexte identisch sein.

Der Graph verarbeitet die ersten Paare, die Füllfolge und den letzten
Schlüssel regulär. Die fünf Arme verzweigen erst nach Berechnung der
neuronalen Aktivität für das zweite Token der letzten Eingabe. Wir
verändern ausschließlich die Spuren dieses einen Schritts. Die
Koeffizienten, die Depression und alle übrigen Zustände sind zum
Verzweigungszeitpunkt identisch. Dann folgen regulär Marker und Abruf.
Dies gilt ebenso für Bestätigung, Ablenkung durch ein Schlüsselpaar und
eine neue Bindung. Vor der letzten Eingabe messen wir die vier Antworten
ohne Umverteilung. Der Zeitpunkt ist Teil des Versuchsaufbaus.

Wie in N erfordern die 960 Fälle je Graph, Folge und Kontext jeweils
20 richtige Antworten für einen Gesamttreffer. Zusätzlich testen wir
240 neue Bindungen. Wir zählen auch einzeln die gegenüber Predict
gewonnenen und verlorenen vollständigen Fälle desselben Präfixes.

## Entscheidung

Pro Graph, Kontext und Art der Ablenkung mitteln wir über vier Folgen.
Credit muss die Gesamttrefferquote von Predict, von Reverse und vom
Mittel der beiden zufälligen Richtungen jeweils um mindestens zwei
Prozentpunkte übertreffen. Bei beiden Korrekturen, den sechs übrigen
Antworten, Bestätigung, Ablenkung und neuer Bindung darf jede Quote
höchstens einen Prozentpunkt unter Predict liegen. Erforderlich sind
acht von zehn Graphen, für jede Umgebung und jeden Kontext getrennt.
Live ist der Hauptversuch. Restore ist eine Diagnose mit externer
Hilfe. Der Soforttest dient der Einordnung. Wir wählen keine Parameter
anhand dieser Ergebnisse.
