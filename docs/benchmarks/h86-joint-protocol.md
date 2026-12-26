# H86 D · Gemeinsames Training unter derselben lokalen Dynamik

**Vor der ersten Messung mit trainiertem Graphen festgelegt.** Ausgangspunkt
ist [H86](h86-protocol.md), Fast mit 128 Neuronen, 48 Trainingsgeschichten
und dem Ausgleich der einzelnen Häufigkeiten (Reweighted). Je Initialisierung
und ausgelassenem Paar startet ein separates Modell. Die übrigen fünf Paare,
die Längen 0, 16, 64 und alle sieben Ziele entsprechen exakt dem Kopftraining
von [H85](h85-transfer-protocol.md). Weder die fehlende Kombination noch
eine Testgeschichte darf die Optimierung beeinflussen.

## Festes Budget

Ein Schritt verarbeitet alle $5(1+2\cdot48)=485$ Trainingsfolgen zusammen.
Pro Folge liegen sieben Verluste am letzten Tick von „Jetzt“ und der sechs
darauf folgenden richtigen Eingabetokens. Wie in H85 gehen die fünf
zulässigen Kombinationen mit Gewichten 3, 3, 4, 1, 1 ein. Das entspricht
8.148 gewichteten Zeilen. Die Berechnung verwendet folgende Zielfunktion
mit $n$ gewichteten Zeilen und standardisierten Netzwerkantworten $z_i$.

$$
J = \frac{1}{2n}\sum_i \|W^\top z_i+b-y_i\|_2^2
  + \frac{10^{-5}}{2}\|W\|_F^2 .
$$

Wir lösen das lineare Ausleseproblem für jeden Graphzustand neu. Am
Optimum verschwinden die direkten Ableitungen nach $W$ und $b$. Für den
Gradienten des optimierten Verlusts nach den Netzwerkantworten bleibt
der Pfad über $z$ einschließlich der gemeinsamen Standardisierung.
Die Gradienten wiederholter Zeilen werden vor der Rückwärtsrechnung
addiert. Der ursprüngliche interne Token-Kopf ist in beiden Bedingungen
ungenutzt. Die hier gelernte Auslese konkurriert über alle 36 Wörter
und Satzzeichen.

Wir legen **drei volle Aktualisierungen** fest. Die Lernraten betragen
0,0001 für Kanten, gemeinsamen Bias und neuronales Gedächtnis sowie
0,001 für Embeddings. Kanten und Embeddings nutzen den vorhandenen
AdamW-Optimierer, die beiden gemeinsamen Zellparameter den bestehenden
SGD-Schritt. Die Architektur, die feste Routingregel, die lokalen
Schwellen und die Schreibkoeffizienten bleiben gleich. Es gibt keine
Auswahl des besten Zwischenschritts oder der Lernraten anhand der Tests.

## Rückwärtsrechnung und Kontrolle

Der Vorwärtslauf verwendet den vorhandenen Aktivitätsstrom. Differenziert
werden die tatsächlichen Schritte einschließlich der Übertragung, des
Lese- und Schreibpfads der Spur und der Aktivität beim vorigen lokalen
Schreibereignis. Die harten Freigabeentscheidungen bleiben auf dem
ausgeführten Zweig fest. An Umschaltpunkten ist die Dynamik nicht glatt.
Wir prüfen den Auslesegradienten mit erneut angepasstem Kopf und die
Netzgradienten bei stabiler Ereignisfolge durch zentrale Differenzen.

Für Schritt 0 und 3 erzeugt das jeweilige Modell alle sechs Fortsetzungen
frei zu denselben 24 Testgeschichten pro Ablenkungsart. Wir trennen die
ausgelassene Kombination von den fünf im Training vorgekommenen Paaren.
Die Folgen des ausgelassenen Paars vor der ersten Änderung müssen
wortgenau mit H85 übereinstimmen. Wir berichten außerdem die Veränderung
von $J$ auf den Trainingsgeschichten. Die Entscheidung aus dem Hauptplan
betrifft einzig den Zugewinn bei den ausgelassenen Paaren nach Schritt 3
mit Balanced. Ein ausbleibender Vorteil begrenzt die Aussage auf dieses
Trainingsbudget und diesen Optimierer.
