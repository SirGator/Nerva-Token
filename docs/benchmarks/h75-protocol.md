# H75–H81 · Kontinuierliche kausale Netzwerkdynamik

**Versuchsplan vor der Leistungsmessung.** Die Referenz bleibt erhalten.
Grundlage ist die [Bestandsaufnahme](h75-boundaries.md) nach H70-O.
Ein Token löst einen Eingabereiz aus. Eine Beobachtung darf beliebig oft
erfolgen und verändert weder den Graphen noch die Zeit.

$$
Z_{t+1}=F_\theta(Z_t,X_t),\quad Z_t=(H_t,S_t,A_t,M_t),\quad Y_t=R_\theta(Z_t).
$$

Zum vollständigen Zustand zählen auch laufende Reize, Zeit, Zufallsstrom und
gegebenenfalls der Stand eines Schreibintervalls. Die Buchstaben bezeichnen
neuronale und synaptische Zustände, Anpassung und Modulation, soweit im
gewählten Modell aktiv. Es wird kein zusätzlicher Speicher für Abruf oder
Kontext eingeführt. Wir prüfen diskrete Schritte auf dem vorhandenen Graphen.

## Hypothesen und Grenzen

| ID | Vermutung | Messbarer Vergleich |
|---|---|---|
| H75 | Operationen an Grenzen können relevante Unterschiede zerstören. | A/B müssen bei gleicher Regel übereinstimmen. Eine reine Schleifengrenze darf keinen Vorteil erzeugen. |
| H76 | Fortlaufende Verarbeitung hält aktivierte Pfade funktional stabil. | Abstand zweier Aktivitätsverläufe und richtiger Abruf unter identischer Folge. Der Abstand allein belegt keine Funktion. |
| H77 | Tokenunabhängige Plastizität verringert Interferenz. | C gegen B bei gleichbleibendem Reiz. |
| H78 | Zeitlich verteilte Reize schützen vorhandene Muster. | D und E jeweils gegen C bei gleicher geplanter Reizfläche. |
| H79 | Der aktuelle Zustand kann die Wirkung früherer Ereignisse tragen. | Abruf nach gemeinsamem Suffix und gezieltem Austausch eines früheren Werts. |
| H80 | Adaptive Ausgabezeitpunkte nutzen die interne Dynamik besser. | F gegen C mit derselben Zahl von Schritten. |
| H81 | Vergleichbare Gedächtnisleistung könnte mit weniger Ressourcen erreichbar sein. | Zustand, Schritte, Kantenaktualisierungen und Laufzeit getrennt ausweisen. |

## Eingriffe

Für jedes Ereignis folgen $K$ Schritte. Die neue Schnittstelle erlaubt auch
andere Abstände und leere Schritte. Beobachtet wird einmal bei $K$, außer in F.

| Arm | Ausführung | Schreibung | Reiz pro Ereignis |
|---|---|---|---|
| A | Bisheriges `run_gated_trace_observed` | Am Ende | $K$ Einsen |
| B | Freie Schritte mit weiterlaufender Zeit | Alle $K$ Schritte mit Anfangs- und Endaktivität | Wie A |
| C | Freie Schritte | Jeder Schritt, auch in Pausen | Wie A |
| D | Wie C | Wie C | Erste $\lceil K/2\rceil$ Schritte mit gleicher Gesamtfläche, dann Ruhe |
| E | Wie C | Wie C | Rechteck aus A gefaltet mit zwei gleichen Gewichten im Abstand $\lfloor K/2\rfloor$ |
| F | Wie C | Wie C | Wie C, adaptive Beobachtung |

E trägt einen Reiz in das folgende Intervall. Am Ende einer Messung noch
ausstehende Reizanteile werden nicht vorzeitig abgearbeitet. F liest nach
$K-1$ Schritten, falls die maximale absolute Aktivitätsänderung dann höchstens
dem Median der Kalibrierung entspricht. Sonst liest F nach $K$. Alle Schritte
laufen weiter. F verwendet weder Zielklasse noch spätere Zustände.

Die lokale Regel hat in A/B die Retention 0,9995, in C–F deren $K$-te Wurzel.
Keine zusätzliche Dämpfung. Verglichen wird die Summe der absoluten Additionen
nach Begrenzung gegenüber dem reinen Zerfall. Pro Graph und Reizform starten
wir bei $1/K$ und multiplizieren dreimal mit dem Verhältnis Referenzsumme zu
gemessener Summe, gedeckelt auf 1. Kalibrierung auf 128 separaten Eingaben,
ohne Testantworten. Anschließend bleiben Faktoren und Zeitkriterium fest.
Wir berichten die tatsächliche Abweichung im Test. Bei mehr als 10 % relativ
zur jeweiligen Kontrolle ist der Vergleich hinsichtlich der Schreibmenge
nicht hinreichend kontrolliert. Die gleiche Gesamtsumme garantiert keine
gleichen Einzeländerungen. C–F führen mehr synaptische Updates aus.

## Gedächtnis und Trajektorien

Zehn neue Graphen (10101–10110), je 128 Neuronen, 2.048 Kanten, $K=4$,
vier Schlüssel, drei Werte, ein Marker, Schreibparameter aus H70-G
`[-0.5, 12, 9, 8]`. Wir verwenden die bestehende Aufteilung der 81
Belegungen (54 Training, 12 für Kalibrierung, 15 Test) und vier Rotationen.
Ein gemeinsamer linearer Kopf je Arm und Graph lernt aus den neuronalen
Antworten mit der Ridge-Regel aus H70. Der Graph bleibt während der
Auswertung fest. Es gibt keine Abfrage von Tokenhistorien oder Spurwerten
durch den Kopf.

Wir fragen die ersten beiden präsentierten Zuordnungen einzeln ab, jeweils
vor und nach einer Korrektur der ersten. Der Ersatz ist einer der zwei
anderen Werte. Alle Fortsetzungen durchlaufen denselben Marker und die
jeweilige Abfrage. Die vier Antworten bilden einen Fall. Getrennt messen wir
beide ursprünglichen Antworten, die Korrektur und die weiterhin korrekte
zweite Zuordnung. Trainingslängen 0, 16 und 64. Im Test je zwei gemischte
und zwei periodische Schlüsselfolgen bei 16 und 64, dazu der Sofortabruf.
Ein ergänzender Paarversuch ändert nur den ersten Wert bei identischen
Folgetokens. Wir protokollieren mittlere quadratische Abstände als RMS für
Aktivität und Spur sowie die Quote zweier richtiger, verschiedener Antworten.
Die veränderten Belegungen können im Training vorkommen, diese Diagnose
fließt nicht in die Hauptentscheidung ein.

**Hauptkriterium** pro Vergleich C/B, D/C, E/C und F/C sind mindestens
zwei Prozentpunkte mehr vollständig richtige Fälle nach 64 Fülltokens in
beiden Umgebungen. Der Erhalt beider ursprünglicher Antworten, die Korrektur
und die erhaltene zweite Zuordnung dürfen jeweils höchstens einen Punkt
verlieren. Die Schreibkontrolle muss in beiden Umgebungen greifen.
Erforderlich sind acht von zehn Graphen. Die Fälle teilen Präfixe.
Wir treffen keine Entscheidung aus einem über alle Fälle gepoolten Test.
A/B sind eine harte Implementierungskontrolle, keine Leistungshypothese.

## Sprache und Aufwand

Die eingefrorenen [Medium-Modelle 37 und 91](h70-intrinsic.md) durchlaufen
die [Buchpassagen aus H70-D](h70-local.md) mit denselben Sprachparametern
`[-5, 8, -12, 0]`. Kalibrierung separat ab Token 512 je Buch. Je vier
Passagen von PG55 und PG16 mit 256 Eingaben Vorlauf und 128 Zielen.
Wir messen mittlere negative Log-Wahrscheinlichkeit in Nats bei vorgegebenen
Eingaben. In einer separaten Fortsetzung werden 64 selbst erzeugte Tokens
greedy gewählt. Die Zahl verschiedener Ausgaben ist eine Kollapsdiagnose.
Ein sprachlicher Vorteil erfordert mindestens 0,01 Nats weniger pro Ziel
in allen vier Modell-Buch-Kombinationen bei vergleichbarer Schreibmenge.

Wir zählen neuronale Schritte und synaptische Schreibversuche, messen
die Zeit einer festen CPU-Arbeitslast separat und prüfen den Speicher
des Zustands bei wachsender Lauflänge. Eine Effizienzaussage erfordert
mindestens 10 % weniger Zeit bei höchstens einem Punkt Verlust im
vollständigen Abruf, ohne größeren Zustand und ohne schlechteren Sprachwert.
Alle Aussagen sind auf diese Aufgaben begrenzt. Das Training der Auslese
prüft die Nutzbarkeit der Dynamik. Gemeinsames Training aller neuronalen
Gewichte durch die veränderten Schreibschritte ist eine eigene Frage.
