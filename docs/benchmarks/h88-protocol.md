# H88 · Ändert die Reihenfolge der Trainingsbeispiele den Transfer?

**Vor den zehn Messläufen festgelegt.** Wir ändern die Reihenfolge
von Mini-Batches im [gemeinsamen Training von H86 D](h86-joint-protocol.md).
Alle Varianten sehen dieselben vollständigen Folgen, mit denselben
Häufigkeiten, Gewichten, Gradientenbudgets und Zwischenmessungen.
Ein gesonderter Lauf mit Seed 12799 und verworfener Ausgabe diente
ausschließlich der Laufzeitschätzung.

## Aufgabe und Daten

Wir verwenden [H85](h85.md) mit 36 Tokens im Vokabular. Der Anfang nennt
eine Jahreszeit und ein Tier. Nach 64 Zwischentokens und „Jetzt“ erzeugt
das Modell sieben Tokens frei. Für Winter und Hund wäre die richtige Folge
„bellt er . Draußen schneit es .“. Wir lassen bei jeder Initialisierung
jede der sechs Kombinationen einmal vollständig aus. Jeder der sechs Läufe
trainiert ein eigenes Modell auf den fünf verbleibenden Paaren mit der
[Gewichtung aus H85](h85-transfer-protocol.md). Sie gleicht die einzelnen
Tier- und Jahreszeithäufigkeiten an.

Die ersten 48 Geschichten des bisherigen Generators bilden das gesamte
Trainingsmaterial. Die ersten acht dienen ausschließlich zur Anpassung
der Auslese an den Messpunkten. Die anderen 40 liefern Gradienten für
das Netz. Für Balanced verwenden wir 24 neue Testgeschichten ab dem
nullbasierten Index 192. Für Drawn erhalten wir mit Seed 8810 weitere
24 Geschichten durch Ziehen mit Zurücklegen. Kein vollständiger Testtext
kommt in den Trainingsdaten oder den bisherigen Testmengen aus H85 und
H86 vor. Die Wörter und die Satzschablone bleiben bekannt.

## Reihenfolgen

Zehn neue Initialisierungen von 12801 bis 12810 arbeiten mit der
128-Neuronen-Variante von Fast, vier Schritten pro Token und den
Lernraten aus H86 D. Je Block verwenden wir zehn neue Geschichten.
Die ersten fünf bilden Gruppe I und die letzten fünf Gruppe II.
Jeder Mini-Batch enthält alle fünf erlaubten Paare zu jeder seiner
fünf Geschichten. Die vier Mini-Batches eines Blocks sind fest.

| ID | Geschichten | Anzahl Zwischentokens |
|---|---|---:|
| 0 | I | 16 |
| 1 | II | 16 |
| 2 | I | 64 |
| 3 | II | 64 |

| Variante | Reihenfolge je Block |
|---|---|
| Random | Zufällige Permutation der vier IDs |
| Curriculum | 0, 1, 2, 3 |
| Interleaved | 0, 2, 1, 3 |
| Reverse | 2, 3, 0, 1 |

Random nutzt einen SplitMix64-Strom je Initialisierung mit Seed
plus 88000 und Fisher-Yates über die vier IDs. Alle sechs ausgelassenen
Paare erhalten dieselbe Reihenfolge. Die Zufallsfolge kann in einzelnen
Blöcken mit anderen Varianten übereinstimmen. Curriculum ordnet die
Längen innerhalb jedes Blocks. Bei Interleaved folgen beide Längen zur
selben Geschichtengruppe direkt aufeinander. Damit ändern sich zugleich
der Abstand verwandter Beispiele und der Wechsel zwischen Längen.

## Messung und Budget

Vor dem ersten Update und nach jedem der vier Blöcke passen wir einen
eigenen standardisierten Ridge-Kopf auf dieselben acht Geschichten mit
beiden Abständen und den fünf Folgen ohne Zwischentext an. Das sind 85
Folgen mit zusammen 4.475 Eingabetokens. Dieser Kopf erhält nur die
aktuellen 128 Ausgänge. Die Ausgaben und Gradienten dieser Messung gehen
in kein Netzupdate ein. Der Kopf hat zu keinem Zeitpunkt Zugriff auf das
ausgelassene Paar oder die Testtexte im Training.

Ein Trainingsbeispiel hat 15 Eingabetokens plus Zwischentext. Darin
sind die ersten sechs richtigen Ausgabetokens als nächste Eingabe
enthalten. Für jedes der sieben Ziele fällt ein Verlust an.
Für ein Netzupdate wird der Ridge-Kopf auf dem jeweiligen Mini-Batch
neu gelöst und der Gradient der optimierten Zielfunktion durch dieselben
lokalen Schreibereignisse zurückgerechnet wie in H86 D. Die Momente des
Optimierers bleiben über alle 16 Updates erhalten. Das Netz startet
zwischen unabhängigen Folgen mit leerem Zustand und ohne Spuren.

Pro Block ergeben sich 5.500 Eingabetokens für Updates. Wir zählen jede
Folge einmal. Für ein fertiges Modell nach Block $b$ ergeben sich daher
$4.475 + 5.500 b$ Trainingstokens einschließlich der finalen Auslese.
Der tatsächliche Code führt jedes Updatebeispiel zweimal vorwärts aus,
einmal zum Lösen und einmal zur Aufnahme der Rückwärtsrechnung.
Mit allen Zwischenmessungen sind es bis dahin
$4.475 (b+1) + 11.000 b$ im Vorwärtslauf verarbeitete Trainingstokens.
Hinzu kommen die Rückwärtsrechnung und die getrennten Testläufe.

## Entscheidung

Primär zählt nach Block 4 die vollständig richtige freie Fortsetzung
bei Balanced. Pro Initialisierung ergeben sich 144 Fälle. Wir erwarten
für Interleaved mindestens fünf Prozentpunkte mehr als für Random
bei wenigstens acht der zehn Initialisierungen. Dieser Vergleich ist
eine praktische Entscheidungsregel. Es gibt keine Auswahl eines besten
Zwischenstands anhand der Ergebnisse.

Ergänzend berichten wir alle vier Kurven, Einzelverben, Drawn und
Differenzen zur jeweiligen Random-Kurve. Als Maß der Tokeneffizienz
dient die über die 22.000 Eingabetokens der Updates gemittelte exakte
Quote. Die Trapezregel über die fünf äquidistanten Messungen ergibt
die Gewichte 1, 2, 2, 2, 1 geteilt durch 8. Alle Varianten haben
denselben Sockel von 4.475 Tokens für die Auslese. Eingabetokens sind
kein Maß für die Laufzeit. Die zehn Graphen, sechs Paare und wiederholten
Testtexte sind nicht als unabhängige Einzelbeobachtungen zu behandeln.
