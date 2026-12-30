# Übung mit einzelnen Aufträgen und mehreren Dialogrunden

Die [erste Serie](dialog-identifier-conversations-protocol.md) hielt die
Zahl zusammenhängender Runden beim Training konstant. Vier gemeinsame
Runden kosten zu viel Leistung bei der ersten Anfrage. Die ergänzende
Variante mit zwei zusammenhängenden Runden löste in den Positionen
eins und acht 1.087 bzw. 1.085 von 3.072 Aufgaben. 698 Aufgaben
gelangen in allen acht Positionen. Dieser Befund motiviert einen
neuen Entwicklungsversuch auf demselben Start 16464.

Das Programm durchläuft Gruppengrößen je Update in einer vorgegebenen
Reihenfolge. Alle Varianten sehen die gleichen 145.152 Aufträge,
4.536 Updates und 963.486 Zielereignisse. Eingabe und Ausgabe erfolgen
über jeweils 514 feste neuronale Ports. Für den Zusammenhang in den
Trainingsfolgen gibt es zusätzliche Übergänge ohne Sprachziel.

| Plan | Gruppengrößen je Update | Zusätzliche Übergänge |
|---|---|---:|
| `pairs` | 2 | 72.576 |
| `quarter` | 1, 2, 2, 2 | 54.432 |
| `half` | 1, 2 | 36.288 |
| `four` | 1, 4, 4 | 72.576 |

Die Wiederholung `pairs` muss die Modellprüfsumme und alle
Antworten des früheren Zweierlaufs reproduzieren. Primär soll
`quarter` gegenüber `pairs` mindestens 62 weitere Erstaufträge
lösen, höchstens 31 Treffer an Position acht verlieren und
mindestens gleich viele Aufgaben in jeder der acht Positionen
lösen. Gemeint ist die Schnittmenge derselben Aufgaben über
alle Positionen hinweg. Zusätzlich berichten wir die Zahl
vollständig richtiger Gespräche. `half` und `four` sind explorativ.

Der Versuch prüft die Verteilung der Erfahrung bei unveränderten
Modellmechanismen. Für eine unabhängige Bestätigung sind später
neue Initialisierungen und neu zusammengesetzte Aufträge nötig.
