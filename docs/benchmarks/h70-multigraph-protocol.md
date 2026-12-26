# H70-H · Überträgt sich eine auf zehn Graphen ausgewählte Leseregel?

[H70-G](h70-read.md) fand mit den Graphen 881 und 883 eine Regel, deren
Validierungsfehler auf 29 von 30 weiteren Graphen über dem von offenem
Lesen lag. Wir prüfen, ob eine breitere Auswahl diesen Verlust behebt
und ob die neue Regel darüber hinaus einen eigenen Nutzen zeigt.

## Was wir verändern

Für die Suche ersetzen wir das Mittel über zwei Graphen durch das
gleich gewichtete Mittel über zehn Graphen. Die ursprünglichen
Graphen bleiben dabei. Unverändert gelten die [Suchstufen aus G](h70-read-protocol.md)
mit 31 Bewertungen, denselben Schrittweiten, demselben Start und
strikter Verbesserung. Je Kandidat steigt die Zahl der zu trainierenden
Leseköpfe um den Faktor fünf.

Wir behalten die Schreibregel (−0,5, 12, 9, 8), den Erhalt 0,9995,
128 Neuronen, vier Schritte, die interne Leseregel und die
[Aufteilung der Belegungen aus F](h70-joint-protocol.md) bei.
Für jede Initialisierung und jeden Arm wird ein eigener linearer
Lesekopf auf den 54 Trainingsbelegungen für 0, 16 und 64 Fülltokens
angepasst. Die Log-Likelihood der zwölf Validierungsbelegungen geht
mit gleichem Gewicht je Länge und Antwortart in die Suche ein.
Wir minimieren den negativen Wert (NLL). Die fünf gemeinsamen
Gatterparameter sind die einzigen zwischen Graphen übertragenen
Lernparameter dieses Versuchs.

| Gruppe | Graphseeds einschließlich der Grenzen | Funktion |
|---|---|---|
| Suche | 881, 883, 1201 bis 1208 | Parameter wählen |
| Validierung | 1301 bis 1310 | NLL bei neuen Graphen und identischen Validierungseingaben |
| Test a | 1501 bis 1510 | Vollständige Änderungen mit Füllseeds 1601 und 1603 |
| Test b | 1521 bis 1530 | Vollständige Änderungen mit Füllseeds 1607 und 1609 |

Wir frieren das Ergebnis der Suche vor der Validierung ein. Es wird
unabhängig vom Ausgang der Validierung auf beiden Testgruppen geprüft.
Die Testgraphen werden vor diesem Schritt weder für die Suche noch
für Diagnosen verwendet. Die 15 Testbelegungen und 16 Reihenfolgen sind
dieselben wie in G. Geänderte Endbelegungen können mit den Belegungen
des Kopftrainings übereinstimmen. Der Transfer betrifft die Graphen
und Füllfolgen innerhalb dieser Aufgabe.

## Vergleiche

| Arm | Leseregel während Eingabe und Abfrage |
|---|---|
| OpenRead | Volle Spur |
| Pair | Ergebnis von G auf zwei Graphen (6, −12, 16, 0, 0) |
| Static | Nur c₀ und c₃ der neuen Regel, übrige Koeffizienten null |
| Multi | Ergebnis der Suche auf zehn Graphen |
| Erased | Wie Multi mit seinem Kopf, Spur vor Abfrage gelöscht |

Die Aktivität wird jeweils vor dem Abruf zurückgesetzt. Erased dient
nur als Kontrolle im Abschlusstest. Wählt die Suche keine
aktivitätsabhängigen Terme, sind Static und Multi identisch.
In diesem Fall ist ein spezifischer Nutzen adaptiven Lesens ausgeschlossen.

## Vorab festgelegte Entscheidungen

Für die **Validierung** müssen mindestens acht von zehn Graphen beide
Bedingungen erfüllen. Multi senkt die mittlere NLL gegenüber Pair um
mindestens 0,01 Nats und liegt höchstens 0,01 Nats über OpenRead.

Für den **Abschlusstest** gilt der [vollständige Treffer aus E](h70-update-protocol.md).
Alle vier Antworten vor der Änderung und nach jeder der zwei Alternativen
müssen stimmen. Nenner sind alle 960 Fälle je Zelle. Wir mitteln pro
Graph und Länge über beide Füllfolgen. Bei Länge null sind sie identisch.
Beide Kriterien werden getrennt je Testgruppe ausgewertet. Jedes
Kriterium verlangt mindestens acht von zehn Graphen, die alle seine
Bedingungen gleichzeitig erfüllen.

1. **Erholung gegenüber G.** Bei 64 Fülltokens liegt Multi mindestens
   fünf Prozentpunkte über Pair. Bei jeder der drei Längen darf Multi
   höchstens fünf Punkte hinter OpenRead zurückbleiben.
2. **Zusätzlicher Nutzen.** Bei 64 Fülltokens liegt Multi mindestens
   fünf Punkte über OpenRead und jeweils mindestens fünf Punkte über
   Static. Bei 0 und 16 darf der Abstand nach unten zu OpenRead
   höchstens fünf Punkte betragen.

Für einen gruppenübergreifenden Befund muss das jeweilige Kriterium in
beiden Testgruppen erfüllt sein. Das Erholungskriterium allein genügt
nicht, um die Standardleseregel zu ändern. Diese Schwellen sind
praktische Mindestanforderungen und keine Signifikanztests.
