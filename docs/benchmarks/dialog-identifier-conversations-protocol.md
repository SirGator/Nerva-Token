# Deutschsprachige Programmieraufträge im laufenden Netz

Die kurze [Vergleichsaufgabe](dialog-words-stream-practice.md) ließ sich
über viele Runden üben. Wir testen nun den Übergang zu längeren Anweisungen
und variabel langen Ausgaben. Das ist ein Pilot mit dem bereits oft
verwendeten Start 16464. Er dient der Fehlersuche.

## Lernbedingungen

Wir wiederholen die Mischung mit und ohne [abschließenden Punkt](dialog-identifier-endings.md).
514 direkte Eingabe- und 514 direkte Ausgabeneuronen, 160 interne
Zellen und 46.890 Verbindungen am Anfang, zwei Takte je Token.
Gleiche 18 Epochen, 145.152 Aufträge, 4.536 Updates und 963.486
Zielereignisse. Im selben Batch von 32 werden ein, zwei, vier oder
acht Aufträge zusammenhängend trainiert. Der Übergang nach einem
Antwortende wird kausal ausgeführt, aber ohne Vorhersageziel für
die nächste Nutzerfrage. Damit fallen bis zu 127.008 zusätzliche
Übergänge an. Die Topologie darf sich in den ersten beiden Phasen ändern.

## Messung

Jedes eingefrorene Modell bekommt 3.072 Folgen zu acht Runden.
Jede Position enthält alle 2.048 früheren Programmierfragen sowie
die 512 Aufgaben mit abschließendem Variablennamen je einmal mit
und ohne Punkt. Feste Permutationen sind unabhängig vom Modell.
Die acht Aufgaben einer Folge unterscheiden sich. Kein Verlauf
wird nach einer falschen Antwort abgebrochen, keine Lösung eingespielt.
Die erste Position muss die 3.072 Einzelfragen exakt reproduzieren.
Jede Antwort darf bis zu 32 Tokens enthalten. Die Prüfung verwendet
den bestehenden Parser für Variablenname, Operator und Zahl.

Im Hauptvergleich sollen vier gemeinsam trainierte Runden gegenüber
Einzeltraining in Runde acht mindestens **308 zusätzliche korrekte
Antworten** bringen und dabei in der ersten Runde höchstens 154
richtige Antworten verlieren. Wir berichten auch, wie viele zuvor
gelöste Fragen über alle Positionen richtig bleiben, wo Fehler
auftreten und wie oft Ausgaben die Längengrenze erreichen.
Zwei und acht Trainingsrunden sind ergänzende Vergleiche.

Die Folgefragen enthalten alle nötigen Angaben. Die Prüfung misst
die Fähigkeit zur wiederholten Neuausrichtung auf einen Auftrag.
Der Erhalt einer alten Anweisung über neue Aufgaben hinweg ist
eine eigene Fragestellung.
