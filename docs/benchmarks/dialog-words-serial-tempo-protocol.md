# Wann erhält die Auswahl genug Zeit?

In der [Wortauswahl](dialog-words-serial-selection.md) gab es bei später
Ziffer keine einzige vollständige Vierergruppe. Für den gewählten Graphen
ohne direkten Eingang zur Ausgabe sind zwei Takte ab der Ziffer zu kurz.
Für die neue Messung geben wir der Entscheidung mindestens drei Takte.

Wir ändern allein die Darbietung im direkten Training mit später Ziffer.
Wir verwenden wieder die vier Startwerte 17035 bis 17038, je 4.720
Updates, denselben Anfangsgraphen je Start, dieselben 113.280 Fragen
in derselben Reihenfolge, 453.120 Zielzeichen und dieselben Lernregeln.
Jedes Zeichen erregt sein Eingabeneuron einen Takt lang. Der letzte
Punkt ist Ziel und wird nicht mehr als Reiz eingespeist. Eine Lücke
zwischen zwei Reizen ist ein neuronaler Takt ohne äußere Eingabe.
An keiner Stelle setzen wir den Zustand während einer Frage zurück.

| Versuchsname | Leertakte innerhalb der Eingabe | nach Ziffer | zwischen Antwortzeichen insgesamt | Takte je Übung |
|---|---:|---:|---:|---:|
| input, bereits gemessen | 7 | 1 | 0 | 19 |
| decide | 7 | 2 | 0 | 20 |
| short | 0 | 2 | 0 | 13 |
| longer | 0 | 3 | 0 | 14 |
| feedback | 0 | 2 | 6 | 19 |
| spaced | 7 | 2 | 6 | 26 |

Der Hauptvergleich ist `decide` gegen `input`. Er verlängert allein
die Reaktionszeit nach der Ziffer um einen Takt. `short` prüft zusätzlich
eine schnellere Eingabe und `longer` einen weiteren Takt für die Auswahl.
Bei `feedback` und `spaced` hat auch jedes ausgegebene Zeichen Zeit,
über den Kern auf das nächste Zeichen zu wirken. `feedback` und `input`
haben dasselbe Gesamtbudget an neuronalen Takten. Die Zeiteinteilung
wird beim Lernen und Prüfen jeweils identisch angewandt.

Primär bleibt das Ziel der [Vorgängerstudie](dialog-words-serial-selection-protocol.md)
mit mindestens 3.540 neuen und 5.664 bekannten vollständigen Vierergruppen
sowie mindestens 708 neuen bei drei der vier Starts. Ein Teilerfolg
für das erste Wort erfordert mindestens 3.540 von 14.160 vollständigen
ersten Antworten, bei drei Starts jeweils mindestens 708 und insgesamt
mindestens die bisherigen 6.910 zweiten Antworten. Außerdem prüfen wir,
wie oft sich bei verschiedenen Anfangsbuchstaben mit der Ziffer der
richtige Anfang ändert. Wir berichten alle Arme. Die vier Startwerte
erlauben eine Fehlersuche. Für eine Bestätigung braucht es neue Starts.
