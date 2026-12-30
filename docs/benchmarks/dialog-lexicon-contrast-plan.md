# Kontrast zwischen Antwortanfängen bei vertauschten Namen

Ein Pilot prüft am bisherigen Entwicklungsstart 16464, ob sich die neuronale
Ausgabe mit unmittelbarer Rückmeldung über zwei entgegengesetzte Anfragen
verbessert. In der [Rückkopplungsanalyse](dialog-identifier-feedback.md)
bevorzugte die erste Antwort häufig das zuletzt genannte Zeichen. Die
Verarbeitung bleibt bei zwei Takten pro Token ohne zusätzliche Wartezeit.
Alle Eingaben und Ausgaben benutzen die bestehenden 514 direkten Ports.
Die Zusatzaufgabe wirkt ausschließlich während des Trainings.

## Wichtigster Vergleich

`first` und `unrelated` haben in jedem Update dieselben 32 Texte mit
denselben Zielen. Die Zuordnung zweier Antwortanfänge zu zwei Vorgeschichten
erhält in beiden Läufen dasselbe Gewicht. Bei `first` unterscheiden sich
die beiden Fragen nur in der Reihenfolge zweier Buchstaben im Namen.
Bei `unrelated` werden die zweiten Partner innerhalb des Updates so getauscht,
dass die ersten Buchstaben immer verschieden bleiben und die Namen keine
Umkehrungen mehr sind. Operation, Zahl und Wortlaut können damit innerhalb
eines Kontrollpaars variieren. Die Reihenfolge in der Summe der Gradienten
kann sich durch die Umordnung ändern.

Primär zählen nach Epoche 18 von 256 neuen Paaren diejenigen, in denen
**beide** frei generierten Ausdrücke korrekt sind. Zusätzlich die Paare
mit beiden richtigen Namensanfängen, die einzelnen richtigen Ausdrücke,
die Trainingspaare und die bisherigen 160 Aufgaben. Auch die Ergebnisse
nach 6 und 12 Epochen ausweisen. Ein positiver Pilot ist erst dann ein
Kandidat für eine unabhängige Wiederholung, wenn `first` beide Vergleiche
gegen `unrelated` und `plain` um jeweils mindestens 13 vollständige
Paare gewinnt und gegenüber `plain` höchstens 8 der 160 Punkte verliert.
Alle weiteren Kombinationen sind explorativ. Ein einzelner Start und ein
wiederverwendetes Entwicklungsfeld erlauben keinen Überlegenheitsnachweis.

## Kontrolliertes Budget

In zwei aufeinanderfolgenden Epochen erscheinen alle 10 752 Beispiele aus
`aligned` der [Spiegelaufgabe](tools/dialog_mirror.py) genau zweimal.
Pro Update werden acht der 16 allgemeinen Beispiele doppelt gezeigt.
Im nächsten Durchgang sind es die acht anderen. Damit sind die Zusatzkosten
dieser identischen Paare im Verlust null. Dazu kommen acht Namenspaare.
Nur echte Unterschiede in den Ziel-IDs zählen. Pro Doppelepoche
unterscheiden sich bei den Umkehrungen alle 5 376 ersten und 5 300 zweiten
Antwort-IDs, in der Kontrolle 5 376 und 5 162. Bei zwei Ausgabestellen
können zusammengeführte Namen an der zweiten Stelle bereits eine andere
Funktion des Ausdrucks tragen.

| Lauf | Positionen | Gewicht | Temperatur |
| --- | ---: | ---: | ---: |
| plain | 0 | 0 | – |
| first | 1 | 4 | 1 |
| unrelated | 1 | 4 | 1 |
| both | 2 | 4 | 1 |
| strong | 1 | 32 | 1 |
| sharp | 1 | 4 | 0,25 |
| coupled | 2 | 4 | 0,25 |

Das [Trainingswerkzeug](tools/dialog_identifier_contrast.py) rekonstruiert
Beispiele, Lernfolge und die zusätzliche Gewichtssumme getrennt von den
gewöhnlichen Tokenzielen. Die [Tests](tools/test_dialog_identifier_contrast.py)
prüfen unter anderem die Paarung jeder Gruppe, die getrennten Namen und
die unveränderte Auswahl für das Vokabular. Der zusätzliche Verlust wird
[im bestehenden Trainer](../neural-dialog.md) mit den normalen Zielen
gemeinsam normiert. Das Netzwerk erhält in der freien Generierung pro
Anfrage nur deren eigene Eingabe.
