# Wirkt ein Abstand zwischen den Ziffern auf ihre Reihenfolge?

Im [ersten Ziffernversuch](dialog-words-serial-digits-protocol.md)
stimmen beim ersten Start mit Tauschvergleich 1.762 von 2.000 ersten
Ziffern. Nach der zweiten stimmen noch 1.017 Anfänge und nach dem
Punkt 352 vollständige Antworten. Wir prüfen, wie sich die vier
Zeichen in der Eingabe besser voneinander trennen lassen.
[Untersuchungen zur zeitlichen Darbietung im menschlichen Kurzzeitgedächtnis](https://pubmed.ncbi.nlm.nih.gov/18194059/)
geben eine Anregung für den Vergleich der zeitlichen Struktur.
Die Takte sind interne Schritte des Modells.

## Fünf Zeitfolgen

Wir übernehmen alle vier Anfangsgraphen 17111 bis 17114, die Pakete,
die drei Phasen, die 6.000 Updates und den Tauschvergleich `swap`.
Wir ändern nur die Zeitfolge im Training und bei der freien Erzeugung.
Die vier Ziffern und das Fragezeichen bilden fünf Eingabereize.
Jede der vier ausgegebenen Ziffern hat drei Takte, um vor der nächsten
Entscheidung auf den Graphen zu wirken. Beim Punkt endet die Wertung.

| Plan | Takte je Reiz | Pause in jeder Eingabelücke | Pause nach Fragezeichen | Pause je Antwortziffer | Erste Wahl bei Takt | Gesamttakte |
|---|---:|---:|---:|---:|---:|---:|
| `swap`, vorhanden | 1 | 0 | 8 | 2 | 13 | 25 |
| `short` | 1 | 0 | 4 | 2 | 9 | 21 |
| `spaced` | 1 | 1 | 4 | 2 | 13 | 25 |
| `extended` | 1 | 1 | 8 | 2 | 17 | 29 |
| `held` | 2 | 0 | 3 | 1 | 13 | 25 |

`spaced` und `swap` haben identische Reizstärke, Reizdauer,
Gesamtzeit und Zeitpunkte aller Entscheidungen. In `held`
bleiben die Eingaben und die rückwirkenden Antwortziffern doppelt
so lange aktiv. Bei `spaced` und `extended` rechnet das Netz in
jeder Eingabelücke einen Takt ohne neuen Reiz.

## Ziele vor dem Vergleich

Primär verlangen wir bei `spaced` mindestens 800 zusätzliche
vollständig richtige neue Folgen von 8.000 gegenüber `swap`,
einen Gewinn bei mindestens drei der vier Starts und höchstens
400 verlorene Treffer auf geübten Folgen. Wir prüfen auch die
[gemeinsame absolute Grenze](dialog-words-serial-digits-protocol.md)
und berichten die Anfänge, die Wiederholungen und die vollständig
gelösten Umordnungen. `short` und `extended` trennen den Einfluss
der Pause nach dem letzten Eingabereiz von der geänderten
Ziffernfolge. Jeder Vergleich gilt nur für die gewählte Taktung
in Training und Auswertung.
