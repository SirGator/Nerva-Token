# Welche Paarung verändert das Lernsignal?

**Die beiden geplanten Versuche mit getrenntem Verlust erzeugen
dieselben Netze.** Das lässt sich für diese Vierergruppe bereits
aus der Lernregel herleiten. Der [ursprünglich geplante Vorteil](dialog-words-serial-roles-protocol.md)
gegenüber der zweiten Paarung war bei dieser Zielfunktion in exakter
Arithmetik unerreichbar. Wir behalten beide Messungen als Kontrolle
und zählen sie nicht als unabhängige Bestätigung.

## Ergebnisse auf neuen Wortpaaren

Für jedes Paar müssen beide Wortreihenfolgen mit beiden
Aufträgen gelingen. Es zählen alle drei Buchstaben mit Punkt.
Alle vier Startwerte verwenden dieselben Lernpakete und die
[gleiche Zeitfolge](dialog-words-serial-tempo.md). Die letzte
Messung bei 4.720 Updates entscheidet.

| Vergleich | Verlust | Erstes Wort / 14.160 | Zweites Wort / 14.160 | Neue Gruppen / 7.080 | Bekannte Gruppen / 7.080 |
|---|---|---:|---:|---:|---:|
| Ohne | regulär | 3.886 | 3.840 | 67 | 123 |
| Auftrag | gemeinsam | 4.425 | 4.716 | 147 | 280 |
| Reihenfolge | gemeinsam | 3.464 | 4.539 | 139 | 284 |
| Auftrag | getrennt | 2.320 | 3.909 | 37 | 70 |
| Reihenfolge | getrennt | 2.320 | 3.909 | 37 | 70 |

Auch der zweite primäre Vergleich zwischen dem getrennten
Lernsignal und dem Training ohne Zusatzterm verfehlt das Ziel.
Die vier Änderungen betragen −8, −10, −5 und −7 vollständige
Gruppen. Der gemeinsame Verlust erreicht beim Auftragswechsel
81, 12, 0 und 54 Gruppen, beim Wechsel der Reihenfolge
126, 10, 0 und 3. Keine Variante erreicht 3.540 neue und 5.664
bekannte Gruppen.

Wenn das neue Wortpaar keine, eine oder zwei gemeinsame
Buchstabenpositionen hat, gelingen beim Auftragswechsel mit
gemeinsamem Vergleich 65, 58 und 24 Gruppen. Beim Wechsel der
Reihenfolge sind es 72, 54 und 13. Mit getrenntem Signal sind es
in beiden Fällen 18, 15 und 4 von 4.200, 2.520 und 360.

## Erklärung der Gleichheit

Beide Aufträge für `ABC|DEF` und danach beide für `DEF|ABC`
haben die Zielreihenfolge `ABC`, `DEF`, `DEF`, `ABC`. Jede Zeile
behält an jeder Stelle ihr eigenes Ziel, ihre eigene bisherige
Antwort und denselben falschen Gegenbuchstaben. Nur die Zuordnung
der Zeilen zu Paaren ändert sich.

Bei getrennter Auswertung ist der Beitrag einer Zeile unabhängig
vom Vorsprung in der anderen. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/9e85706/docs/response-margins.md)
zeigt die Gleichheit der gesamten Funktion der Modellparameter und
bestimmt, wann auch der gemeinsame Verlust denselben Wert hat.
Im [Archiv](dialog-words/serial-roles.json.gz) stimmen bei allen
16 paarweisen Prüfungen der getrennten Varianten die Prüfsummen
der exportierten Modelle und die freien Ausgaben vollständig
überein. Das ist eine Kontrolle derselben Berechnung an vier
Startwerten und vier Messpunkten.

## Aufwand

Pro Start und zusätzlichem Plan gab es 453.120 Zielzeichen,
144.000 zusätzliche Vergleiche und 2.152.320 neuronale Takte.
Die 16 zusätzlichen Trainingsläufe kosteten 876,244 CPU-Sekunden,
die Auswertungen 205,870 und die Exporte 0,169. Maximaler
Prozessspeicher 47.868 KiB.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_roles.py" "$d/dialog-words/serial-roles.json.gz"
~~~

[Auswertung](tools/dialog_word_serial_roles.py) · [Tests](tools/test_dialog_word_serial_roles.py) · [Längeres Training](dialog-words-serial-rehearsal-protocol.md)
