# Die Mitte der neuen Folge verliert gegen ihr Ende

Alle 18 Netze liegen bei der freien Wiedergabe neuer Dreierfolgen
über der [mathematischen Grenze](https://github.com/SirGator/NERVA_Math/blob/67d80e0/docs/serial-order.md)
von 30 aus 60 für ein Modell, das stets dieselbe der drei Positionen
ignoriert. **Kein Übungsplan erreicht die vorab verlangten 42 von 60
vollständig richtigen Gruppen.** Die Reihenfolge kurzer und langer
Beispiele wirkt sich je nach Prüfung unterschiedlich aus.

## Freie Erzeugung

Der [Versuchsplan](dialog-words-serial-protocol.md) legt sechs Starts
und alle drei Übungspläne fest. Nach `ACB?` muss beispielsweise `ACB.`
entstehen. Die Auswahl erfolgt aus allen elf Ausgabeneuronen. Fünf
Ausgaben pro Versuch, Wertung bis zum ersten Punkt. In jeder Hälfte
kommen alle Zeichen und Zeichenpaare an den jeweiligen Positionen
gleich oft vor. Alle sechs Reihenfolgen derselben drei Zeichen gehören
zur selben Hälfte.

| Plan | Einzelzeichen / 36 | Paare / 180 | Geübte Dreier / 360 | Neue Dreier / 360 | Alle sechs Reihenfolgen / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kurze zuerst | 36 | 150 | 356 | 263 | 19 |
| Gemischt | 36 | 179 | 321 | 279 | 21 |
| Nur Dreier | 0 | 0 | 360 | 245 | 11 |

Die dritte Gruppe übte keine kurzen Wörter. Die beiden ersten erhielten
dieselben 1.500 Gruppen in unterschiedlicher Reihenfolge. Der Unterschied
bei den vollständigen Sechsergruppen zugunsten kurzer Vorübungen betrug
je Start +1, −4, −3, −2, +2, +4. In Summe −2 bei drei Siegen. Verlangt
waren mindestens +6 und vier Siege. Neue Viererfolgen gelangen in 14,
0 und 0 von jeweils 2.160 Fällen. Bei drei Zeichen mit einer Wiederholung
waren es 144, 16 und 125 von 540. Bei drei identischen Zeichen waren es
2, 0 und 0 von 36.

| Plan | Erste Stelle | Mitte | Letzte Stelle | Zeichenbestand mit Abschluss | Richtige Länge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kurze zuerst | 354 | 293 | 325 | 264 | 356 |
| Gemischt | 358 | 289 | 351 | 279 | 360 |
| Nur Dreier | 359 | 288 | 311 | 245 | 358 |

Je Spalte 360 neue Wörter. Der Zeichenbestand zählt eine beliebige
Permutation einschließlich korrekter Anzahl der Zeichen. Reine
Vertauschungen erklären damit nur einen der Fehler. Beim gemischten
Plan sind 70 der 81 falschen Antworten vom Typ `ACB? → ABB.`, bei einer
weiteren weicht auch der Anfang ab. **In allen 71 Fällen einer falschen
Mitte erscheint dort das letzte Eingabezeichen.**

## Zusatzprüfung nach Sichtung der Fehler

Für jede Kombination aus Anfang und Ende gibt es zwei mögliche
mittlere Zeichen pro Hälfte. Sind die beiden Möglichkeiten am zweiten
Ausgabeschritt noch unterscheidbar? Wir spielen beiden Verläufen
dieselbe korrekte erste Ausgabe wieder ein und messen die Aktivität
aller Ausgabeneuronen. Wir vergleichen die beiden möglichen Mitten
erst nach der Messung. Die tatsächliche Erzeugung hat weiterhin alle
elf Möglichkeiten.

| Plan | Richtige Mitte nach vorgegebenem Anfang / 360 | Richtige Mitte vor der Alternative / 360 | Beide freien Sieger nach Vorgabe / 180 | Korrekter eigener Anfang, dann letztes Zeichen an Stelle zwei | Davon richtige Mitte auf Rang zwei |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kurze zuerst | 293 | 360 | 128 | 52 | 42 |
| Gemischt | 289 | 360 | 123 | 70 | 70 |
| Nur Dreier | 288 | 360 | 122 | 47 | 41 |

Bei gemeinsamem Anfang und Ende übertrifft die Aktivität der richtigen
Mitte in jedem Fall die der anderen möglichen Mitte. Bei den 70
isolierten Fehlern des gemischten Plans liegt der Median der Differenz
zum Sieger bei −0,330 in den skalierten Ausgabewerten. Das belegt einen
Rest der richtigen Unterscheidung im selben neuronalen Ausgang. Es ist
keine zusätzliche Leistung in der freien Generierung.

## Wo ein Austausch den Vergleich umkehrt

Wir tauschen in den eingefrorenen Netzen zwischen den beiden Verläufen
einzelne Gruppen von Zellzuständen. Danach folgt in beiden Fällen die
identische Fortsetzung der Eingabe. Gemessen wird, ob **in beiden
Richtungen** die jeweils andere Mitte im direkten Vergleich der beiden
Möglichkeiten gewinnt. Unveränderte Kontrollverläufe müssen an allen
vier Eingriffspunkten bitgleich dieselben Ausgabewerte liefern.

| Zeitpunkt beim gemischten Plan | Nur Eingabezellen | Nur innere Zellen | Nur Ausgabezellen | Eingang und innen | Innen und Ausgang | Nur übriger Zustand |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nach dem mittleren Zeichen | 180 | 0 | 0 | 180 | 0 | 0 |
| Nach dem letzten Zeichen | 0 | 97 | 0 | 180 | 157 | 0 |
| Nach dem Fragezeichen | 0 | 158 | 0 | 177 | 180 | 0 |
| Nach Wiedereingabe des Anfangs | 0 | 0 | 180 | 0 | 180 | 0 |

Je 180 Paare. Die letzte Zeile ist eine Positivkontrolle der unmittelbaren
Ausgabe. Nach dem Fragezeichen genügt der Austausch von inneren und
Ausgabezellen für die relative Wahl aller 180 Paare. Für den Sieg über
sämtliche Neuronen genügt er nur bei 43 Paaren. Der übrige Zustand
schließt synaptische Spuren und die Freigabehistorie ein. Dass sein
isolierter Austausch die Rangfolge nie beidseitig umkehrt, schließt eine
Mitwirkung im intakten Netz nicht aus. Diese Analyse ist explorativ.

## Aufwand und Reproduktion

46 Neuronen, 713 Synapsen pro Graph. 135,24 CPU-Sekunden Training
insgesamt, höchstens 31.428 KiB Prozessspeicher, weitere 6,93 und
0,21 CPU-Sekunden für die beiden Prüf- und Exportschritte in den
[Messdaten](dialog-words/serial.json.gz). Die [Eingriffe](dialog-words/serial-middle.json.gz)
umfassen 69.120 Entscheidungen auf den 18 eingefrorenen Graphen, 2,42
CPU-Sekunden, zusammen 8,21 Sekunden Prozessdauer und höchstens
32.188 KiB. Der verwendete Build ist im Archiv über SHA-256 festgelegt.
Für eine neue Messung beide Archive im selben Build erzeugen.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial.py" "$d/dialog-words/serial.json.gz"
python3 -B "$d/tools/dialog_word_serial_middle.py" "$d/dialog-words/serial-middle.json.gz"
# Neue Eingriffe nach dem Trainingslauf aus dem Versuchsplan
python3 -B "$d/tools/dialog_word_serial_middle.py" new-middle.json.gz \
  --source serial.json.gz --root serial --binary target/release/examples/neural_dialog
~~~

[Training](tools/dialog_word_serial.py) · [Datenprüfung](tools/test_dialog_word_serial.py) · [Eingriffe](tools/dialog_word_serial_middle.py) · [Kontrolltests](tools/test_dialog_word_serial_middle.py)
