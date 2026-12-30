# Breite und Kontaktdichte bei später Auswahl

Im [Langlauf](dialog-words-serial-rehearsal.md) hat ein breiterer
Kern mehr richtige Antworten erzeugt. Er hatte zugleich mehr
rekurrente Verbindungen. Wir prüfen, wie sich die Anzahl der Zellen
und die Verteilung der Kontakte auswirken. Der Versuch bleibt auf
den vier bekannten Anfangswerten und den bisherigen Wortpaaren.

## Zwei Breiten und zwei Kontaktzahlen

Ein Graph mit `h` Kernzellen hat elf Eingabe- und elf Ausgabezellen.
Je Eingabe gibt es `d` Kontakte zum Kern und je Ausgabe `d` aus dem
Kern. Dazu kommen `ceil(d/8)` Rückverbindungen pro Ausgabe und
`ceil(d/2)` rekurrente Kontakte pro Kernzelle im Mittel.

| Kernzellen | d | Zu oder von den Ports | Rekurrent im Kern | Insgesamt |
|---:|---:|---:|---:|---:|
| 64 | 18 | 429 | 576 | 1.005 |
| 64 | 24 | 561 | 768 | 1.329 |
| 100 | 18 | 429 | 900 | 1.329 |
| 100 | 24 | 561 | 1.200 | 1.761 |

Die zweite Zeile ist der vorhandene Bezug `wide`. Die neuen
Graphen erhalten exakt dieselben 18.880 Pakete und die gleiche
Taktung pro Start. Die Phasengrenzen liegen bei 1.180 und 2.360
Updates. Die Struktur bleibt fest, die Gewichte und
Zelleigenschaften werden trainiert. Der Datenumfang, die Aufgabe,
alle Prüfungen und die übrigen Einstellungen bleiben wie im
[ursprünglichen Plan](dialog-words-serial-rehearsal-protocol.md).

## Entscheidung vor dem Vergleich

Primär prüfen wir, ob sich bei 1.329 Synapsen die Verteilung auf
100 Zellen lohnt. Gegenüber 64 Zellen verlangen wir 708 zusätzliche
neue Gruppen unter 7.080, einen Gewinn bei wenigstens drei Starts
und höchstens 354 verlorene geübte Gruppen. Die gleiche Zahl an
Synapsen lässt noch Unterschiede bei den Zellparametern und bei der
Rechenzeit zu. Der Vergleich untersucht eine Neuverteilung von
Kontakten. Er isoliert keine einzelne Zellfunktion.

Wir prüfen das absolute Ziel von 3.540 neuen und 5.664 geübten
Gruppen sowie mindestens 708 neuen Gruppen bei drei Starts für
jede Bedingung. Außerdem berichten wir den Effekt der Breite bei
beiden Kontaktzahlen und die Differenz dieser Effekte sowie die
beiden getrennten Auftragstypen, Stabilität über die Lernzeit und
Ressourcenverbrauch. Ein Erfolg müsste an neuen Starts wiederholt
werden.
