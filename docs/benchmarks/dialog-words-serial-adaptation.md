# Die zusätzliche Zeitskala löst ABA nicht

Bei anfänglich negativer Kopplung ohne Rückverbindungen sinkt die
Zahl korrekter ABA-Antworten von 47 auf 21. Der [geplante Test](dialog-words-serial-adaptation-protocol.md)
verfehlt sein Ziel um 62 Treffer. Von sechs Graphen gewinnt nur einer.
Die Änderungen je Start betragen −3, −11, +2, −7, −4 und −3. Von
den vollständig übertragenen Dreiermengen gehen 14 verloren.

| Zweiter Zustand | Rückkontakte je Eingang | Kurz /216 | Geübte Dreier /360 | AAB /180 | ABA /180 | ABB /180 | AAA /36 | Neue Dreier /360 | Alle sechs /60 | Vierer /2.160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keiner | 0 | 216 | 357 | 180 | 47 | 179 | 35 | 352 | 53 | 0 |
| negativ | 0 | 214 | 338 | 180 | 21 | 175 | 22 | 320 | 39 | 1 |
| positiv | 0 | 216 | 356 | 180 | 37 | 180 | 25 | 344 | 47 | 20 |
| keiner | 4 | 216 | 359 | 180 | 40 | 177 | 36 | 345 | 46 | 13 |
| negativ | 4 | 215 | 352 | 179 | 29 | 177 | 33 | 334 | 42 | 45 |
| positiv | 4 | 216 | 359 | 180 | 35 | 179 | 34 | 341 | 43 | 33 |

Die Vorzeichen in der Tabelle bezeichnen die Kopplung am Anfang.
Die Retention steigt im Median von 0,95 auf mindestens 0,9904.
Die Kopplung selbst behält bei allen 24 Graphen mit zweitem Zustand
ihr Vorzeichen. Der mitgelernte Eingangsgewinn nimmt hingegen in
allen vier Bedingungen je nach Start beide Vorzeichen an. Eine
dauerhaft hemmende Wirkung ist damit nicht gewährleistet.

Von den 30 neuen Graphen erfüllt keine Gruppe alle Lernziele.
Der höchste Rohwert bei ungeübten Vierern liegt bei 45 von 2.160.
Die Rückkontakte verlagern 44 von 713 Kontakten pro Graph.
Die Ergebnisse erlauben keine Aussage zur Wirkung bei größerem
Budget oder zu anderen Formen der Adaptation.

Die [ursprünglichen sechs Vergleichsnetze](dialog-words-serial-contrast.md)
wurden unverändert ausgewertet. Für die neuen Läufe wurden insgesamt
712,14 CPU-Sekunden bei maximal 49.648 KiB Prozessspeicher, zusätzlich
8,84 CPU-Sekunden für die Ausgaben und 0,43 für die Exporte gemessen.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_adaptation.py" "$d/dialog-words/serial-adaptation.json.gz"
~~~

[Archiv](dialog-words/serial-adaptation.json.gz) · [Prüfung](tools/dialog_word_serial_adaptation.py) · [Tests](tools/test_dialog_word_serial_adaptation.py) · [Fehlersignal](dialog-words-serial-margins.md)
