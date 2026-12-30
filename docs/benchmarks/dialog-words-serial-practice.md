# Die Wiederholungen gelingen nach längerer Übung

**Nach 36.000 Updates erreichen alle 20 neuen Netze mit Zusatzvergleich
und 19 der 20 Kontrollnetze die persönliche Zielmarke.** Dafür muss
derselbe Graph jede der Formen AAB, ABA und ABB mindestens 24-mal in
30 Aufgaben richtig schreiben und bei sieben von zehn neuen
Dreiermengen alle sechs Reihenfolgen mit Endzeichen beherrschen.

Das [vor dem ersten Start festgelegte Gesamtziel](dialog-words-serial-practice-protocol.md)
einschließlich der kurzen Folgen und der bekannten Dreier erreichen
beide Pläne. Ein zuverlässiger **Zusatznutzen des Vergleichs am Ende**
bleibt offen. Die drei Wiederholungsformen kamen im Training vor.

## Alle Aufgaben nach 36.000 Updates

| Antwort mit Endzeichen | Ohne Zusatz | Mit gemeinsamem Vergleich | Möglich |
|---|---:|---:|---:|
| Einer und Zweier | 720 | 720 | 720 |
| Bekannte Dreier ohne Wiederholung | 1.195 | 1.200 | 1.200 |
| AAB | 598 | 600 | 600 |
| ABA | 571 | 588 | 600 |
| ABB | 597 | 600 | 600 |
| Neue Dreier ohne Wiederholung | 1.180 | 1.197 | 1.200 |
| Davon Mengen mit allen sechs Reihenfolgen | 187 | 197 | 200 |
| AAA, ungeübt | 114 | 117 | 120 |
| Vier verschiedene Buchstaben, ungeübt | 26 | 32 | 7.200 |

Bei ABA gewinnt das Zusatzsignal am Ende 17 Antworten. Sieben
Startwerte verbessern sich, zwei verschlechtern sich und elf
bleiben gleich. Es gibt zehn zusätzliche vollständige neue
Dreiermengen. Der [Vergleich](dialog-words-serial-contrast.md)
verfehlt die geforderten 60 zusätzlichen ABA-Antworten und
14 Gewinne. Bei vier Buchstaben gelingen beiden Plänen weniger als
ein halbes Prozent. Die bisherige Fähigkeit hängt stark von der
geübten Länge ab.

## Stabilität und Aufwand

| Updates | ABA ohne / 600 | ABA mit / 600 | Starts über persönlicher Schwelle ohne / 20 | Mit / 20 |
|---|---:|---:|---:|---:|
| 6.000 | 105 | 176 | 0 | 0 |
| 18.000 | 448 | 521 | 9 | 12 |
| 33.000 | 536 | 554 | 16 | 18 |
| 34.500 | 543 | 545 | 18 | 17 |
| 36.000 | 571 | 588 | 19 | 20 |

Beide Pläne bestehen an allen drei letzten Messpunkten den
Gesamttest. Jeweils dieselben einzelnen Netze schaffen es
durchgehend in 14 und 15 Fällen. Der Lernverlauf schwankt.
Daher bewerten wir wie geplant den letzten Messpunkt für alle
Graphen gemeinsam.

Die zwanzig neuen Startwerte 17061 bis 17080 waren vom
[ersten Langlauf](dialog-words-serial-duration.md) getrennt.
Das 24-Zellen-Kernnetz erhielt pro Start und Plan 864.000 Übungen,
3.024.000 reguläre Zielzeichen und 8.208.000 neuronale Trainingstakte.
Für die 40 Läufe wurden 5.428,542 CPU-Sekunden im Training, 69,326
für die Ausgabe und 2,930 für die Exporte gemessen. Maximaler
Speicher eines Einzelprozesses 248.340 KiB. Der Versuch beantwortet
keine Frage zur Qualität freier deutscher Texte.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_practice.py" "$d/dialog-words/serial-practice.json.gz"
~~~

[Archiv](dialog-words/serial-practice.json.gz) · [Prüfung](tools/dialog_word_serial_practice.py) · [Tests](tools/test_dialog_word_serial_practice.py)
