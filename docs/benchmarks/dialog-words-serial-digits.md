# Vier Ziffern nach acht Leertakten

**Das Üben mit Vertauschungen hilft in drei der vier Starts. Der
Vorsprung liegt unter der vereinbarten Schwelle.** Gegenüber dem
Vergleich mit anderen Ziffern gelingen 372 zusätzliche Antworten.
Das [Protokoll](dialog-words-serial-digits-protocol.md) verlangt 800.
Für die absolute Grenze von 7.200 neuen Folgen reicht kein Plan.

Pro Start bleiben 2.000 Folgen samt allen Umordnungen außerhalb des
Trainings. Das Netz muss vier Ziffern und den Punkt frei ausgeben.
Jeder Startwert bezeichnet einen eigenen Graphen mit eigener Teilung.
Die 8.000 Prüfungen sind vier wiederholte Versuche mit teils gleichen
Ziffernfolgen. Die Tabelle zeigt vollständige Antworten.

| Vergleich | 17111 | 17112 | 17113 | 17114 | Neu / 8.000 | Geübt / 32.000 | Mit Wiederholung neu / 3.968 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ohne Zusatzvergleich | 250 | 624 | 177 | 297 | 1.348 | 5.464 | 734 |
| Vertauschung | 352 | 502 | 236 | 469 | 1.559 | 6.338 | 793 |
| Andere Ziffern | 250 | 535 | 193 | 209 | 1.187 | 4.785 | 664 |

Bei 10.800 benachbarten Vertauschungen verschiedener Ziffern gelingen
mit Tauschtraining 645-mal beide Folgen. 2.314-mal gibt es auf beide
Fragen dieselbe Antwort. Ohne Zusatzvergleich sind es 510 und 2.323,
beim Wechsel der Ziffern 398 und 2.460. Acht der 572 Gruppen aller
Umordnungen enthalten jeweils nur eine Folge mit vier gleichen Ziffern.
Diese acht gelingen immer. Von den übrigen 564 Gruppen gelingen mit
Tauschtraining und mit anderen Ziffern je **eine**, ohne Zusatzvergleich
keine.

## An welcher Stelle geht die Folge verloren?

| Vergleich | Erste Ziffer | Erste zwei | Erste drei | Alle vier | Einschließlich Punkt |
|---|---:|---:|---:|---:|---:|
| Ohne Zusatzvergleich | 7.014 | 3.614 | 2.064 | 1.348 | 1.348 |
| Vertauschung | 6.933 | 3.981 | 2.358 | 1.559 | 1.559 |
| Andere Ziffern | 6.885 | 3.450 | 1.850 | 1.189 | 1.187 |

Zur nachträglichen Fehleranalyse betrachten wir die 4.032 neuen
Folgen mit vier verschiedenen Ziffern. Dort lässt sich jede ausgegebene
Ziffer eindeutig einer Eingabestelle zuordnen, sofern sie vorkam.
Wir zählen nur den ersten Fehler. Beim Tauschtraining stimmen 766
Folgen vollständig. Bei allen übrigen 3.266 stammt das erste falsche
Zeichen aus der Eingabe.

| Erster Fehler an Stelle | Anzahl | Gewählt wurde Stelle 1 | Stelle 2 | Stelle 3 | Stelle 4 |
|---|---:|---:|---:|---:|---:|
| 1 | 524 | – | 455 | 62 | 7 |
| 2 | 1.566 | 1.221 | – | 281 | 64 |
| 3 | 813 | 49 | 347 | – | 417 |
| 4 | 363 | 41 | 47 | 275 | – |

Beispielsweise wird am zweiten Schritt oft die erste Ziffer wiederholt.
Das allein lässt offen, ob die erste eigene Ausgabe die Wiederholung
verursacht oder ob dieselbe Präferenz schon davor besteht. Ein
[Vergleich mit geänderten Reizabständen](dialog-words-serial-digit-clock-protocol.md)
hält die Zeitpunkte der Entscheidungen konstant.

## Lernverlauf und Kosten

| Vergleich | 1.500 Updates | 3.000 | 4.500 | 6.000 | CPU-Sekunden Training |
|---|---:|---:|---:|---:|---:|
| Ohne Zusatzvergleich | 52 | 392 | 881 | 1.348 | 341,908 |
| Vertauschung | 67 | 589 | 1.149 | 1.559 | 469,264 |
| Andere Ziffern | 56 | 478 | 871 | 1.187 | 458,177 |

Jeder der zwölf Graphen umfasst 56 Neuronen und 996 Synapsen.
Jeder erhält 192.000 Übungen, 960.000 reguläre Ziele und 4.800.000
neuronale Takte. Das Training der zwölf Graphen kostete insgesamt
1.269,348 CPU-Sekunden, die Ausgabeprüfungen 115,322 und die Exporte
0,129. Der größte gemessene Prozess verwendete 81.888 KiB.
Das Ergebnis betrifft Zeichenfolgen mit einem kleinen Alphabet.
Der [Positionsfehler bei Jahreszahlen in deutschen Texten](dialog-assistant-year-order.md)
ist ein getrennter Befund.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_digits.py \
  docs/benchmarks/dialog-words/serial-digits.json.gz
~~~

Die [Prüfung](tools/dialog_word_serial_digits.py) rekonstruiert
Teilungen, Paketfolgen, Einstellungen und Lernphasen und wertet die
freien Antworten an allen vier Zeitpunkten aus. Für neue Läufe mit
eigenem Archiv zusätzlich `--train digits --jobs 2 --binary
target/release/examples/neural_dialog` angeben.
