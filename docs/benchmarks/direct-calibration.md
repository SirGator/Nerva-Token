# Wie gut passen die Wahrscheinlichkeiten zur Trefferquote?

Eine gemeinsame Kalibrierung verbessert die Prosa-NLL bei nur 256
verschiedenen Trainingspassagen um 0,2353 Nats. Mit 2.048 Passagen
verschlechtert sie den Verlust in **allen drei Starts** leicht.
Die Lücke zum Bigramm lässt sich mit dieser Änderung allein nicht
schließen.

[Versuchsplan](direct-calibration-protocol.md) · [Training](direct-calibration-training.tsv) ·
[Temperatur und Kontrollen](direct-calibration.tsv) ·
[Häufigkeitsmodelle](direct-calibration-frequencies.tsv)

## 512 neue Buchpassagen

Die Werte sind Mittel über die Starts 13601, 13602 und 13603.
Alle sehen dieselben 11.264 Testziele. Die Kontrolle ohne Schreiben
und der Neustart vor jedem Eingabetoken verwenden dieselbe
Kalibrierung wie die kontinuierliche Trajektorie des jeweiligen
Laufs.

| Trainingsfolgen | Faktor β | NLL vorher | NLL kalibriert | Ohne Schreiben | Neustart pro Token | Bigramm |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0,6648 | 4,5013 | 4,2660 | 4,2659 | 4,2189 | 3,9258 |
| 1.024 | 0,9894 | 3,9573 | 3,9554 | 3,9553 | 4,0102 | 3,6625 |
| 2.048 | 1,0384 | 3,8964 | 3,9007 | 3,9006 | 3,9670 | 3,5627 |

| Trainingsfolgen | Trefferquote | Mittlere Sicherheit vorher / nachher | Kalibrierfehler vorher / nachher |
|---:|---:|---|---|
| 256 | 10,83 % | 21,45 % / 10,25 % | 10,62 % / 1,12 % |
| 1.024 | 12,78 % | 15,79 % / 15,48 % | 3,20 % / 2,91 % |
| 2.048 | 13,49 % | 15,39 % / 16,49 % | 2,43 % / 3,35 % |

Die Sicherheit ist die größte vorhergesagte Wahrscheinlichkeit.
Nur die kleinste Datenmenge erfüllt die vorab festgelegte
Verbesserung von mindestens 0,02 Nats. Die geänderte Temperatur
bewahrt alle Top-1-Entscheidungen. Wir behalten für die größeren
Läufe die ursprüngliche Ausgabetemperatur bei.

**Kontextkontrolle.** Bei 2.048 Trainingsfolgen sinkt die Zahl der
Treffer durch die Rücksetzung von 4.559 auf 3.469 über alle Starts.
Bei 256 Trainingsfolgen sinkt die Trefferzahl ebenfalls, die NLL
wird jedoch besser. Das ist eine Kontrolle an einem bereits
trainierten Modell. Jeder Neustart entfernt sämtliche Effekte früherer
Tokens und ändert die Verteilung der gesehenen Zustände. Die
Messung isoliert daher weder die Kontextlänge noch eine einzelne
Ursache. Das Abschalten neuer synaptischer Spuren allein verschiebt
die NLL bei allen drei Datenmengen um weniger als 0,0002 Nats.

## Reproduktion

Die neun erneuten Trainingsläufe stimmen an allen vier Messzeitpunkten
mit den früheren Prosaläufen überein. Das Skript kontrolliert außerdem
die vorherigen 256 Testpassagen. Die NLL wird hier mit doppelter
Genauigkeit aus den Logits berechnet. Die Trainingszeiten summieren
sich auf 791,58 Sekunden, der maximale Speicher pro Prozess beträgt
28.652 KiB RSS.

```bash
d=docs/benchmarks
python3 -B "$d/tools/direct_signal.py" --calibrate --jobs 9 \
  --archive "$d/direct-calibration-training.tsv" --temperature-archive "$d/direct-calibration.tsv"
target/release/examples/neural_signal --calibration-frequencies ../../Messungen/token-text/gutenberg-prose \
  | diff -u "$d/direct-calibration-frequencies.tsv" -
python3 -B "$d/tools/direct_calibration.py"
```
