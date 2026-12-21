# Mehrskaliger Speicher bei verzögertem Kopieren

```sh
cargo run --locked --release --example memory_copy
```

Der Versuch verwendet denselben Generator wie das bestehende
Delayed-Copy-Beispiel. Er teilt die 81 möglichen vierstelligen
Nutzlasten aus drei Symbolen in 54 Trainings-, 12 Validierungs-
und 15 Testfolgen. Die Aufteilung bleibt über alle Abstände und
Seeds gleich. Eine Folge enthält Nutzlast, ein Trenntoken plus
0, 16 oder 64 zusätzliche Trenntoken und eine Kopie der Nutzlast.
Das Modell sagt die vier Kopiersymbole autoregressiv aus der
jeweils korrekten bisherigen Eingabe vorher. Der Verlust bewertet
ausschließlich diese vier Vorhersagen. Die Präfixzustände werden
im Training aufgezeichnet, damit der Gradient sie erreichen kann.

Je Seed und Abstand starten Standard-Readout und mehrskaliger
Readout mit demselben kontinuierlichen Backbone mit 32 Neuronen,
vier Schichten, vier ausgehenden Kanten pro Neuron und vier
internen Schritten pro Token. Beide erhalten 20 vollständige
Trainingsupdates aus denselben Daten. Der mehrskalige Readout
verwendet einen Mischanteil von 0,35 und trainiert zusätzlich die
zwei Retentionen ab 0,90 und 0,99 mit SGD. Der aktive Speicher
fügt 16 Zustandswerte und ein weiteres Tape hinzu.
Die Testdaten dienen ausschließlich der Auswertung. Pro Seed
umfasst jede Testmessung 60 vorhergesagte Kopiersymbole.

Gemessen auf CPU mit NERVA `dba1c8b` und NERVA Token `798788f`.
Die [Einzelwerte](multiscale-delayed-copy.csv) enthalten fünf
Seeds, beide Splits und die gelernten Retentionen.

## Mittlere Testergebnisse

| Zusätzliche Trenntoken | Standard Verlust | Mehrskalig Verlust | Standard Genauigkeit | Mehrskalig Genauigkeit |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,1284 | 1,1339 | 26,3 % | 26,0 % |
| 16 | 1,1292 | 1,1297 | 25,7 % | 27,7 % |
| 64 | 1,1292 | 1,1289 | 25,7 % | 27,7 % |

Beide Varianten bleiben unter der Trefferquote von 33,3 Prozent
einer gleichverteilten Vorhersage über die drei Nutzsymbole.
Die kleinen Unterschiede im Testverlust wechseln das Vorzeichen
und liegen in allen Fällen über der Referenz `ln(3)`.
Der Versuch liefert bei diesen Modell- und Trainingsbudgets keinen
Nachweis für zuverlässigen Abruf über die Verzögerung.
