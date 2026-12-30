# Welche Anweisung verändert die Antwort?

Im [gemeinsamen Training](dialog-assistant-practice-protocol.md)
erreicht der direkte Graph mit allen Lernmechanismen im letzten Stand
**eine von 192 vollständigen Achtergruppen**. Bei gleicher Wortwahl
gelingt ein Wechsel der verlangten Python-Operation wesentlich häufiger
als ein Wechsel zwischen zwei genannten Personen. Es ist ein
Entwicklungsversuch mit einem Startwert, 17034.

## Entwicklung desselben Netzes

Die 832 geübten Aufgaben sind eine feste Stichprobe. Die drei
synthetischen Tests verlangen neue Kombinationen in vertrauten Sätzen,
die gleichen Aufgaben in anderen Sätzen oder den Umgang mit neuen
Kunstwörtern. Die 64 natürlichen Textfragen stammen aus dem zurückgelegten
Entwicklungsanteil der [GermanQuAD-Aufbereitung](dialog-assistant-transfer-protocol.md).
Die Testdatei des Korpus bleibt unangetastet.

| Epoche | Geübt /832 | Neue Paare /768 | Neu formuliert /768 | Kunstwörter /288 | Text /64 | Alle acht /192 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 192 | 198 | 127 | 48 | 0 | 0 |
| 12 | 292 | 284 | 152 | 47 | 0 | 0 |
| 18 | 346 | 329 | 150 | 45 | 0 | 0 |
| 24 | 410 | 374 | 141 | 40 | 0 | 1 |

Das vorab festgelegte breite Entwicklungsziel wird klar verfehlt.
Bei den Kunstwörtern stammen alle 40 Einzeltreffer der letzten Epoche
aus der Belegaufgabe. In 29 Fällen fehlte die Information, in elf war
eine Zahl genannt. Bei der Auswahl eines Wortes oder eines früheren
bzw. aktuellen Namens gelang kein Kunstwort. Bei den Textaufgaben
endet die Ausgabe 55-mal an der Längengrenze. Eine einzelne Ausgabe
enthält mit regulärem Stopp eine nichtleere zusammenhängende Textstelle.
Kein Zitat stimmt mit der erwarteten Textstelle überein. Die frühere
[Assistentenprüfung](assistant-protocol.md) ergibt zwei von 60 Punkten.

## Zwei richtige Entscheidungen zu denselben Inhalten

Pro Fragepaar muss das Netz etwa erst das erste und dann das zweite
Wort nennen. Beide Antworten werden aus der Ruhe frei erzeugt. Die
Prüfroutine sieht die möglichen Antworten erst bei der Auswertung.
Sie zählt auch, wann beide Ausgaben auf derselben der zwei Lösungen
beharren, beide vertauscht sind oder mindestens eine Antwort außerhalb
der beiden erwarteten Möglichkeiten liegt. Die Aufteilung wurde nach
dem ersten Training ergänzt.

| Neue Kombination in bekanntem Satz | Richtig /96 | Beide richtig /48 | Gleiche Wahl /48 | Vertauscht /48 | Außerhalb /48 | Beide richtig bei neuer Formulierung /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wort | 65 | 18 | 28 | 0 | 2 | 0 |
| Änderung | 48 | 5 | 37 | 1 | 5 | 0 |
| Beleg | 46 | 2 | 42 | 4 | 0 | 2 |
| Vergleich | 50 | 9 | 32 | 7 | 0 | 3 |
| Python lesen | 43 | 9 | 13 | 0 | 26 | 3 |
| JSON | 20 | 3 | 0 | 0 | 45 | 0 |
| Ausdruck | 94 | 46 | 0 | 0 | 2 | 0 |
| Zusammengesetzter Name | 8 | 2 | 0 | 0 | 46 | 0 |
| **Gesamt** | **374** | **94** | **152** | **12** | **126** | **8** |

Bei den geübten Satzmustern nimmt die Zahl vollständig richtiger
Anweisungspaare von 11 über 34 und 52 auf 94 zu. Bei den neuen
Formulierungen sind am Ende nur acht solcher Paare richtig.
[Die Formatkontrolle](dialog-assistant-format.md) zeigt zusätzlich,
warum die Einzelquote allein für den Modellvergleich ungeeignet ist.

## Trainingszustand und Nachprüfung

642 direkte Eingabe- und 642 Ausgabeports, ursprünglich 192 innere
Neuronen. In der Entwicklung kommen 32 Zellen mit 64 Relaiskontakten
hinzu. Bis zum Ende der Stabilisierung entstehen außerdem 768
Synapsen, 96 werden entfernt. Nach dem Fine-Tuning bleiben 1.508
Neuronen und 59.146 Synapsen. 4.704 Updates mit 301.056 Fragen,
9.278.208 Übergängen und 1.396.392 Zielereignissen. 694,51 s
Trainingsdauer, 652,63 CPU-Sekunden, 471.672 KiB Prozessspeicher und
842 MiB abgetasteter GPU-Speicher. Die vier Prüfungen verbrauchen
zusammen 30,76 s und 30,18 CPU-Sekunden bei maximal 308.324 KiB.
Das eingefrorene Modell einschließlich Vokabular belegt 3.860.795 Bytes.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_choice.py" "$d/dialog-assistant/all-17034.json.gz" \
  --data "$GERMANQUAD"
~~~

[Archiv](dialog-assistant/all-17034.json.gz) · [Prüfung](tools/dialog_assistant_choice.py) · [Kontrolltests](tools/test_dialog_assistant_choice.py)
