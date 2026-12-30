# Wirkt die gelernte Zuordnung noch auf die Ziffernausgänge?

[Vorab festgelegte Zusatzprüfung][protocol] · [Einzelne Buchstaben](spelling.md) ·
[Auswertung der Ziffernwerte](../tools/recovery/output.py)

Bei einer falschen freien Antwort können sich die beiden
Ziffernausgänge trotzdem mit der Lernerfahrung ändern. Der
[Messlauf](../tools/recovery_output.py) hält die Zeichenfolge,
die Wartezeit und den Zustand des Modells bei der Wiederholung fest.
Er liest **vor der ersten Ausgabe** beide Logits. Jede Ziffer muss
bei der tatsächlichen Ausgabe weiterhin gegen alle Zeichenports
gewinnen. Die Logits gehen an keine zusätzliche trainierte Auslese.

## Was ein einzelner Wert bedeutet

An jedem geordneten Namenspaar wechseln wir die Reihenfolge der beiden
verschiedenen Kategorien und fragen nach beiden Namen. Die zwei
Lernwelten beantworten damit dieselben vier Fragen. Für jede Frage
bilden wir den Logit für 1 minus den Logit für 2. Die Differenz dieses
Werts zwischen Welt 12 und Welt 21 heißt D. Im Beispiel aus der
[Prüfung der Namensbindung](spelling.md) sollten bei gelungenem Abruf
die Vorzeichen von D nacheinander positiv, negativ, negativ, positiv
sein. Der Mittelwert der acht vorzeichenrichtig gewichteten
Ziffernunterschiede ist

~~~text
K = (D₁ − D₂ − D₃ + D₄) / 8.
~~~

Ein Term, der nur von der Lernwelt und dem Namen abhängt, hat in
beiden Kategorienanordnungen denselben Wert und hebt sich auf.
Dasselbe gilt, wenn eine der beiden anderen Größen fehlt. Für ein
Namenspaar ist |K| genau der kleinste erreichbare maximale Fehler,
wenn man seine acht Werte durch eine Summe beliebiger paarweiser
Effekte erklären will. Der [Nachweis in Lean][proof] gibt auch
eine Näherung an, die diesen Fehler erreicht. Die Aussage gilt für
die acht betrachteten Zahlen und lokalisiert keinen Speicherort.

| Feld | Bedingung pro geordnetem Paar |
|---|---|
| `contrast` | Wert K in Logitpunkten |
| `consistent` | Alle vier Differenzen haben das verlangte strikte Vorzeichen |
| `over01`, `over05` | Zusätzlich übersteigt jeder Betrag 0,1 beziehungsweise 0,5 |
| `preferred` | In jeder der acht Fragen bevorzugt das jeweilige Netz einzeln die richtige Ziffer gegenüber der anderen |
| `first` | In allen acht freien Ausgaben stimmt das erste Zeichen |
| `complete` | Alle acht Antworten stimmen einschließlich Punkt |

Bei `unit=lost` war der Achterblock nach A vollständig richtig und
nach AB fehlerhaft. Dies ist ein anderer Nenner als bei den üblichen
16 Fragen einer Gruppe und als beim Verlust einer Fähigkeit auf
Validierung. Bei leerem Nenner bleibt der Anteil offen. Der gleiche
Ausschnitt wird an allen Lernständen verwendet. `AB-minus-priorB`
und `AB-minus-A` sind Unterschiede derselben Starts und Paarungen.

Ein isoliertes positives K reicht nicht für vier stimmige Richtungen.
Im technischen Beispiel 18704, AB, GF und ED ergeben sich gerundet
D = (1,96, 3,36, −1,39, 3,79) und K = 0,47. Die zweite Differenz
ist positiv, obwohl die negative Richtung verlangt wird. Dieser
Start diente nur zum Prüfen des Verfahrens.

## Nachrechnung ohne Training

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/assignments/practice
python3 -B "$tools/recovery_output.py" "$p" --variables --starts 18704
python3 -B "$tools/recovery_output.py" "$p" --variables --cases 18704 --arm AB --world 21 \
  > /tmp/nerva-output-example.jsonl
p=docs/benchmarks/recovery/confirmation
python3 -B "$tools/recovery_output.py" "$p" --all --starts 18440 > /tmp/nerva-output-block.jsonl
python3 -B "$tools/recovery_output.py" "$p" --report > /tmp/nerva-output-complete.jsonl
~~~

`output-*.json.gz` enthält für jede Welt die zwei Logits, die
tatsächlichen Antworten und die Fingerabdrücke von Graph,
Zeichenfolge, Instrument und Elternarchiven. Der Prüfer gleicht
jede Antwort mit den unabhängig ausgeführten früheren Tests ab.
C0 und der Zweig nur B müssen in beiden Welten dieselben Modelle,
Ziffernwerte und Antworten ergeben. Für die zweite Aufgabenform
verwende das Verzeichnis `assignments` und `--variables`.

In der Einzelabfrage werden die Angaben zum Achterblock in
`display` wiederholt. Zähle sie nur einmal pro Namenspaar.
Die 736 Zeilen pro Welt ergeben sich aus 56 Paaren der ursprünglichen
Testliste und 128 gekreuzten Paaren mit je vier Fragen. Bei den
gekreuzten Paaren werden gleiche erste und letzte Stelle getrennt
gemessen. Die Gesamtauswertung verlangt die vollständigen 24 Starts.
Jeder Start erhält dasselbe Gewicht. `n` in der obersten Ebene zählt
Anordnungen, `n` in den einzelnen Schätzungen zählt Starts.

Zur Neuerzeugung im lokalen Trainingsverzeichnis mit Schlussständen
und Gegenproben ergänze `--models "$samples" --binary "$instrument"
--jobs 2` und verwende `"$samples"` als Eingabe. Die technische Probe
umfasste 18 Aufrufe mit zusammen 13.248 Antworten, 3,87 CPU-Sekunden
und einem maximalen Prozesswert von 68.844 KiB.

[protocol]: https://github.com/SirGator/NERVA/blob/7ebd5c2f057e6d7df9a0ef130cb4947011e74bf3/docs/research/retention-output-protocol.md
[proof]: https://github.com/SirGator/NERVA_Math/blob/6ce1ca70800834d56628f973db03092b701b24ee/docs/output-interaction.md
