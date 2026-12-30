# Die richtigen Zeichen in der richtigen Reihenfolge

Dieser Pilot wird vor dem ersten Lauf festgelegt. Bei [zwei Zeichen](dialog-words-speed.md)
ließ sich die Kopierregel häufig auf neue Paare übertragen. Jetzt trennen
wir Kenntnis der einzelnen Zeichen, Kenntnis ihrer paarweisen Kombinationen
und korrekte Ausgabe einer längeren unbekannten Folge. Die Trennung von
Inhalt und Reihenfolge ist durch [Untersuchungen zum Wortlernen](https://www.sciencedirect.com/science/article/pii/S0022096513001495)
angeregt. Ein Ergebnis an sechs künstlichen Zeichen erlaubt keine
Aussage über den biologischen Mechanismus.

## Einfache Aufgabe, streng getrennte Beispiele

Auf `ACB?` soll `ACB.` folgen. Das direkte neuronale Modell erzeugt in
jeder Prüfung genau fünf Zeichen mit Rückkopplung der eigenen Ausgabe.
Für die Wertung zählt alles bis einschließlich des ersten Punkts. Der
Generator erhält weder die Zielantwort noch ihre Länge. Die fünf Stellen
reichen auch für die vierstellige Zusatzprüfung. Kein Zeichen wird aus
der Eingabe nachträglich in die Antwort kopiert.

Für jede Initialisierung werden die sechs Zeichen auf die Positionen
0 bis 5 verteilt. Wir wählen zehn von zwanzig Dreiermengen. Für jedes
`i` von 0 bis 4 nehmen wir `{i,i+1,5}` und `{i,i+1,i+3}`, wobei die
Additionen modulo fünf erfolgen. Die übrigen zehn Mengen bleiben dem
Test vorbehalten. Pro Menge verwenden wir alle sechs Permutationen.

Jedes Zeichen steht pro Position zehnmal in jeder Hälfte. Jedes geordnete
Paar verschiedener Zeichen erscheint an beliebigen zwei fest gewählten
Positionen **genau zweimal** in jeder Hälfte. Die [Tests](tools/test_dialog_word_serial.py)
prüfen diese Eigenschaften für jede Initialisierung. Keine Umstellung eines
Prüfwortes ist im Training. Damit können wir messen, ob das Netzwerk alle
sechs Umstellungen herausbildet und einen bloßen Austausch der Positionen
von einem Verlust einzelner Zeichen unterscheiden.

## Übungsverlauf

Sechs Startwerte 17035 bis 17040. Je elf feste Ein- und Ausgabeports,
24 innere Zellen, Gradparameter 20, zwei Takte je Zeichen. Der Aufbau
bleibt für diesen Vergleich konstant. Zellparameter und Synapsengewichte
sind trainierbar, kurzzeitige Spuren aktiv. Alle drei Varianten verwenden
1.500 Updates mit je 24 Aufgaben. Auswertung nach jeweils 375 Updates.

| Übungsplan | Einzelzeichen | Paare | Dreierfolgen | Zielereignisse | Übergänge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kurze zuerst | 3.600 | 10.800 | 21.600 | 126.000 | 216.000 |
| Gleiche Gruppen gemischt | 3.600 | 10.800 | 21.600 | 126.000 | 216.000 |
| Nur Dreierfolgen | 0 | 0 | 36.000 | 144.000 | 252.000 |

Im ersten Viertel von `short` kommen erst 75 Updates mit einem Zeichen,
dann 300 mit zwei Zeichen. Jedes weitere Viertel mischt 25, 50 und 300
Updates der drei Längen. `mixed` mischt exakt dieselben 1.500 Gruppen.
`triple` hat mehr Zeichen und mehr Dreierbeispiele. Nur die beiden
ersten Pläne isolieren den Einfluss der Reihenfolge.

## Vorab festgelegte Bewertung

Primär zählen am Ende pro Plan 60 Gruppen aus zehn neuen Dreiermengen
und sechs Starts. Jeder Punkt verlangt alle sechs Reihenfolgen mit
genau richtigem Abschluss. Für einen Kandidaten zur Wiederholung
verlangen wir mindestens 42 Gruppen, darunter bei mindestens vier
Starts je sieben, sowie mindestens 342 von 360 bekannten Dreierfolgen.
Einen Vorteil der kurzen Vorübungen nehmen wir erst bei wenigstens sechs
zusätzlichen Gruppen gegenüber `mixed` und mehr Treffern an mindestens
vier der sechs Starts als Hinweis auf. Eine Bestätigung benötigt neue
Starts.

Wir zählen zusätzlich pro Wort die drei Positionsentscheidungen, die
richtige Länge, das vollständig erhaltene Zeicheninventar in beliebiger
Reihenfolge mit Abschluss und die richtige Folge ohne Forderung nach
dem Abschlusspunkt. Weitere Aufgaben pro Start betreffen sechs einzelne
Zeichen, 30 kurze Paare, 90 Dreierfolgen mit zwei gleichen Zeichen,
sechs mit drei gleichen Zeichen und sämtliche 360 Viererfolgen aus
verschiedenen Zeichen. Sie entscheiden nicht über die Auswahl.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial.py serial.json.gz \
  --binary target/release/examples/neural_dialog --train serial --jobs 2
python3 -B docs/benchmarks/tools/dialog_word_serial.py serial.json.gz
~~~
