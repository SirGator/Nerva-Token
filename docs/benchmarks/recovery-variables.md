# Variablen als zweite Aufgabenform

**Entwicklung mit vier neuen Starts, nur Validierung.** Drei Netze
erreichen die Vorgaben für die erste Aufgabe A. Bei allen drei
verschwinden nach der zweiten Aufgabe B sämtliche vollständigen
Regelgruppen auf neuen Namen. Nur ein Start erfüllt gleichzeitig das
Erwerbskriterium für A und das Lernkriterium für B. Das schränkt die
Aussage zur Interferenz ein.

[Generator](tools/recovery/variables.py) · [Rohantworten](recovery/variables-development.json.gz)
· [Prüfung](tools/recovery_variables_check.py) · [Ursprünglicher Versuch][protocol]

## Aufgabe

Die Oberfläche beschreibt jetzt Zuweisungen. Das Fragezeichen steht
im folgenden Beispiel für die gerade zugewiesene Kategorie. In Welt 12
ergibt M die Antwort `1.` und N die Antwort `2.`. In Welt 21 sind die
Antworten vertauscht. Ein Ausrufezeichen fragt in diesem Beispiel
nach dem geübten Fakt über die Variable.

~~~text
AB=M|CD=N|AB?        → 1.
AB=M|CD=N|CD?        → 2.
AB=M|CD=N|EF=CD|EF?  → 2.
~~~

Bei der dritten Frage muss der Ausdruck rechts vom letzten
Gleichheitszeichen aufgelöst werden. Ein separater Interpreter führt
die Zuweisungen der Reihe nach aus und prüft vorab jede Lösung.
Ungültige oder mehrfache Deklarationen werden abgewiesen. Das Netz
erhält ausschließlich Zeichen. Es erhält weder den Interpreter noch
eine Auflösung des Verweises. Die beiden freien Ausgabezeichen müssen
genau stimmen.

Die Frageart wird erst nach dem Namen sichtbar. Jede Aufgabe dauert
drei Takte länger als im [ersten Format](recovery-acquisition.md).
Gleich bleiben die Aufgabenziele, das Gegenprüfen beider Welten, die
Verteilung von Namen und Kategorien, die Zahl der Präsentationen
und die 23 Zeichenports. Die vier Startnummern 18700 bis
18703 bestimmen eigene Paarungen, Initialisierungen und Reihenfolgen.
Es handelt sich um eine Prüfung der Oberflächenabhängigkeit innerhalb
derselben abstrakten Aufgabe. Sie erlaubt keine Schlussfolgerung über
beliebige Programme oder über unbekannte Zeichen.

## Was an der Validierung gelingt

A erhält 48 Durchgänge, B acht. Jeder Eintrag zur neuen Regel zählt
**richtige Antworten von 896 und vollständige Gruppen von 56**.
Eine Gruppe enthält 16 zusammengehörige Antworten. Die Kriterien [der
ersten Aufgabe][protocol] wurden unverändert angewandt.

| Start | A erworben | Neue Regel vor B | Neue Regel nach B | Neue Regel von B | B gelernt | Verlust der neuen Regel von A |
|---|---|---|---|---|---|---|
| 18700 | ja | 862 und 48 | 620 und 0 | 817 und 18 | ja | ja |
| 18701 | ja | 844 und 30 | 668 und 0 | 755 und 0 | nein | ja |
| 18702 | ja | 838 und 26 | 570 und 0 | 746 und 7 | nein | ja |
| 18703 | nein | 764 und 1 | 616 und 0 | 793 und 9 | ja | Erwerb fehlt |

Beim letzten Start wäre es falsch, den Rückgang als Verlust einer
beherrschten Fähigkeit zu zählen. Auch die Schwäche der Verweise ist
schon **vor** B sichtbar. Auf neuen Namen werden bei den vier Starts
0, 0, 2 und 0 Gruppen von je 56 vollständig gelöst.

| Start | Fakten erhalten | Bekannte Regel erhalten | Differenz in Prozentpunkten |
|---|---:|---:|---:|
| 18700 | 59,5 % | 68,0 % | +8,5 |
| 18701 | 53,6 % | 76,6 % | +23,1 |
| 18702 | 62,4 % | 68,5 % | +6,1 |
| 18703 | 54,2 % | 68,1 % | +14,0 |

Der Nenner umfasst die zuvor richtigen Einzelantworten auf der
Validierung mit bekannten Namen in neuen Paaren, höchstens 256 je
Aufgabe und Start. Der Unterschied beträgt im Mittel +12,9 Punkte,
die Stichprobenstandardabweichung 7,5 Punkte. Dies ist ein
Entwicklungswert ohne nachgelagerte Scheinkorrektur. Ein höherer
Einzelerhalt kann neben dem vollständigen Ausfall der Gruppen stehen.

## Folgetest mit mehr Übung für B

Prüfe auf denselben acht eingefrorenen A-Zuständen getrennte
B-Abschnitte mit **16 und 24 Durchgängen**. Behalte den bisherigen
A-Abschnitt und die Anfangsbedingungen bei. Die B-Abschnitte beginnen
jeweils direkt ab A. Die Lernphasengrenzen liegen wieder bei einem
Viertel und der Hälfte des jeweiligen Gesamtbudgets. Die Änderung
betrifft dadurch auch die Länge der einzelnen Phasen. Berichte
alle acht, 16 und 24 Durchgänge unabhängig vom Ausgang.

Zähle, wie viele der drei Starts mit A-Erwerb B lernen und wie viele
davon die neue A-Regel verlieren. Als ausreichend für eine ergänzende
B-Bedingung betrachten wir mindestens zwei der drei mit gleichzeitig
belegtem B-Lernen und A-Verlust. Falls beide längeren Pläne dieses
Ziel erreichen, erhält der kürzere Vorrang. Die direkte Vergleichsgröße
bleibt das ursprüngliche Budget mit acht Durchgängen. Erst nach der
Auswertung der Hauptstudie wird die unabhängige Bestätigung auf neuen
Startnummern vorab festgelegt.

## Aufwand und Kontrolle

16 vollständige Trainingszweige mit 114.688 Updates, 5.505.024
Zielzeichen und 40.599.552 Übergängen. Hinzu kommen 408 Auswertungen
eingefrorener Modelle. Die gemessenen Prozesse benötigten zusammen
1.829,49 CPU-Sekunden, davon 1.657,19 für Training. Größter
Einzelprozess 136.412 KiB. Der Rechner und der Bau des
CPU-Programms sind in der [Anleitung](recovery/confirmation/README.md)
beschrieben. Der Pilot wurde zweimal mit SIGTERM unterbrochen.
Die Ursache ist unbekannt. Die erneute Ausführung bestätigte
die fertigen Zweige. Die [33 erhaltenen Zwischenstände](recovery/variables-retry-18702.json)
aus drei unfertigen Zweigen stimmten einschließlich Optimierer und
Modell-Export mit den Wiederholungen überein. Die Laufzeit der
abgebrochenen Versuche ist in den obigen Kosten nicht enthalten.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/variables-development.json.gz
python3 -B "$tools/recovery_variables_check.py" "$p" --deep
python3 -B "$tools/recovery_variables_check.py" "$p" --all
python3 -B "$tools/recovery_variables_check.py" "$p" --cases 18700 --arm AB --world 12 > /tmp/nerva-variable-cases.jsonl
# Neu erzeugen mit dem Trainingsprogramm aus der Anleitung
root=$(mktemp -d)
python3 -B "$tools/recovery_variables.py" "$root" --binary "$training" --jobs 2
~~~

[protocol]: https://github.com/SirGator/NERVA/blob/cb08b836446dbd4e7de68e78c8d5e5dec7aa6064/docs/research/retention-protocol.md
