# Übertragung auf gemischte Namenspaare

[Festlegung vor der Zusatzmessung][plan] · [Erste Grammatik](confirmation/README.md) ·
[Zweite Grammatik](assignments/README.md)

Wie oft kann ein Netz die Regel bei einer neuen Kombination von
Schreibweisen anwenden, sobald es die ursprüngliche Lernschwelle
erreicht? Diese **ergänzende** Prüfung verwendet dieselben Modellstände
und Starts. Die ersten Blöcke der Hauptstudie waren bei der Festlegung
schon bekannt. Es gibt weder zusätzliches Lernen noch eine weitere
unabhängige Stichprobe.

## Was jeweils neu ist

Kombiniere jeden der acht regulären Testnamen mit jedem der acht
Namen AA bis HH. Beide Reihenfolgen sind vertreten. Für jede der
128 Anordnungen gibt es vier mögliche Belegungen, zwei mögliche
Bezugsnamen und zwei Lernwelten. In den beiden Welten ist die Eingabe
gleich und die Zielziffer wechselt. Die Ausgabe muss auch den Punkt
enthalten. Jeder der 16 Fälle einer Gruppe muss stimmen, damit die
Gruppe zählt. Pro Zeitpunkt und Start ergeben sich 2.048 Antworten.
Je 512 davon betreffen den linken oder rechten Namen in regulärer
oder verdoppelter Schreibweise. Der [Generator](../tools/recovery/transfer.py)
prüft die Namen und lässt jeden Fall vom Interpreter der jeweiligen
Aufgabenform auflösen.

Auf jeder kurzen Lernkurve zählt als erste Zielzeit der Beginn von
zwei aufeinanderfolgenden Messungen mit mindestens 90 % richtigen
Antworten und mindestens 25 % vollständigen Gruppen. Drei Fragen sind
getrennt zu lesen.

1. Wann tritt das auf der **ursprünglichen Validierung** ein? Ohne
   solche Serie bleibt eine Aussage zum selben Zeitpunkt offen.
2. Erfüllt das Netz an **beiden vorgegebenen Zeitpunkten** auch
   auf gemischten Namen das Ziel? `through_end` verlangt zusätzlich
   den letzten Messpunkt. Zwischenzeitliche Rückfälle sind möglich.
   `at_validation` und `through_end` haben nur die Starts mit gültiger
   Validierungsserie im Nenner. `joint` und `joint_end` beziehen
   sich auf alle Starts.
3. Wann gelingt es auf der **eigenen Kurve der gemischten Namen**?
   Der Berechnung von D2 liegen für jede Vorgeschichte die Zeiten für
   eine neue Zuordnung minus die Zeiten für die alte Zuordnung auf
   anderen Namen zugrunde. Von diesem Vorteil nach A und B wird der
   Vorteil nach der Vorübung A′ und B abgezogen. Zeiten ohne
   beobachtete Serie bleiben am letzten möglichen Serienbeginn
   begrenzt. Das sind 9.216 Beispiele in der kurzen Übung und
   276.480 in der langen A-Übung. Die Zahl der beobachteten Serien
   steht daneben. Die Differenz zur ursprünglichen Messung wird
   zwischen denselben Starts berechnet.

## Einen Antwortsatz prüfen

Im Wurzelverzeichnis von Nerva_Tokens genügt für den technischen
Probelauf der zweiten Grammatik folgender Aufruf.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/assignments/practice
python3 -B "$tools/recovery_transfer.py" "$p" --variables --starts 18704
python3 -B "$tools/recovery_transfer_results.py" "$p" --variables \
  --cases 18704 --arm AB-early-untrained --epoch 1 --world 21 > /tmp/nerva-mix.jsonl
~~~

Die 1.024 Zeilen stammen aus dem ersten gespeicherten Fortschritt
nach zwei Updates, 48 Beispielen und 96 Zielzeichen. Die erste
Zeile enthält `GF=S|AA=S|GF?` mit Ziel und tatsächlicher Ausgabe
`2.`. Die andere Welt verlangt `1.`. Das Feld `practice` kennzeichnet
den technischen Start. Er wird von der Hauptauswertung ausgeschlossen.
Die Probe umfasst 15 Zweige, zwei Welten, je 17 Modellstände und
insgesamt 522.240 freie Antworten. Die Ausführung der 510 Messungen
benötigte 140,80 CPU-Sekunden. Die größte gemessene Prozessgröße
betrug 44.264 KiB.

## Alle Messungen prüfen und zusammenfassen

~~~sh
p=docs/benchmarks/recovery/confirmation
python3 -B "$tools/recovery_transfer.py" "$p" --starts 18440
python3 -B "$tools/recovery_transfer.py" "$p"
python3 -B "$tools/recovery_transfer_results.py" "$p"
p=docs/benchmarks/recovery/assignments
python3 -B "$tools/recovery_transfer.py" "$p" --variables
python3 -B "$tools/recovery_transfer_results.py" "$p" --variables
~~~

`mixed-*` enthält die Rohantworten und Prüfsummen. `transfer-*`
verknüpft sie mit den Trainingsarchiven und enthält die je Start
nachrechenbaren Werte. Der erste Aufruf kontrolliert nur einen
Dateiblock. Die [Gesamtauswertung](../tools/recovery_transfer_results.py)
verlangt je Grammatik alle 24 Starts und identische Validierungszeiten
wie in der ursprünglichen Rechnung. `--all` liefert pro Start eine
JSON-Zeile. Die 95-%-Intervalle sind beschreibend. Sie verwenden
ganze Starts als unabhängige Einheiten.

Für eine neue Messung auf lokalen Modellen verwende das jeweilige
Trainingsverzeichnis als Eingabe, ergänze `--models "$samples"
--binary "$training" --jobs 2` und bei der zweiten Grammatik zusätzlich
`--variables`. Das [Messprogramm](../tools/recovery_transfer.py)
prüft vor und nach jedem Aufruf die Modellbytes gegen das
ursprüngliche Manifest. Vorhandene vollständige Messdateien werden
nachgerechnet. Die ersten Lernverläufe enthalten 19 Zweige je Welt.
Die zweite Grammatik enthält 15 einschließlich der längeren
B-Übung. Ein Erfolg betrifft genau diese neue Kombination bekannter
Zeichen. Er lässt weiterhin offen, wie das Netz die Regel umsetzt.

[plan]: https://github.com/SirGator/NERVA/blob/f23fefa27a7840aff42bfb3c65c0cd2a65d2243f/docs/research/retention-transfer-protocol.md
