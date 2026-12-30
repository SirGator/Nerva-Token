# Kann das Netz nach zwei neuen Wörtern noch zwischen ihnen wählen?

Beim [Abschreiben](dialog-words-serial-confirm.md) erreicht das Netz
1.191 von 1.200 neuen Dreierfolgen. Die [Auswahl zwischen zwei neuen
Namen](dialog-words.md) gelang in einem viel früheren Versuch nur
179-mal in 3.168 Fällen. Wir verbinden jetzt beide Anforderungen.
Ein erfundenes Wort hat in diesem Versuch keine zusätzliche Bedeutung.

## Prüfung ohne Hilfe bei der Ausgabe

`ABC|DEF1` verlangt `ABC.`, `ABC|DEF2` verlangt `DEF.`
Die Reihenfolge der beiden Wörter wird zusätzlich vertauscht. Ein
Wortpaar zählt erst, wenn alle vier Antworten bis einschließlich
Punkt frei richtig entstehen. Dieses Beispiel zeigt die Schreibweise.
Die echten Paare folgen der [ausgeglichenen Einteilung](dialog-words-serial.md).
Es gibt je 60 trainierte und 60 neue Wörter mit drei verschiedenen
Buchstaben. Jede mögliche Anordnung derselben drei Buchstaben gehört
immer zur gleichen Hälfte. Jede Kombination aus zwei Positionen und
deren Zeichen kommt in beiden Hälften gleich oft vor.

Pro Netz testen wir alle 1.770 ungeordneten Paare der neuen Wörter
sowie alle 1.770 Paare der bekannten Wörter. Wir trennen die
Buchstabenpositionen, die erste und zweite Wahl, die falsche Ausgabe
des anderen Wortes und Verwechslungen zwischen Umstellungen derselben
Buchstaben. Eine getrennte Prüfung erfasst die Auswahl zwischen zwei
einzelnen Zeichen, zwischen zwei Zweierwörtern und das Abschreiben eines
einzigen Wortes. Der Graph erhält jeden Reiz einmal. Die Ziffer
erregt allein das ihr zugeordnete Eingabeneuron. Die Eingabe wird
während der Ausgabe weder gelesen noch als Kandidatenliste benutzt.
Wir beobachten immer fünf freie Ausgaben und bewerten bis zum ersten
Punkt. Damit kennt das Netz die gewünschte Länge nicht im Voraus.

## Drei Übungspläne und zwei Zeitpunkte

Wir kreuzen die Ziffer am Schluss mit einer zweiten Bedingung, in
der die Ziffer vor dem ersten Wort steht. Die frühen und späten
Fragen enthalten genau dieselben Zeichen. Die Ziffer muss bei der
frühen Aufgabe länger wirken. Die späte Aufgabe lässt offen, bis
zu welchem Zeitpunkt beide Wörter unterscheidbar bleiben müssen.

Alle 24 Pilotgraphen mit den Startwerten 17035 bis 17038 trainieren
4.720 Updates zu je 24 Aufgaben mit 32 Kernzellen, elf direkten Ein-
und elf direkten Ausgabeneuronen und 24 Kontakten als Dichteparameter.
Ein Reiz dauert einen Takt. Zwischen Eingaben und vor der Antwort liegt
je ein weiterer Takt, zwischen Antwortzeichen keiner. Architektur und
Lernregel entsprechen dem Versuch mit Eingabepausen. Die Phasen wechseln
nach 1.180 und 2.360 Updates. Die Topologie bleibt hier fest.

* **Aufbau** beginnt mit 25, 75 und 175 Paketen zum Abschreiben von
  einem, zwei oder drei Zeichen. Dann folgen 25, 290 und 590 Pakete
  zur Auswahl zwischen zwei Wörtern der jeweiligen Länge.
  Die nächsten drei Durchgänge mischen alle diese Pakete.
* **Gemischt** ändert allein die Reihenfolge der ersten 1.180 Pakete.
  Nach der Entwicklungsphase sind die nächsten 3.540 Updates identisch.
* **Direkt** verwendet alle 4.720 Updates für die Dreierauswahl.
  Das sind mehr Zielzeichen und Takte. Dieser Plan prüft die Leistung
  bei gleicher Updatezahl, er isoliert keinen Reihenfolgeeffekt.

Primär betrachten wir die vollständigen Vierergruppen bei der **späten**
Ziffer am Ende. Ein Kandidat für neue Starts braucht mindestens
3.540 von 7.080 neuen Gruppen, mindestens 5.664 bekannte Gruppen
und mindestens drei Starts mit je 708 neuen Gruppen. Für einen
Entwicklungsvorteil verlangen wir zusätzlich mindestens 708 neue
Gruppen mehr im Aufbau als im gemischten Plan und Gewinne bei
mindestens drei Starts. Frühere Lernstände und das Voranstellen der
Ziffer dienen der Fehlersuche. Ein Erfolg betrifft die Wortauswahl
in dieser kleinen Zeichensprache, keine semantische Deutung.

## Zusätzliche Messung nach Trainingsbeginn

Wir zählen zusätzlich verschiedene Paare der freien Antworten auf `1`
und `2`. Alle Folgen ohne Punkt erhalten dasselbe Fehlersymbol. Nur bei
der späten Ziffer ist dies eine [bewiesene Untergrenze](https://github.com/SirGator/NERVA_Math/blob/6f584d5/docs/late-selection.md)
für die Zahl verschiedener Zustände am Ende des zweiten Wortes.
Bei der frühen Ziffer unterscheiden sich bereits die Vorgeschichten.
Dieses Maß verändert keines der vorab festgelegten Ziele.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_selection.py words.json.gz \
  --binary target/release/examples/neural_dialog --train words --jobs 1
~~~
