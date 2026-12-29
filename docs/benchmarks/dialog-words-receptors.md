# Eingabezellen mit einheitlichen Parametern ab Trainingsbeginn

Der [Eingriff nach abgeschlossener Ausbildung](dialog-words-input-ablation.md)
löscht Fähigkeiten, die das Netz im Verbund mit den zellspezifischen
Parametern gelernt hat. Könnte der Graph bei gemeinsamen Ausgangswerten
für alle 67 Eingabezellen von Anfang an andere Wege finden?

## Beobachtung

Mit einem gemeinsamen Gedächtnisfaktor und Bias in der abwechselnden
Übung ab −4 erkennt das Netz alle 864 Einzeländerungen. Bei der
Reihenfolge der Endsilben machen alle drei Netze denselben Fehler.
Bei **13.824 von 13.824 Antworten zu neuen Namen mit Definition**
beschreibt die Regel »erste Silbe gleich und dieselben Silben vorhanden«
die gesamte Ausgabe einschließlich Punkt. Das entspricht einem Ergebnis
bei [anderen Zeitkonstanten](dialog-words-kinetics.md). Gleiche
Antworten lassen den inneren Lösungsweg noch offen.

| Übung | Vereinheitlicht | Passend | Tausch | Anfang | Mitte | Ende | Alle fünf | Ganze Namen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Abwechselnd ab −4 | nichts | 285 | 0 | 285 | 163 | 145 | 0 | 0 |
| | m | 278 | 5 | 278 | 105 | 88 | 1 | 0 |
| | b | 287 | 8 | 284 | 247 | 236 | 0 | 0 |
| | m, b | 288 | 0 | 288 | 288 | 288 | 0 | 0 |
| Abwechselnd ab −1 | nichts | 288 | 0 | 0 | 288 | 288 | 0 | 0 |
| | m | 286 | 0 | 5 | 108 | 103 | 0 | 0 |
| | b | 284 | 4 | 2 | 160 | 157 | 0 | 0 |
| | m, b | 284 | 3 | 148 | 108 | 94 | 1 | 0 |
| Tausch spät | nichts | 280 | 145 | 280 | 184 | 98 | 59 | 24 |
| | m | 288 | 96 | 51 | 16 | 16 | 0 | 0 |
| | b | 280 | 0 | 152 | 184 | 184 | 0 | 0 |
| | m, b | 271 | 0 | 271 | 271 | 271 | 0 | 0 |

Jede Zahl bis »Alle fünf« hat 288 Möglichkeiten. Zu einer festen Frage
und Kategorie verlangen die vier Änderungsspalten sowohl die passende
Antwort als auch die richtige Ausgabe `?.` bei der jeweiligen
abweichenden Definition. »Ganze Namen« hat 144 Möglichkeiten und
verlangt je Name beide Kategorien, alle abweichenden Anfragen und die
Antwort ohne Definition. Bei der [späten Übung](dialog-words-suffix.md)
verringert sich die Zahl solcher Namen unter allen drei Eingriffen von
24 auf 0. Die unbeeinflussten Referenzen sind den früheren Archiven
entnommen. Alle Vergleiche nutzen die Entwicklungsstarts 16530–16532.

## Kontrolle und Kosten

Die Anpassung der Synapsen, des gemeinsamen Updates und der übrigen
Zellen läuft weiter. Bei m bzw. b entfallen ab Beginn die individuellen
Abweichungen vom Gedächtnisfaktor 0,3 bzw. Bias 0. Die Startwerte −4
und −1 gelten für den rekurrenten Anteil des gemeinsamen Updates.
166 Zellen, 3.801 Kanten, 3.816 Updates à 24 und 183.168 überwachte
Übergänge je Netz. Alle 27 neuen Netze zusammen benötigten 5.382,28
CPU-s Training, 489,21 CPU-s Messung und 0,70 CPU-s zum Einfrieren.
Höchster RSS 256.048 KiB pro Prozess.

Bei fünf früheren Anläufen war das erneute Laden eines Zwischenstands
mit gemeinsamen Eingabeparametern fehlerhaft. Die Läufe wurden gestoppt,
der Lader korrigiert und alle fünf von vorn gerechnet. Jeweils 2.151
Updates waren zuletzt protokolliert, zusammen 844,00 Sekunden Laufzeit
über die fünf Prozesse. Alle bis dahin protokollierten Lernkurven
außer der Laufzeit und alle fünf Dateien nach Epoche 2 stimmen mit den
Neustarts überein. Die abgebrochenen Läufe fließen in keine Quote ein.

~~~sh
t=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$t/dialog_word_receptors.py" "$d/receptors.json.gz"
for a in receptors kinetics suffix
do
  python3 -B "$t/dialog_word_acquisition.py" "$d/$a.json.gz" --details
done
~~~

Für frisches Training beim ersten Befehl eine freie Ausgabedatei
und `--train FREIER_ORDNER --binary NEURAL_DIALOG --jobs 5` angeben.
