# Das große M allein erklärt die falschen Operatoren nicht

Der [vorab festgelegte Vergleich](dialog-labels-protocol.md) scheitert.
Im Modell mit engster Zuordnung von M zur Multiplikation (`tied`)
erscheint bei der expliziten Anweisung nach 24 Epochen kein einziger
Stern als erkannter Rechenoperator. Das gilt auch für das Modell mit
ausgeglichener Gesamthäufigkeit (`balanced`). **Beide verfehlen
alle 20 echten Multiplikationen.** Von 160 Anforderungen löst
`balanced` sechs mehr vollständig als `tied`. Das Ziel waren acht
zusätzliche Treffer und mindestens 40 weniger falsche Multiplikationen
bei erhaltenen richtigen Entscheidungen.

Alle drei Graphen haben 514 identische Ports pro Richtung und identische
Tokenhäufigkeiten auf Eingabe- und Zielseite. Wir ändern die gemeinsamen
Vorkommen von markiertem M und Q mit den Operationen. Die ursprüngliche
[Schreibweisenbeobachtung](dialog-instructions.md) betraf einen anderen
Trainingssatz ohne Markierungen und bleibt gültig. Sie lässt sich
durch diese Änderung der Datenverteilung nicht gezielt nachvollziehen.

## Freie Antworten je 160 Testaufgaben

„Kurz“ und „genau“ sind die [zwei vorherigen Formulierungen](dialog-instructions.md).
Die Kleinschreibung ändert nur den Anfangsbuchstaben von Markdown.
Die beiden Sternspalten zählen einen erkannten Multiplikationsoperator,
unabhängig von Name und Zahl, bei der genauen Großschreibung. Die letzte
Spalte zählt unveränderte Ausgaben bei Änderung der Großschreibung.

| Training | Epoche | kurz | genau | beides | kleingeschrieben | richtiger Stern /20 | falscher Stern /140 | unverändert |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tied | 18 | 13 | 6 | 2 | 7 | 0 | 4 | 136 |
| tied | 24 | 16 | 5 | 3 | 3 | 0 | 0 | 127 |
| balanced | 18 | 25 | 11 | 8 | 11 | 0 | 0 | 152 |
| balanced | 24 | 25 | 11 | 9 | 13 | 0 | 0 | 156 |
| uniform | 18 | 16 | 6 | 5 | 6 | 13 | 11 | 146 |
| uniform | 24 | 17 | 3 | 2 | 3 | 14 | 27 | 138 |

Die Verteilung der erkannten Operatoren ist weiterhin stark einseitig.
In Epoche 24 erscheint in `tied` bei 71 Antworten `<` und in `balanced`
bei 95 Antworten `-`. Jede der acht Operationen wird genau 20 Mal
verlangt. `uniform` erzeugt bei dieser Anweisung 41 Multiplikationen.
Auf die Abwesenheit eines bestimmten Fehlers lässt sich kein sicherer
Lernerfolg stützen.

## Andere Prüfgruppen

Vollständig richtige Ausdrücke von je 256. Die letzte Spalte misst
160 Aufgaben, die bereits in der [ursprünglichen Untersuchung](dialog-wording.md)
ausgewertet wurden. Sie ist eine Teilmenge der ersten fünf Gruppen.

| Variante | Epoche | Kombination | Reihenfolge | Paraphrase | Name | Ziffern | neue Formulierung | gemeinsame 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tied | 18 | 238 | 220 | 204 | 0 | 57 | 49 | 89 |
| tied | 24 | 240 | 226 | 176 | 0 | 62 | 76 | 87 |
| balanced | 18 | 239 | 227 | 214 | 0 | 58 | 94 | 94 |
| balanced | 24 | 237 | 210 | 214 | 0 | 52 | 83 | 94 |
| uniform | 18 | 237 | 242 | 150 | 0 | 46 | 14 | 82 |
| uniform | 24 | 237 | 224 | 210 | 0 | 50 | 32 | 90 |

## Gleicher Aufwand

Ein Start 16463, je 6.048 Updates, 8.230.656 Übergänge und 1.225.728
Ziele. Alle Endgraphen haben 1.220 Neuronen und 47.620 Synapsen.
Die GPU-Läufe enthalten je 32 neue Neuronen, 760 neue Verbindungen
zwischen bestehenden Zellen und 94 entfernte Kanten.

| Variante | Trainingszeit s | Spitzen-RSS KiB | GPU abgetastet MiB | Auswertung Epoche 24 GPU s | Epoche 18 CPU s |
|---|---:|---:|---:|---:|---:|
| tied | 1101,4 | 391.412 | 618 | 8,23 | 63,10 |
| balanced | 1197,3 | 383.464 | 618 | 8,47 | 62,28 |
| uniform | 1151,6 | 388.712 | 682 | 8,24 | 55,52 |

Die Zeitwerte sind durch andere Berechnungen auf dem Rechner beeinflusst.
Die [sechs Archive](dialog-labels/) enthalten je 2.016 frei generierte
Antworten sowie die Prüfsummen. Kein erzeugter Code wird ausgeführt.

~~~sh
for f in docs/benchmarks/dialog-labels/*.gz
do
  python3 -B docs/benchmarks/tools/dialog_label_runs.py "$f"
done
~~~
