# Wirkt eine Anweisung weiter, wenn alle Zwischenantworten gleich sind?

Im [ersten Versuch](dialog-words-standing-rule.md) traten bereits
bei Start 16530 fehlerfreie Folgen auf. Für die unabhängige Prüfung
wählen wir vorab das wachsende Netz mit vier Übungsfragen und
unterschiedlichen Zeichen. Die Starts 16530–16532 zählen nicht mit.

## Versuchsplan

20 neue Starts 16928–16947. Je Start 18 bekannte und zwölf neue
Zweierfolgen aus sechs Zeichen, beide Richtungen vollständig
zurückgehalten. Für jede Folge gibt es zwei Durchgänge.
Der erste Reiz `1` oder `2` gibt die Position an, etwa
`1AB?` mit Ziel `A.` und `2AB?` mit Ziel `B.`. Die folgenden
Aufgaben wie `CF?` enthalten keine Ziffer mehr. Nach dem Training
werden alle Antworten frei aus den elf Ausgabeneuronen gewählt,
auch der Punkt. Jede Folge läuft ohne Neustart durch.

* `growth-distinct-n4` enthält nur verschiedene Buchstabenpaare
  und jeweils vier Aufgaben pro Anweisung. Zwei Takte pro Reiz
  und ein Takt vor der Antwort. Anfangswert des rekurrenten
  Gate-Koeffizienten −1. Strukturentwicklung und Oja aktiv.
* `growth-distinct-n1` trainiert die gleichen Aufgaben mit einer
  eigenen Anweisung für jede Frage. Die Doppelbelegungen der
  ersten und zweiten Position bleiben ausgeglichen.
* `light-distinct-n4` lässt die Topologie fest und Oja aus.
* `growth-repeat-n4` enthält zu einem Viertel gleiche Buchstaben.
* `no-write-distinct-n4` verwendet die erste Konfiguration mit
  Schreibstärke null, von Beginn des Trainings an.

Anfangs 54 Neuronen und 945 Synapsen. Vier Epochen mit insgesamt
2.160 Updates zu je 24 Fragen. 103.680 Zielzeichen und 259.200
Übergänge sowie 51.840 zusätzliche Wartetakte pro Graph. Bei der
Einzelübung ersetzt eine neue Anweisung den zusätzlichen Übergang
zwischen zwei Fragen.

## Vorab festgelegte Auswertung

Je Start erhält jede der zwölf neuen Schreibweisen sechs verschiedene
Vorgeschichten mit 15 Aufgaben. Deren Eingaben sind zweimal derselbe
Buchstabe und ein Fragezeichen. Die Folge der Buchstaben läuft durch
A bis F mit sechs möglichen Anfangspositionen. Die Ziffer erscheint
nur vor der allerersten Aufgabe. Erst die 16. Frage erfordert
verschiedene Antworten. Für einen Erfolg müssen alle 64 Antwortzeichen
auf beiden Verläufen zusammen stimmen.

**Primär** mindestens 720 zusätzliche Erfolge von 1.440 gegenüber der
Einzelübung und mehr Erfolge in wenigstens 14 der 20 Starts.
**Zuverlässigkeit** mindestens 65 von 72 Erfolgen je Start in
wenigstens 16 Starts. **Übertragung** zusätzlich 144 Paare je Start
mit 16 wechselnden neuen ungleichen Namen. Mindestens 2.304 von
2.880 vollständig richtige Paare und wenigstens 14 Starts mit
je 116 Erfolgen. Bewertet wird nur das Ende des Trainings.

Die anderen Varianten, kürzeren Zeitabstände und Interventionen
sind zur Diagnose da. Die Aufgabe erfordert ein Bit Kontext und
die jeweils neue Positionsentscheidung. Eine größere Zahl von
Regeln oder gelungene Korrekturen wären eigene Ziele.
