# Hilft mehr Zeit für die Rückwirkung eigener Antworten?

Bei der [späten Wortwahl](dialog-words-serial-selection.md) wirkten
zwei Takte in der festen regionalen Struktur zu kurz. Für den
[deutschen Dialogversuch](dialog-assistant-joint.md) ist die Frage
offen. Dort belegt bereits jedes Token zwei Takte und nach der
Eingabe folgt ein Antwortmarker. Der letzte Inhalt hat damit vor der
ersten Ausgabe mindestens vier Takte Zeit. Vom ersten erzeugten Token
bis zur nächsten Ausgabe sind es nur zwei Takte. Außerdem können im
Training neue Synapsen entstehen. Die [mathematische Laufzeitgrenze](https://github.com/SirGator/NERVA_Math/blob/2cddac9/docs/late-selection.md)
gilt nur solange die dort vorausgesetzte lokale Verschaltung vorliegt.

## Unveränderte Fragen und Ports

Wir verwenden die 12.544 Übungen, 24 Epochen, 4.704 Updates, den
Startwert 17034, dieselben 642 Portpaare und die strukturelle
Entwicklung von `all`. Jede Ausgabe ist frei bis zum eigenen
Endsignal oder bis zur Grenze von 32 Token. Bei jeder Variante
gilt im Training und im Test dieselbe zeitliche Regel.

| Plan | Leertakte vor der ersten Ausgabe | Leertakte nach jedem erzeugten Inhalt | Takte insgesamt im Training |
|---|---:|---:|---:|
| `all`, vorhandener Bezug | 0 | 0 | 18.556.416 |
| `feedback1` | 0 | 1 | 19.651.752 |
| `feedback2` | 0 | 2 | 20.747.088 |
| `prepare3` | 3 | 0 | 19.459.584 |

Bei jeder Frage gibt es genau ein abschließendes Ziel ohne folgende
Eingabe. Daher kosten zusätzliche Takte nach Antwortinhalten pro
Takt 1.396.392 − 301.056 = 1.095.336 Schritte. Der Vergleich mit
`prepare3` verschiebt zusätzliche Rechenzeit überwiegend vor die
erste Entscheidung. Sein Aufwand liegt rund ein Prozent unter
`feedback1`. Die Zeit beeinflusst auch die Kurzzeitplastizität und
die Gradienten. Aus einem Leistungsunterschied allein folgt keine
kausale Zuordnung zum Rücksignal.

## Vorab festgelegte Prüfung

Primär vergleichen wir `feedback1` mit `all`. Wir zählen bei neuen
Kombinationen in geübten Satzmustern die drei Aufgaben mit mehreren
Antwortteilen zusammen. Das sind JSON, einfacher Python-Ausdruck und
Python-Ausdruck mit zusammengesetztem Variablennamen. Im Ausgangslauf
waren es 20 + 94 + 8 = 122 von 288. Ein Teilerfolg verlangt
mindestens 36 zusätzliche Treffer, in keinem der drei Gebiete einen
Rückgang um mehr als zehn und zusammen höchstens 24 verlorene
Treffer in den übrigen fünf Gebieten. Zudem prüfen wir, ob der
Vorsprung in diesen drei Gebieten gegenüber `prepare3` mindestens
24 beträgt. `feedback2` ist ein weiterer Messpunkt zur Dosis.

Unverändert gilt das [breitere Ziel](dialog-assistant-transfer-protocol.md)
für die Achtergruppen, neuen Namen und Textstellen. Wir berichten
die gesamten freien Antworten, Aufwand, Überschneidungen und
Fehlschläge. Weitere Starts wären bei einem positiven Pilotbefund
zur Bestätigung nötig.

## Wiederholung

Der Befehl für die abschließende Prüfung setzt im selben Ordner
auch das ursprüngliche Archiv `all-17034.json.gz` voraus.

~~~sh
script=docs/benchmarks/tools/dialog_assistant_timing.py
for arm in feedback1 feedback2 prepare3
do
  python3 -B "$script" "$arm-17034.json.gz" --data "$GERMANQUAD" \
      --binary target/release/examples/neural_dialog --arm "$arm" \
      --train "$arm-17034"
done
python3 -B "$script" . --data "$GERMANQUAD"
~~~
