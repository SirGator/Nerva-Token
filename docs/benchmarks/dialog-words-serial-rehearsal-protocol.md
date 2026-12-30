# Genügt mehr Übung für die späte Auswahl eines neuen Wortes?

Beim [Schreiben von Dreierwörtern](dialog-words-serial-practice.md)
stieg die Zuverlässigkeit mit der Übungszeit stark an. Bei der
[Auswahl zwischen zwei Dreierwörtern](dialog-words-serial-tempo.md)
bleibt der Lernverlauf nach 4.720 Updates ansteigend. Wir testen,
wie weit derselbe Graph mit mehr Übung auf denselben Aufgaben kommt.

## Plan vor dem Langlauf

Wir verwenden die vier Starts 17035 bis 17038 als Pilot und die
`feedback`-Zeitfolge. Für jede Frage werden acht Eingabezeichen
ohne Lücke präsentiert. Nach der Ziffer und jedem eigenen Buchstaben
vergehen zwei weitere Takte bis zur nächsten Entscheidung. Geübt wird
wieder ausschließlich die späte Auswahl. Nach 1.180 Updates endet
die Entwicklung, nach 2.360 die Stabilisierung. Der bekannte Plan mit
4.720 Paketen wird insgesamt viermal vorgelegt. Die zusätzlichen
14.160 Updates gehören alle zur Feinabstimmung. Jedes Netz sieht
453.120 Übungen und 1.812.480 reguläre Zielzeichen. Es kommen keine
neuen Wörter ins Training. Das Testverfahren bleibt unverändert.

| Plan | Kernzellen zu Beginn | Langfristiges Lernen |
|---|---:|---|
| `feedback` | 32 | Bisheriges Training |
| `cue-separate` | 32 | Dazu [getrennte Vergleiche der Aufträge](dialog-words-serial-roles-protocol.md) |
| `plastic` | 32 | Dreiphasige Strukturentwicklung und lokale Gewichtsänderungen |
| `wide` | 64 | Bisheriges Training mit mehr Kernzellen |

Die letzten beiden Pläne verwenden das gleiche reguläre Lernziel wie
`feedback`. Jedes Eingabeneuron hat zu Beginn 24 Synapsen zum Kern und jedes
Ausgabeneuron 24 eingehende Synapsen aus dem Kern. Hinzu kommen drei
Rückverbindungen pro Ausgabe und zwölf rekurrente Kontakte pro Kernzelle.
Der Strukturversuch testet mehrere aktivierte Regeln zusammen. Der
breitere Graph benötigt von Anfang an mehr Ressourcen. Der Vergleich
der Lernsignale hat für dieselben Zeichen zusätzliche Vergleiche.
Für die beiden früher gemessenen Varianten müssen die ersten vier
Exporte und freien Ausgaben vollständig reproduziert werden.

## Entscheidung

Primär prüfen wir `feedback` nach 18.880 Updates. Gelingen mindestens
3.540 von 7.080 neuen und 5.664 von 7.080 bekannten vollständigen
Gruppen und bei mindestens drei Starts jeweils 708 neue Gruppen?
Jede Gruppe verlangt beide Ziffern in beiden Wortreihenfolgen mit
dem richtigen Punkt. Für einen Vorteil der längeren Übung verlangen
wir zusätzlich 708 neue Gruppen mehr als nach 4.720 Updates und einen
Gewinn bei mindestens drei Starts.

Für die drei weiteren Pläne berichten wir die gleichen absoluten
Grenzen und den Gewinn gegenüber `feedback` bei 18.880 Updates. Ein
Vorteil verlangt dieselben 708 zusätzlichen Gruppen und drei Gewinne
bei maximal 354 verlorenen bekannten Gruppen. Wir zeigen alle
Zwischenwerte für die neuen Gruppen und prüfen die beiden Rollen,
die Auswahl der Anfangsbuchstaben und die tatsächlichen Kosten.
Die vier Starts sind für die Fehlersuche bestimmt. Sie reichen nicht
für eine unabhängige Bestätigung.
