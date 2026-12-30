# Die späte Ziffer kommt für den ersten Buchstaben zu spät

**Keine der zwölf Messungen mit später Ziffer löst ein neues Wortpaar
in allen vier Varianten.** Die Ziffer kommt in diesem Aufbau erst
beim zweiten Ausgabebuchstaben an. Damit war das Hauptziel schon
durch die Zeitplanung unerreichbar. Wir behalten diesen negativen
Versuch als Kontrolle und [prüfen einen zusätzlichen Takt](dialog-words-serial-tempo-protocol.md).

## Was das Netz wirklich ausgibt

Bei `ABC|DEF1` ist `ABC.` gefragt, bei `ABC|DEF2` dagegen `DEF.`
Jedes Paar kommt zusätzlich in umgekehrter Reihenfolge vor. Ein
Treffer erfordert das ganze Wort mit Punkt. Die Vierergruppe erfordert
alle vier Treffer. Je Übungsplan und Ziffernposition fassen wir vier
Startwerte zusammen. [Versuchsplan und Schwellen](dialog-words-serial-selection-protocol.md)
wurden vor den Messungen festgelegt.

| Ziffer | Übungsplan | Erstes neues Wort / 14.160 | Zweites neues Wort / 14.160 | Neue Gruppen / 7.080 | Bekannte Gruppen / 7.080 |
|---|---|---:|---:|---:|---:|
| spät | Aufbau | 5 | 1.863 | 0 | 0 |
| spät | Gemischt | 12 | 1.956 | 0 | 0 |
| spät | Direkt | 5 | 6.910 | 0 | 0 |
| früh | Aufbau | 601 | 10.483 | 13 | 13 |
| früh | Gemischt | 40 | 4.142 | 0 | 0 |
| früh | Direkt | 1.281 | 13.711 | 96 | 138 |

Die 96 vollständigen Gruppen verteilen sich auf 0, 36, 60 und 0 je
Start. Auch die frühe Ziffer liegt weit vom Ziel von 3.540 neuen
Gruppen entfernt. Direkt enthält mehr Dreieraufgaben als die beiden
anderen Pläne. Bei später Ziffer schreiben die gemischt trainierten
Netze 220 von 240 einzelnen neuen Dreierwörtern richtig ab. Die beiden
Fähigkeiten lassen sich in diesen Versuchen gut auseinanderhalten.

## Warum der erste Buchstabe entscheidend ist

Die [regionale Verschaltung](../../src/model/neural_token/regions.rs)
hat bei diesen festen Graphen keine direkte Synapse vom Eingang
zur Ausgabe. Ein äußerer Reiz verändert zuerst das Eingabeneuron.
Im nächsten Takt kann sich der Kern ändern. Erst im dritten Takt
kann sich die Ausgabe dadurch ändern. Die Auswertung erfolgte nach
dem Zifferntakt und einem Leertakt. Das ist derselbe
[bereits in Lean untersuchte Grenzfall](https://github.com/SirGator/NERVA_Math/blob/6f584d5/docs/answer-delay.md)
wie im [Laufzeittest mit Kurzzeitspuren](../../src/model/neural_token/period_tests.rs).

Diese nachträgliche Diagnose trifft den Messwert exakt. In **0 von
42.480** gleich angeordneten neuen Wortpaaren wechselt der erste
Buchstabe mit der späten Ziffer. Bei früher Ziffer und direktem
Training gelingt die richtige Umschaltung in 8.334 von 12.000 Fällen
mit verschiedenen gewünschten Anfängen.

Pro Graph beginnen zehn der 60 Wörter mit demselben Buchstaben.
Nur 6 × 45 = 270 der 1.770 ungeordneten Paare beginnen also gleich.
Damit sind bei später Ziffer in vier Graphen höchstens **1.080**
vollständige Gruppen möglich. Auch die 270 Paare pro Graph gelingen
hier nie. Die Zeitgrenze allein erklärt somit einen Teil des Scheiterns.

## Welche Information bleibt wirksam?

Beim direkten Training mit später Ziffer endet die Antwort auf `1`
in 14.146 von 14.160 Fällen nach drei Zeichen. 12.022-mal erscheint
dreimal dasselbe Zeichen, weitere 2.060-mal nur zwei verschiedene.
Nur 64 Antworten enthalten drei verschiedene Zeichen. Alle geübten
Dreierwörter enthalten drei verschiedene Zeichen.

Als zusätzliche Diagnose ändern wir genau einen Buchstaben im ersten
Wort und lassen das zweite Wort und die Ziffer unverändert. Für jede
Position gibt es 30 Alternativpaare und je 58 mögliche zweite Wörter
pro Graph. Das ergibt je Zeile 6.960 Vergleiche. Ausgewertet werden
die bereits archivierten freien Antworten bis zum ersten Punkt.

| Geänderte Stelle | Antwort auf `1` verändert | Beide Buchstaben an dieser Stelle richtig | Antwort auf `2` trotz unverändertem Ziel verändert |
|---|---:|---:|---:|
| Anfang | 3.527 | 502 | 3.301 |
| Mitte | 4.146 | 1.287 | 3.965 |
| Ende | 4.141 | 1.349 | 4.250 |

Die erste Eingabe hat also noch Einfluss. Er ist oft auch dann stark,
wenn nur das zweite Wort ausgegeben werden soll. Bei früher Ziffer
ändert der Austausch eines Buchstabens im ersten Wort die Antwort auf
`2` nur 196-, 268- und 411-mal. Diese Messung lokalisiert keine
bestimmte Zelle oder Synapse.

Die vier späten Direktläufe erzeugen 487, 608, 426 und 500 verschiedene
Paare von Fortsetzungen auf `1` und `2` aus jeweils 3.540 geordneten
neuen Wortpaaren. Nach dem [Satz über gemeinsame Zustände](https://github.com/SirGator/NERVA_Math/blob/6f584d5/docs/late-selection.md)
ist jeder Wert eine **Untergrenze** für die Zahl unterscheidbarer
Zustände vor der Ziffer im jeweiligen Netz. Gleiche Antworten können
aus verschiedenen Zuständen stammen.

## Aufwand und Kontrolle

24 CPU-Läufe mit 54 Neuronen und 945 Synapsen. Pro Lauf 4.720 Updates,
im Direktplan 453.120 Zielzeichen und 2.152.320 neuronale Takte,
sonst 408.480 und 1.741.920. Die Prozesse benötigten zusammen
1.021,617 CPU-Sekunden für das Training, 333,892 für die Ausgaben und
0,393 für die Exporte. Der höchste Einzelwert war 47.592 KiB RSS.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_selection.py \
  docs/benchmarks/dialog-words/serial-selection.json.gz
~~~
