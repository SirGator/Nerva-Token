# Hilft der Aufbau einer Antwort vom ersten Buchstaben aus?

Die direkte Ausgabe in den [deutschen Python-Aufgaben](dialog-lexicon-speed.md)
wiederholt häufig einen Buchstaben, etwa `uu` anstelle von `ud`.
Eine Möglichkeit ist, anfangs den gesamten Lernfehler der ersten
Entscheidung zuzuordnen. In diesem Versuch profitiert das Modell
davon bei den geprüften neuen Namen nicht.

Jeder Test enthält 256 Paare mit identischer Aufgabe und vertauschten
Buchstaben im Namen. Unter allen acht Verfahren und zu **allen drei
Messzeitpunkten** entsteht bei keinem Paar der korrekte Namensanfang
in beiden Reihenfolgen. Die Spalten 1, 2 und 1+2 zählen die richtigen
Buchstaben an ihrer Stelle im frei erzeugten Text am Ende der 18
Epochen. Ein korrekter Ausdruck erfordert zusätzlich Syntax, Operation,
Zahl und reguläres Ende. Alle Trefferzahlen beziehen sich auf 512 Fälle.

| Lernfolge | Ziele | 1 | 2 | 1+2 | Richtiger Ausdruck | Training s |
|---|---:|---:|---:|---:|---:|---:|
| Immer ganze Antwort | 963.486 | 211 | 251 | 35 | 35 | 326 |
| Je sechs Epochen A, B, C | 466.314 | 223 | 192 | 25 | 13 | 350 |
| Je sechs Epochen C, B, A | 466.314 | 233 | 236 | 25 | 0 | 309 |
| A, B, C sechsmal im Wechsel | 466.314 | 235 | 192 | 9 | 5 | 377 |
| A, B, C in jeder Epoche | 466.314 | 234 | 239 | 37 | 29 | 350 |
| Drei A, drei B, zwölf C | 714.900 | 216 | 234 | 31 | 23 | 388 |
| Zwölf B, sechs C | 514.698 | 217 | 215 | 19 | 11 | 325 |
| Je sechs A, B, C mit einem Takt und einer Pause | 466.314 | 221 | 155 | 26 | 1 | 186 |

A überwacht genau das erste Ausgabe-Token, B die ersten beiden und C
die ganze Antwort einschließlich Ende. Die Grenze zählt direkte
Token-IDs. Bei zwei einzelnen Buchstaben sind das zunächst die beiden
Namenszeichen. Vier der 64 neuen Namen sind je ein Token. Kurze
Trainingsziele erhalten kein künstliches Endsymbol. Während der
Prüfung erhält das Netz den unveränderten Auftrag, ohne Antwortvorgabe.

## Was schon vor der vollständigen Antwort scheitert

Nach sechs Epochen A mit zwei Takten ist in 231 von 512 Prüfungen der
erste Buchstabe korrekt. Bei 227 dieser 512 Prüfungen beginnt die
Ausgabe mit zweimal dem richtigen ersten Buchstaben. Nur vier Ausgaben
beginnen mit dem richtigen Paar. Nach sechs weiteren Epochen B
beginnen 16 richtig, nach C sind es 25. Bei durchgängig vollständigen
Zielen sind es 23, 17 und 35. Auf den 2.688 bekannten Aufgaben mit
zwei Buchstaben erreicht die letzte Variante nach 18 Epochen 320
richtige Namensanfänge und 247 korrekte Ausdrücke. Schon bei bekannten
Aufgaben gibt es also deutliche Schwierigkeiten. Der Vergleich misst
mehr als die Übertragung auf unbekannte Namen.

## Abgrenzung und Aufwand

Entwicklungsstart 16464, RTX 3060, 514 feste Eingangs- und 514 feste
Ausgangszellen, 160 interne Zellen zu Beginn. Nach drei Trainingsphasen
jeweils 1.220 Neuronen und 47.620 Synapsen. Pro Lauf 18 × 8.064
gleiche Fragen in 4.536 Updates. Taktzahl zwei, außer in der letzten
Zeile. Das Kürzen der Antwort verändert Trainingslänge und Zahl der
Lernsignale. Nur die ersten vier Pläne mit je sechs A, B und C bei
zwei Takten haben identische Budgets von 5.308.584 Übergängen.
Bei gleichzeitiger Übung wechseln Drittel des Datensatzes zwischen
den drei Längen. `full` reproduziert bitgenau die Enddatei und alle
2.048 Antworten der [früheren Referenz](dialog-lexicon/t2-pair-16464.json.gz).

Aufsummiert 2.611,15 Sekunden Trainingslaufzeit, 2.462,54 CPU-s,
maximal 396.168 KiB RSS und bis zu 490 MiB beobachteter
GPU-Prozessspeicher. Die Prüfungen dauerten zusammen 361,35 Sekunden.
Parallele Rechnerlast variierte. Ein einzelner Start erlaubt keine
zuverlässige Rangfolge der Trainingspläne.

~~~sh
for f in docs/benchmarks/dialog-lexicon/prefix-*.json.gz
do
  python3 -B docs/benchmarks/tools/dialog_identifier_prefix.py "$f"
done
~~~

Für eine Wiederholung etwa `--train FREIER_ORDNER --arm staged --ticks 2`
und eine neue Ausgabedatei angeben. Zum [Dialogprogramm](../neural-dialog.md).
