# Wann die Schreibweise eines Variablennamens die Antwort bestimmt

Mit zwei gleich langen Einleitungen für die Angabe des Namens besteht
das gekreuzte Training den [vorab festgelegten Vergleich](dialog-identifier-compound-crossing-protocol.md).
In **892 von 1.536 Paaren** stimmen beide Ausdrücke. Bei fester Zuordnung
der Einleitung zur Schreibweise gelingt kein Paar. Steht der Name in
einem der beiden Satzmuster im Aufgabensatz selbst, scheitert der
zweite Vergleich. Das Ergebnis gilt für einen Startwert.

## Dieselben Zielantworten bei veränderten Hinweisen

Ein Paar verlangt für denselben Auftrag beide Schreibweisen, etwa
`preis_gesamt + 3` und `preis7gesamt + 3`. Die Ziffer im Namen wechselt
mit der Aufgabe und ist immer von der Rechenzahl verschieden. Wir
verlangen den richtigen Namen, die richtige Operation, die richtige
Zahl und einen regulären Stopp. Eine volle Gruppe umfasst 16 Fragen
zu einem neuen Wortpaar und einer Operation. Sie deckt beide Richtungen
des Namens, zwei Rahmen, zwei Endungen bzw. Positionen und beide
Schreibweisen ab.

| Zweiter Rahmen | Plan | Trennzeichen in allen 16 richtig /192 | Beide Ausdrücke nach 8 Epochen /1.536 | Nach 16 Epochen /1.536 | Alle 16 Ausdrücke /192 | Weitere Aufgaben /2.048 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| „ist nun“ | `linked` | 0 | 0 | 0 | 0 | 630 |
| „ist nun“ | `inverted` | 0 | 0 | 0 | 0 | 541 |
| „ist nun“ | `crossed` | 187 | 448 | **892** | 39 | 736 |
| Im Satz | `linked` | 0 | 0 | 1 | 0 | 423 |
| Im Satz | `inverted` | 0 | 0 | 0 | 0 | 428 |
| Im Satz | `crossed` | **192** | 86 | **216** | 0 | 482 |

Die erste Kennzahl prüft **nur**, ob ein Unterstrich genau dann vorkommt,
wenn er erwartet wird. Auch ein syntaktisch ungültiger Ausdruck kann
diesen Test bestehen. Im zweiten Versuch gelingen die Unterscheidung
aller Trennzeichen und ein Gewinn von 215 Paaren. Zum geforderten
Mindestwert von 256 fehlen noch 40. In beiden Versuchen steigt die
Trefferzahl auf den übrigen Aufgaben gegenüber der stärkeren Kontrolle,
um 106 bzw. 54. Die beiden Satzbauten haben unterschiedliche
Verarbeitungslängen. Ihr direkter Vergleich isoliert keine einzelne
Ursache.

## Welche Sätze gelingen wirklich?

Die beiden Prüfungen haben einen gemeinsamen ersten Rahmen. Die
folgende Aufteilung ist eine zusätzliche Diagnose. Je Zelle sind
beide Schreibweisen in höchstens 384 Aufgabenpaaren richtig.

| Netz | „heißt“ ohne Punkt | „heißt“ mit Punkt | „ist nun“ ohne Punkt | „ist nun“ mit Punkt | Name im Satz, Bitte danach | Name im Satz, Bitte davor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `label-crossed` | 203 | 240 | 219 | 230 | 0 | 0 |
| `inline-crossed` | 86 | 105 | 5 | 39 | 12 | 13 |

Für `inline-crossed` stammen 191 der 216 Paare aus dem gemeinsamen
Rahmen. Bei der ausdrücklich geübten Einbettung gelingen nur
**25 von 768**. Beim Wechsel zum jeweils anderen Prüfaufbau betragen
die Gesamtwerte 443 und 235 Paare. Davon entfallen nur 0 bzw. 44 auf
den tatsächlich ausgewechselten Rahmen. Die vier gekoppelten Kontrollen
erzielen beim Wechsel insgesamt ein einziges Paar. In den
[96 freier formulierten deutschen Anfragen](dialog-identifier-compound-transfer-language.md)
produziert keines der sechs Netze einen vollständigen Treffer oder
auch nur einen vom Ausdrucksprüfer erkannten richtigen Variablennamen.

## Was wird verwechselt?

Wir zerlegen die Fehler der beiden gekreuzten Netze nachträglich.
Die Zeilen summieren sich je Spalte zu 1.536. „Nur Name“ setzt voraus,
dass beide Antworten als Ausdruck lesbar sind und beide Operationen und
Operanden stimmen.

| Je Paar | `label-crossed` | `inline-crossed` |
| --- | ---: | ---: |
| Mindestens eine Ausgabe nicht lesbar oder ohne Stopp | 54 | 39 |
| Mehrere Felder verfehlt | 24 | 385 |
| Nur Name | 524 | 870 |
| Nur Operation | 0 | 0 |
| Nur Zahl der Rechnung | 42 | 26 |
| Beide vollständig richtig | 892 | 216 |

Bei beiden Netzen stimmt in **jedem beidseitig lesbaren Paar** die
Operation zweimal. Beim ersten Netz stimmt der Name in 934 von 1.482
solchen Paaren, beim zweiten in 242 von 1.497. Die einzelnen Antworten
geben einen Hinweis auf den Mechanismus. Bei 652 bzw. 2.294 falschen
Namen mit erkennbarer Dreiteilung wiederholt das Netz in 629 bzw. 2.024
Fällen denselben Wortteil auf beiden Seiten des Trennzeichens.
`label-crossed` erzeugt auf „Erhöhe den Wert um 3. Nur den Python-Ausdruck.
Die Variable ist nun preis_gesamt“ den Ausdruck `preis_preis + 3`.
Mit einem Punkt am Ende der Frage stimmt die Ausgabe. Die Diagnose
unterscheidet weder Speicherverlust von einer falschen Auswahl noch
belegt sie, dass die eigene Rückmeldung den Fehler verursacht.
Dafür gibt es [eigene Eingriffe](dialog-identifier-compound-return.md).

## Aufwand und Prüfung

Sechs dreiphasige Trainingsläufe, alle mit 16464, 514 Eingabe- und
514 Ausgabeneuronen, Start mit 1.188 Neuronen, Ende mit 1.220 und
47.626 Synapsen. Pro Lauf 5.376 Updates, 172.032 Aufträge, 1.232.304
Antwortziele und je nach Satzbau 7.600.432 bzw. 6.912.304 Übergänge.
Die letzte Spalte umfasst fünf Tests mit insgesamt 11.360 freien
Antworten je Netz. Die GPU-Angaben sind beobachtete Stichproben
auf der gemeinsam genutzten RTX 3060.

| Plan | Training s | CPU s | Max. RSS KiB | GPU MiB | Prüfungen s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `label-linked` | 497,26 | 453,79 | 430.472 | 330 | 30,55 |
| `label-inverted` | 551,43 | 526,63 | 428.532 | 458 | 47,02 |
| `label-crossed` | 495,93 | 489,85 | 429.140 | 330 | 30,52 |
| `inline-linked` | 446,01 | 432,22 | 423.608 | 330 | 29,24 |
| `inline-inverted` | 474,36 | 465,71 | 414.960 | 362 | 30,53 |
| `inline-crossed` | 564,91 | 508,23 | 422.460 | 490 | 28,26 |

[Messdateien](dialog-lexicon/) · [Datenprüfung](tools/dialog_identifier_compound_crossing_data.py) · [Antwortprüfung](tools/dialog_identifier_compound_crossing.py) · [Tests](tools/test_dialog_identifier_compound_crossing.py)

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_crossing.py" "$d"/dialog-lexicon/crossing-*-16464.json.gz
~~~
