# Die beiden Eingänge am Ende von „heißt“

In [den ersten Eingriffen](dialog-identifier-compound-cues.md) änderte die Schreibweise „heisst“ zwei aufeinanderfolgende Token. Hier tauschen wir diese beiden Reize einzeln und gemeinsam aus. Die Netze reagieren deutlich verschieden. Bei `mix` entscheidet in 717 von 768 Fällen mit Unterstrich allein der letzte der beiden Reize darüber, ob das Zeichen ausgegeben wird. Bei `stream` fällt es in 537 Fällen erst weg, wenn beide Reize gewechselt haben.

## Gleiche Zeit, vier Fortsetzungen

Die Eingabe bis einschließlich „hei“ ist immer identisch. Dann kommen die beiden angegebenen Token, ein Leerzeichen und der Name. Die Gewichte bleiben eingefroren. Alle weiteren Eingaben und die gesamte freie Generierung behalten ihren Takt. Jede Zelle der Tabelle zählt Antworten mit mindestens einem ausgegebenen Unterstrich je 768 Anfragen.

| Erster Reiz | Zweiter Reiz | `mix`, Name mit `_` | `mix`, Name mit Ziffer | `stream`, Name mit `_` | `stream`, Name mit Ziffer |
| --- | --- | ---: | ---: | ---: | ---: |
| ß, ID 326 | t, ID 118 | 768 | 704 | 768 | 763 |
| ß, ID 326 | st, ID 282 | 40 | 4 | 616 | 104 |
| s, ID 117 | t, ID 118 | 755 | 610 | 636 | 60 |
| s, ID 117 | st, ID 282 | 2 | 0 | 3 | 0 |

Für die beiden mittleren Zeilen sind die künstlichen Tokenfolgen ausschlaggebend. Insbesondere würde der normale Tokenizer bei „heist“ das `s` und das `t` verschmelzen. Deshalb wurde nach dem ersten veränderten Reiz eine Zustandskopie angelegt und von dort mit dem zweiten Reiz weitergerechnet. Der Prüfer kontrolliert für jede Eingabe die direkt zugeordneten IDs vor und nach der Grenze. Die erste und vierte Zeile liefern für alle 6.144 unveränderten Endpunkte einschließlich der Ziffernbedingung und beider Modelle dieselben Ausgabe-IDs wie der ungeteilte Lauf.

## Ändert der Inhalt die Reaktion auf die Einleitung?

Pro Aufgabe lesen wir die vier Tabellenzeilen von oben nach unten. `1010` bedeutet beispielsweise, dass nur bei `t` ein Unterstrich ausgegeben wurde.

* Beim einzeln trainierten Netz `mix` gilt `1010` in 531 von 768 Aufgaben sowohl mit Unterstrich im Namen als auch mit einer Ziffer an seiner Stelle.
* Beim fortlaufend trainierten Netz `stream` zeigen 412 Aufgaben ein anderes Zusammenspiel. Bei Namen mit Unterstrich gilt `1110`, bei Ziffer `1000`. Ein einzelner geänderter Reiz genügt hier, damit das Netz auf den Unterschied im Namen reagiert. Bei beiden unveränderten und beiden geänderten Reizen liefert es jeweils dasselbe Format für beide Namen.

Der ganze Ausdruck für Namen mit Unterstrich gelingt in derselben Tabellenreihenfolge 504, 25, 132 und 0 Mal bei `mix` und 543, 229, 48 und 0 Mal bei `stream`. Keiner der Namen mit Ziffer wird vollständig korrekt verarbeitet. Die Auswertung ist explorativ. Ein beobachtetes Verhalten auf vier Reizfolgen lässt keinen Schluss auf die Existenz einer bestimmten einzelnen Schaltung zu.

## Reproduktion

12.288 frei generierte Antworten auf der RTX 3060 bei gleichzeitig laufenden Experimenten. Laufzeiten 34,535 und 29,967 s, CPU-Zeiten 34,417 und 29,759 s sowie 299.756 und 299.524 KiB Spitzen-RSS.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound_letters.py \
  docs/benchmarks/dialog-lexicon/letters-16464.json.gz
~~~

[Messungen](dialog-lexicon/letters-16464.json.gz) · [Prüfer](tools/dialog_identifier_compound_letters.py) · [Prüfung der Eingabeschnitte](tools/test_dialog_identifier_compound_letters.py)
