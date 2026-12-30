# Die Einleitung steuert das Ausgabeformat eines Python-Namens

**Bei unverändertem Namen genügte der Wechsel von „heißt“ zu „heisst“, damit beide Netze fast nie mehr einen Unterstrich schrieben.** In der Gegenrichtung schrieben sie ihn bei ursprünglicher Einleitung auch dann häufig, wenn im Namen eine Ziffer an seiner Stelle stand. Die strengere Annahme eines hinreichend großen Effekts für den einzelnen Eingang 326 verfehlt das [vorab festgelegte Kriterium](dialog-identifier-compound-cues-protocol.md).

## Zwei Eingriffe an derselben Frage

Wir variierten zum Beispiel die Einleitung und den Namen in „Erhöhe den Wert um 3. Nur den Python-Ausdruck. Die Variable heißt preis_gesamt“. Der alternative Name `preis2gesamt` ist ebenfalls ein gültiger Bezeichner. Er verwendet bei gleicher Eingabedauer anstelle des Unterstrichs genau einen anderen neuronalen Eingang. Die fünf Einleitungen sind jeweils 15 Tokens lang.

Die ersten vier Zahlenspalten zählen Antworten mit **mindestens einem Unterstrich**, unabhängig von der Korrektheit des Ausdrucks. Die beiden letzten zählen vollständig korrekte Python-Ausdrücke für Namen mit Unterstrich. Alle Angaben je 768 Anfragen, darunter beide Richtungen und beide Endungen der neuen Namen mit allen acht Operationen.

| Einleitung | `mix` mit `_` | `mix` mit Ziffer | `stream` mit `_` | `stream` mit Ziffer | `mix` korrekt | `stream` korrekt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Die Variable heißt | 768 | 704 | 768 | 763 | 504 | 543 |
| Die Variable heisst | 2 | 0 | 3 | 0 | 0 | 0 |
| Die Variable ist nun | 0 | 0 | 0 | 0 | 0 | 0 |
| Ich nenne die Variable | 0 | 0 | 0 | 0 | 0 | 0 |
| Die Variable hei t | 755 | 359 | 241 | 1 | 60 | 22 |

Namen mit Ziffer waren eine neue Form für beide Netze. Keiner der Ausdrücke mit dieser Namensform gelang vollständig. Die niedrige Unterstrichrate einiger Bedingungen allein ist daher kein Erfolg. Auch beim bisherigen Namen gibt es große Unterschiede zwischen dem gewählten Format und dem Inhalt. Bei `mix` erzeugt die künstliche Variante „hei t“ noch 755 Unterstriche, aber nur 190 syntaktisch lesbare Ausdrücke im zulässigen Teil von Python. 60 davon sind korrekt.

## Welcher Teil der Einleitung wirkt?

Der Tokenizer erzeugt in „heißt“ hinter der gemeinsamen Folge für „hei“ die Ports 326 und 118 für `ß` und `t`. Die Schreibweise „heisst“ hat an denselben Stellen die Ports 117 und 282 für `s` und `st`. Der diagnostische Text „hei t“ ersetzt nur 326 durch das Leerzeichen 34.

* Bei Namen mit Unterstrich verlieren `mix` und `stream` mit „heisst“ 766 und 765 Treffer auf das **Ausgabezeichen**. Es kommt keiner hinzu.
* Mit dem Leerzeichen verliert `mix` nur 13, `stream` hingegen 527. Auch hier kommt keiner hinzu. Gefordert waren mindestens 192 Verluste je Netz und Eingriff. Nur drei der vier Prüfungen erreichen diesen Wert.
* Bei Ziffern im Namen gehen mit „heisst“ 704 und 763 Unterstriche verloren und keiner kommt hinzu. Beim Leerzeichen sind es 349 Verluste und vier Gewinne für `mix` sowie 762 Verluste ohne Gewinn für `stream`.

Die Zuordnung zwischen Einleitung und Antwortzeichen war im bisherigen Training vollständig vorhersagbar. Die [Ableitung in Lean](https://github.com/SirGator/NERVA_Math/blob/0bdfbc5/docs/cue-balance.md) ermöglicht es, den Nutzen solcher Hinweise vor einem erneuten Training zu berechnen. Der Eingriff hier zeigt eine Abhängigkeit von der Formulierung bei festgehaltenen übrigen Reizen. Wie stark die beiden unterschiedlichen Token jeweils zum Ausfall bei „heisst“ beitragen, bleibt separat zu prüfen.

## Umfang und Reproduktion

Zwei bereits trainierte Netze vom selben Start 16464, insgesamt 15.360 freie Antworten. Bei unveränderten Eingaben stimmen alle 1.536 Tokenfolgen mit den früheren Messungen überein. Für die Ziffernbedingung wurde der Prüfer nach der Aufnahme auf die allgemeine Ausdrucksprüfung umgestellt. Die frühere Aufteilung der Namen am Unterstrich setzte dessen Vorhandensein voraus und brach ab. Die archivierten Antworten und die Kriterien blieben gleich.

Auf einer RTX 3060 bei parallel laufendem Training benötigte `mix` 81,517 s, 81,260 CPU-Sekunden und 299.824 KiB Spitzen-RSS. `stream` benötigte 87,762 s, 87,521 CPU-Sekunden und 299.288 KiB. Der Prüfer kontrolliert unter anderem die Portzuordnung, die Reversibilität der Eingaben, die Länge, alle Positionen außerhalb des Eingriffs und die erzeugten Texte anhand der Ausgabe-IDs.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound_cues.py \
  docs/benchmarks/dialog-lexicon/cues-16464.json.gz
~~~

[Messungen](dialog-lexicon/cues-16464.json.gz) · [Prüfer](tools/dialog_identifier_compound_cues.py) · [Protokoll](dialog-identifier-compound-cues-protocol.md)
