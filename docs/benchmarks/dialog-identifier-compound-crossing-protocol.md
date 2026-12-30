# Wann folgt die Ausgabe der Schreibweise des Namens?

Wir legen dieses Protokoll vor dem ersten der sechs neuen Trainingsläufe fest. Bei [zwei eingefrorenen Netzen](dialog-identifier-compound-cues.md) änderte schon die Einleitung die Schreibweise eines unveränderten Namens. Nun machen wir die Einleitung als Hinweis im Training gezielt zuverlässig, wertlos oder in umgekehrter Richtung zuverlässig. Die Zielantwort jeder einzelnen Zeile bleibt in allen sechs Varianten gleich.

## Intervention

Die Frage ist beispielsweise, ob das Netz `preis_gesamt + 3` und `preis2gesamt + 3` beide erzeugt, wenn im ansonsten gleichen Satz nur dieser eine Reiz wechselt. Die Ziffer innerhalb des Namens unterscheidet sich immer von der Zahl der Rechenoperation. Die Überprüfung mit dem realen Tokenizer verlangt für den Namen drei aufeinanderfolgende neuronale IDs, jeweils identisch in Frage und Musterantwort. Die festen direkten Ein- und Ausgabeports sowie der Trainingsmodus bleiben wie bei [`mix`](dialog-identifier-compound-protocol.md). Bei der Ausgabe gibt es keine Namensrekonstruktion oder Auswahlliste.

Je Satzbau verwenden wir zwei Rahmen. A lautet immer „Die Variable heißt …“ mit oder ohne abschließenden Punkt. Bei `label` ersetzt B die Einleitung durch „Die Variable ist nun …“ mit derselben Tokendauer und denselben beiden Endungen. Bei `inline` steht der Name in B im Aufgabensatz selbst. Die Bitte um den Python-Ausdruck steht dann vor oder hinter dem Satz. Das kostet weniger Schritte. Die Hauptvergleiche erfolgen getrennt innerhalb jedes Satzbaus.

| Plan | A und Unterstrich | A und Ziffer | B und Unterstrich | B und Ziffer | Beste Entscheidung nur mit A oder B |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linked` | 2.688 | 0 | 0 | 2.688 | 100 % |
| `crossed` | 1.344 | 1.344 | 1.344 | 1.344 | 50 % |
| `inverted` | 0 | 2.688 | 2.688 | 0 | 100 % |

Die Tabelle gilt pro Epoche für die 5.376 Übungen mit zusammengesetztem Namen. Weitere 5.376 gemeinsame Aufgaben haben weder den Eingangsreiz 326 noch einen Unterstrich. Sie bleiben inklusive der Positionen zur Bestimmung des Vokabulars unverändert. Im gesamten gekreuzten Satz genügen für die binäre Aufgabe „Unterstrich vorhanden“ schon 75 % negative Beispiele. Die [Lean-Schranke](https://github.com/SirGator/NERVA_Math/blob/0bdfbc5/src/NERVA/Dynamics/CueBalance.lean) schließt einen zusätzlichen Gewinn allein aus der Präsenz von Reiz 326 aus. Sie begrenzt weder das Netz mit vollständiger Eingabe noch die Richtigkeit des Python-Ausdrucks. Andere Korrelationen bleiben möglich.

`crossed` zeigt jede zusammengesetzte Aufgabe innerhalb von vier Epochen mit beiden Rahmen und beiden Endungen oder Positionen. Dasselbe Viererprogramm wird viermal durchlaufen. Alle sechs Graphen starten mit 16464. Je 16 Epochen, 172.032 Fragen, 5.376 Updates, 1.232.304 Antwortziele. Mit `label` sind es 7.600.432 Zustandsübergänge und mit `inline` 6.912.304. Die Datenprüfung zählt die Portfolgen aller vier Epochen vor Trainingsbeginn und kontrolliert die Prüfsummen von Übungen und Tests.

## Entscheidung

Für jeden der beiden Satzbauten prüfen wir 24 vollständig zurückgehaltene Wortpaare und acht Operationen. Jede der 192 Gruppen verlangt zwei Rahmen, zwei Trennzeichen, zwei Endungen bzw. Positionen und beide Namensrichtungen. Somit sind es 3.072 einzeln gestartete Anfragen pro Testfeld. Ein Paar umfasst dieselbe Frage mit Unterstrich und mit Ziffer, insgesamt 1.536 Paare. Wir zählen die frei erzeugten Antworten bis zum Stopp oder zur Grenze von 32 Tokens. Modellantworten werden nie als Code ausgeführt.

Pro Satzbau gelten am Ende alle vier Bedingungen gemeinsam für `crossed`.

1. In mindestens 144 der 192 Gruppen stimmt in **allen 16 Antworten** die Anwesenheit oder Abwesenheit des Unterstrichs. Das erfordert noch keine richtige Ziffer und keinen gültigen Ausdruck.
2. In mindestens 256 Paaren stimmen **beide Ausdrücke** einschließlich des genauen Namens, der Operation, der Zahl und des Stopps.
3. Das sind mindestens 192 Paare mehr als bei der stärkeren der beiden gekoppelten Vergleichsbedingungen.
4. Auf den weiteren 2.048 Programmieraufgaben gehen höchstens 103 Treffer gegenüber der dort stärkeren Vergleichsbedingung verloren.

Wir berichten außerdem die vollständig richtigen 16er-Gruppen, den Zwischenstand nach acht Epochen, den jeweils anderen Satzbau und [96 neue deutsche Anfragen](dialog-identifier-compound-transfer-language.md). Diese Zusatzmessungen dienen der Diagnose. Ein einzelner bekannter Start genügt für eine Pilotstudie. Ein bestätigter Gewinn über neue Startwerte würde eine getrennte Wiederholung erfordern.

~~~sh
d=docs/benchmarks/tools
python3 -B "$d/dialog_identifier_compound_crossing.py" work/crossing-label-crossed-16464.json.gz \
  --binary target/release/examples/neural_dialog --arm label-crossed --train work/label-crossed
python3 -B "$d/dialog_identifier_compound_crossing.py" work/crossing-*-16464.json.gz
~~~

[Datenaufbereitung](tools/dialog_identifier_compound_crossing_data.py) · [Lauf und Auswertung](tools/dialog_identifier_compound_crossing.py) · [Kontrolltests](tools/test_dialog_identifier_compound_crossing.py)
