# Das Verb entscheidet mit

Auf „Gib den ersten Buchstaben aus. F A?“ soll `F.` folgen.
Bei „Lass den ersten Buchstaben aus. F A?“ ist `A.` richtig.
Mit „zweiten“ kehren sich beide Lösungen um. Die vier
Formulierungen sind eingeübt, die getesteten Buchstabenpaare sind neu.

Mit Einzeltraining und vier Rückverbindungen je Eingabe löst das
Netz **139 von 144** neuen Aufforderungen. Bei der Übung in Folgen
von zwölf gelingen 69. Dort bleibt bei 71 von 72 Wechseln des Verbs
das erste Ausgabetoken identisch. **Keine** der zwölf Bedingungen
bewältigt die gesamte Aufgabe im laufenden Netz zuverlässig.

## Was haben die Netze geübt?

Ein Pilot auf drei bereits verwendeten Starts 16530 bis 16532.
18 gerichtete Paare aus sechs Buchstaben und sechs Paare mit
identischen Buchstaben dienen zum Üben. Pro Start bleiben sechs
weitere Paare in jeweils beiden Reihenfolgen zurück. Die Testpaare
kommen in keiner Übung vor. Die Wörter in allen Anweisungen sind bekannt.

Je 50 feste neuronale Eingänge und Ausgänge. Die vier gleich langen
Anweisungen umfassen je elf Tokens einschließlich Leerzeichen und
Satzzeichen. Die Buchstaben bleiben einzeln. Der Wortschatz wird aus
vier Trainingszeilen gebildet und unabhängig rekonstruiert. Jede
Antwort besteht aus zwei frei gewählten Tokens, einschließlich des
Punkts. Die Auswertung gibt die Länge vor. Sie unterdrückt keine
Ausgabeneuronen und liefert keine Information über die richtige Rolle.

Bei `mix` wechselt das Verb mit jedem Update. Zwei komplementäre
Folgen mit jeweils zwölf Fragen erhalten dasselbe Verb, jeweils
entgegengesetzte Positionsangaben und je ein bis vier Anweisungen.
Bei `early` kommen anfangs zwei getrennte Blöcke von je 540 Updates,
danach alternieren die Verben. Bei `blocked` bleibt es bei zwei
Blöcken von je 1.080 Updates. Diese drei Pläne verwenden dieselben
Batches. Sie enthalten 12.204 Anweisungen und 440.964 Übergänge.

`single` benutzt dieselben Buchstaben, Zielantworten und Verben wie
`mix`. Alle 51.840 Fragen erhalten die vollständige Anweisung und
beginnen mit dem Anfangszustand. Damit steigen die Übergänge auf
829.440. Der Unterschied zu `mix` kann auch von der häufigeren
Übung der Anweisung oder der größeren Rechenmenge herrühren.

## Antworten nach dem Training

`back4` hat vier Kontakte vom Kern je Eingabezelle, `growth` beginnt
ohne solche Kontakte. Die Initialisierung nutzt den Speicherkoeffizienten
0,65 und den rekurrenten Koeffizienten der Aktualisierung −1.
`fast` nutzt wie `back4` vier Kontakte und beginnt bei 0,3 und −4.
Die Summe der Kontakte am Anfang ist gleich.

| Netz | Übung | Trainierte Folgen mit allen vier Antworten /54 | Neue Folgen mit allen vier /36 | Neue Antworten /144 | Vollständige Folgen über acht Fragen /1.728 |
|---|---|---:|---:|---:|---:|
| back4 | single | 54 | 33 | 139 | 0 |
| back4 | mix | 0 | 0 | 69 | 276 |
| back4 | early | 0 | 0 | 74 | 86 |
| back4 | blocked | 0 | 0 | 64 | 63 |
| growth | single | 54 | 23 | 125 | 0 |
| growth | mix | 0 | 0 | 72 | 9 |
| growth | early | 0 | 0 | 72 | 177 |
| growth | blocked | 0 | 1 | 75 | 413 |
| fast | single | 54 | 33 | 139 | 0 |
| fast | mix | 0 | 0 | 73 | 9 |
| fast | early | 0 | 0 | 77 | 194 |
| fast | blocked | 0 | 0 | 70 | 249 |

In der letzten Spalte zählt jede Anweisung separat. Fordern wir für
dieselbe Reihe von acht Fragen Erfolg unter **allen vier** Anweisungen,
bleiben überall 0 von 432 Gruppen. Auch wenn die Antworten auf
Zwischenfragen unabhängig von der Position gleich sein müssen
(`A A?` usw.), löst kein Netz eine Gruppe mit allen 16 Kombinationen
der ersten und zweiten Anweisung vollständig. Geprüft wurden null,
drei und 15 Zwischenfragen nach dem zweiten Hinweis bei je 216 Gruppen.
Die zweite Anweisung kommt nach den ersten drei Fragen.
Das Netz verarbeitet seine selbst erzeugten Antworten weiter.

## Was zeigt der Vergleich der Ausgabeneuronen?

Für zwei feste Buchstaben A und B sei `z` die Aktivität des
Ausgabeneurons A abzüglich der von B vor der ersten Antwort.
`v`, `k` und `j` bezeichnen den Wechsel zu „Lass“, zu „zweiten“ und
zur Reihenfolge BA. Jedes Bit muss einzeln die bevorzugte Antwort
umkehren. Die gerichtete Differenz ist `d = (−1)^(v+k+j) z`.
Der Mittelwert von `d` über die acht Varianten misst die gemeinsame
Wechselwirkung. Sein Betrag ist der kleinste maximale Fehler bei
Annäherung durch eine Summe beliebiger paarweiser Funktionen.
Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/cb4f7e7/src/NERVA/Dynamics/InstructionChoice.lean)
charakterisiert außerdem den ungünstigsten Abstand. Erst ein positives
Minimum von `d` garantiert die korrekte strikte Ordnung der beiden
Kandidaten in allen acht Kombinationen. Ein drittes Token kann
trotzdem gewinnen.

| back4, ungeübte Paare | Median des Mittelwerts | Median des Minimums | Alle acht binär richtig /18 | Alle acht Antworten /18 | Gleiches Token bei Verbwechsel /72 |
|---|---:|---:|---:|---:|---:|
| single, Epoche 1 | 0,063 | −0,993 | 0 | 0 | 65 |
| single, Epoche 2 | 3,923 | 1,108 | 16 | 16 | 4 |
| single, Epoche 3 | 4,285 | 1,343 | 16 | 15 | 4 |
| single, Epoche 4 | 4,532 | 1,480 | 16 | 15 | 4 |
| mix, Epoche 4 | 0,001 | −1,017 | 0 | 0 | 71 |
| early, Epoche 4 | 0,046 | −2,028 | 0 | 0 | 68 |
| blocked, Epoche 4 | −0,016 | −2,235 | 0 | 0 | 71 |

Die Einzelübung verbessert die gerichtete Differenz schon früh.
Zwischen Epoche zwei und drei gewinnt bei einer Frage ein Token
außerhalb des Buchstabenpaars. Die binäre Messung verfehlt diesen
Fehler. Bei `mix` gelingt für keinen der 72 Verbwechsel die richtige
Ausgabe auf beiden Seiten. Die Hürde zeigt sich auch bei den
Trainingspaaren. Diese Daten trennen den Erwerb der Regel von ihrer
Weiterverwendung und einer fehlerfreien Generalisierung.

## Aufwand und Reproduktion

36 Graphen mit 132 Neuronen und 2.934 Synapsen am Anfang, 164 und
3.670 oder 3.671 am Schluss. Drei Lernphasen, zwei Takte je Token
und ein zusätzlicher Takt vor der Antwort. Je 2.160 Updates zu 24
Fragen mit 103.680 Antwortzielen. Keine trainierbare Matrix außerhalb
des Netzes. Insgesamt 3.062,2 CPU-Sekunden Training, 22,5 für Einfrieren
und Einzeltests und 807,3 für Dialogtests. Summe der Prozesslaufzeiten
3.942,1 Sekunden, höchste Speicherspitze eines Prozesses 119.428 KiB.
Das Auslesen der 144 eingefrorenen Stände kostete zusätzlich
18,6 CPU-Sekunden bei maximal 47.316 KiB.

Die [Antworten](dialog-words/rule-german.json.gz) und
[Ausgabeaktivitäten](dialog-words/rule-logits.json.gz) lassen sich
ohne Training prüfen. Jeder Gewinner muss exakt mit der freien
Ausgabe desselben eingefrorenen Netzes übereinstimmen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_german.py \
  docs/benchmarks/dialog-words/rule-german.json.gz
python3 -B docs/benchmarks/tools/dialog_word_rule_logits.py \
  docs/benchmarks/dialog-words/rule-logits.json.gz
~~~

Zum Wiederholen das Beispiel `neural_dialog` mit `--release --locked
--features checkpoint` bauen. Bei den Befehlen neue Archivpfade
verwenden. Der erste nimmt `--train DIR --binary PROGRAMM`, der zweite
`--root DIR --source ANTWORTARCHIV --binary PROGRAMM`. Beide akzeptieren
`--jobs N`. Die bisherigen Versuche mit
[Ziffern als Anweisung](dialog-words-rule-check.md) bleiben erhalten.
