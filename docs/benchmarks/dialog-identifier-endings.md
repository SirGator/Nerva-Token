# Die letzte Übung verändert die Übernahme eines Variablennamens

In `Die Variable heißt ud.` kann schon der letzte Punkt beeinflussen,
ob beide Buchstaben in der Ausgabe stehen. Wir haben dieselben Aufgaben
neunmal mit und neunmal ohne Punkt trainiert. Am Ende des Trainings
gelingt in **keiner** der sechs Varianten auch nur ein vollständiges
Paar aus beiden Buchstabenreihenfolgen in beiden Formen. Bei einem
Zwischenstand waren zwei von 256 Paaren vollständig.

## Wechsel zwischen zwei Formen

Ein [Entwicklungsversuch](dialog-identifier-endings-protocol.md)
ab Start 16464. Die ersten fünf Varianten nutzen zwei Takte je Token.
Die letzte nutzt einen Takt und einen zusätzlichen freien Takt
vor der ersten Ausgabe. Wir prüfen 32 völlig neue Buchstabenpaare
jeweils in beiden Reihenfolgen mit acht Operationen. Gezählt wird
der ganze Ausdruck mit richtigem Namen, Operator und Zahl. Die
Auswertung vergleicht den Syntaxbaum ohne den Ausdruck auszuführen.

| Reihenfolge | Epoche 9 ohne / mit Punkt | Epoche 18 ohne / mit Punkt | Beide Formen /512 am Ende | Beide Formen in beiden Richtungen /256 |
|---|---:|---:|---:|---:|
| Erst ohne, dann mit | 280 / 0 | 17 / 252 | 7 | 0 |
| Erst mit, dann ohne | 7 / 159 | 364 / 1 | 0 | 0 |
| Ganze Epochen im Wechsel | 250 / 43 | 180 / 220 | 65 | 0 |
| Halber Korpus in beiden Formen | 196 / 135 | 183 / 166 | 44 | 0 |
| Je eine Form pro Beispiel und Epoche | 218 / 159 | 229 / 196 | 91 | 0 |
| Wie vor, mit kürzerer Reizdauer | 150 / 132 | 167 / 137 | 48 | 0 |

Im fünften Lauf lösen 74 Aufgaben nach neun Epochen beide Schreibweisen.
Zwei Paare schaffen dabei auch beide Richtungen. Bei der Endmessung
gelingt die Kombination beider Schreibweisen für 91 Aufgaben, darunter
35, die zusätzlich mit Leerzeichen, Komma und Fragezeichen gelingen.
Die Verbesserung dieses Einzelwerts geht mit dem Verlust der beiden
vollständigen Paare einher. Für **frühe und mittlere Position** des
Namens im Auftrag und für die ursprüngliche deutsche Formulierung
bleibt es bei 0/512 am Ende jedes Laufs.

Ein einzelner Trainingsstart und diese Aufgaben liefern keine Aussage
darüber, ob eine bestimmte Interpunktion grundsätzlich ein Problem ist.
Die [vorherige Kontrolle](dialog-identifier-pause.md) verändert bei
eingefrorenen Parametern auch die Zeit ohne Eingabe. In der
[Anschlussreihe](tools/dialog_identifier_spacing.py) wird die volle
Aufgabenformulierung in die Lernfolge integriert. Damit lässt sich
Übertragung von der Leistung nach direkter Übung trennen.

## Aufwand und Daten

Je Lauf 4.536 Updates, 6.109.254 Übergänge und 963.486 Zielentscheidungen.
514 direkte Ein- und Ausgabeports je Richtung, am Ende 1.220 Neuronen
und 47.620 Synapsen. Pro Lauf 32 neue Neuronen, 64 Relaiskanten, 760
weitere Synapsen und 94 entfernte Kanten. RTX 3060, zusammen 2.160,70 s
Laufzeit der Trainingsprozesse, 2.137,86 CPU-s. Maximaler RSS je Prozess
388.056 KiB. Höchster abgetasteter Grafikspeicher je Trainingsprozess
522 MiB. Die 18 Antwortläufe benötigten weitere 154,52 s und 149,50 CPU-s.
Wortschatzaufbau und Zwischenauszüge kommen hinzu.

[Prüfer](tools/dialog_identifier_endings.py) und
[Messdaten](dialog-lexicon) mit Präfix `endings-`.

~~~sh
tool=docs/benchmarks/tools/dialog_identifier_endings.py
for file in docs/benchmarks/dialog-lexicon/endings-*.json.gz
do
  python3 -B "$tool" "$file"
done
cargo build --locked --release --example neural_dialog --features cuda,checkpoint
root=$(mktemp -d)
for arm in add drop alternate parallel mix
do
  python3 -B "$tool" "$root/$arm.json.gz" --train "$root/$arm" --arm "$arm"
done
python3 -B "$tool" "$root/short.json.gz" --train "$root/short" --arm mix \
  --ticks 1 --response-wait 1
~~~
