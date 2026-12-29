# Welche Aussage gehört zu welchem Namen?

Ein Graph kann auf `Ein Zaluko ist ein Wolf. Wie viele Beine hat ein
Zaluko?` richtig mit `4.` antworten und bei Austausch von Wolf gegen
Rabe korrekt `2.` ausgeben. Wenn er beide Antworten auch auf die Frage
nach Lukofe gibt, lässt sich die Leistung durch die Tierart allein
erklären. Deshalb halten wir den ersten Satz fest und ändern nur den
Namen am Ende der Frage.

## Das Ergebnis hängt von den geübten Fragen ab

Alle Graphen lernen ab Start 16530 aus denselben 24 Trainingsnamen.
Zwölf vollständige Namen fehlen im Training. Es gelten die
[Kontrollen für den erfundenen Wortschatz](dialog-words-zaluko-protocol.md).
Zwei Zeichen pro Antwort mit Punkt, 104 Neuronen, 2.220 Synapsen.
Durchgehende Dynamik mit aktiven synaptischen Spuren. Jeder Graph
durchläuft 4.416 Updates mit je 24 Folgen. Alle drei Ziele `4.`, `2.`
und `?.` erscheinen je 35.328 Mal. Der Fall ganz ohne Aussage wird
hier nie geübt. Bei ihm ist `?.` eine mögliche Verallgemeinerung
der Konvention für fehlende Hinweise.

S übt eine Aussage, D zwei Aussagen. Ein Buchstabe steht für
1.104 Updates. Die vier gemischten Reihenfolgen und die gemeinsamen
Batches haben denselben Bestand an Folgen. Die Endpunkte SSSS und
DDDD unterscheiden sich auch in der Länge der Fragen.

| Folge | Passend / 24 | Fremder Name richtig abgewiesen / 264 | Beide Tierarten mit allen Namen / 12 | Selektivität / 24 | Ohne Aussage `?.` / 12 |
|---|---:|---:|---:|---:|---:|
| SSSS |18|232|3|10,12|12|
| SSDD |24|130|0|4,10|12|
| DSSD |24|114|0|3,42|6|
| SDSD |24|48|0|2,42|12|
| Zufällige Batchfolge aus SSDD |24|88|0|4,09|12|
| S und D in jedem Batch |24|116|0|3,98|10|
| DDDD |24|21|0|2,17|2|

Die [in Lean geprüfte Selektivität](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
zählt jeden korrekten Treffer für den passenden Namen geteilt durch
die Anzahl aller Fragen, die nach derselben Definition eine andere
Ausgabe als `?.` erzeugen. Eine Antwort nach Tierart allein kann damit
höchstens zwei Punkte erzielen. Im ersten Viertel von DSSD wurden
alle passenden Namen richtig beantwortet und jeder fremde Name
falsch akzeptiert. Genau zwei Punkte. Der letzte Stand von DDDD
gibt bei 241 der 264 fremden Namen die Zahl der zuerst genannten
Tierart aus. Bei SSSS sind es 32. Auch hier bleiben Fehler bei
passenden Namen.

## Was geschieht mit der früheren Fähigkeit?

SSDD und SSSS haben nach den ersten 2.208 Updates 21 von 24 Treffern
und 209 von 264 korrekten Zurückweisungen. Während der zweiten Hälfte
von SSDD steigt die erste Zahl auf 24, die zweite fällt auf 130.
Beide Maße können sich gegenläufig entwickeln. Direkt nach Wolf und
Rabe ohne neue Zuordnung gefragt, erreichen die Graphen höchstens eine
von zwei richtigen Antworten.

Bei zwei Definitionen werden zusätzlich zu acht Fragen zu genannten
Namen vier Fälle mit einer fehlenden Zuordnung untersucht. Keine
der sieben Varianten löst auch nur eine der 132 Gruppen in allen
zwölf Fällen. DDDD trifft bei genannten Namen 749 von 1.056 und
löst alle acht in 20 Gruppen. SSDD trifft 791, aber in keiner Gruppe
alle acht. Die Ergebnisse stammen von einem Entwicklungsstart.

## Nachvollziehen

[Prüfer und Trainingsplan](tools/dialog_word_zaluko_hints.py) ·
[Verläufe und freie Ausgaben](dialog-words/zaluko-hints.json.gz)

2.034,0 CPU-Sekunden Training, 84,0 CPU-Sekunden Messung und
0,12 CPU-Sekunden Einfrieren. Höchster gemeldeter RSS je Kindprozess
211.212 KiB. Der Doppelversuch wird separat neu trainiert.

~~~sh
pruefer=docs/benchmarks/tools/dialog_word_zaluko_hints.py
python3 -B "$pruefer" docs/benchmarks/dialog-words/zaluko-hints.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
ziel=$(mktemp -d)
python3 -B "$pruefer" "$ziel/hinweise.json.gz" --train "$ziel/train" \
  --binary target/release/examples/neural_dialog --jobs 3 --seeds 16530
~~~
