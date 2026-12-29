# Welche Antworten bleiben nach einer neuen Übung richtig?

Von 382 vollständig gelösten Gruppen der ersten Aufgabe L bleibt nach
dem Wechsel zu R **keine einzige vollständig**. Auf Ebene der einzelnen
Fragen bleiben dennoch 4.234 von 6.289 früheren Treffern erhalten. Bei
abwechselnder Übung bleiben im selben Zeitfenster 6.231 von 6.260 Treffern
erhalten. Dies ist eine nachträgliche Auswertung der drei Entwicklungsstarts
des [Kategorienversuchs](dialog-words-category-pairs.md).

## Gleiche Batches, andere Reihenfolge

Die ersten 2.448 Updates sind gleich. Anschließend kommen 1.224 Batches
L und 1.224 Batches R in zwei Blöcken oder im Wechsel. Bei L trägt der
erste Name einen Hinweis M/N und der zweite X/Y, bei R umgekehrt. M/N
haben in zwei getrennt trainierten Welten entgegengesetzte Bedeutung.
Jede Gruppe kombiniert vier Belegungen, beide Fragen und beide Welten.
Jede der 16 freien Ausgaben muss mit Ziffer und Punkt stimmen.

Wir vergleichen die Stände nach 3.672 und 4.896 Updates. Im Blockzweig
hat der Graph beim ersten Messpunkt ausschließlich L nach der Grundübung
gesehen. Im Wechselzweig sind bereits beide Familien vorgekommen.
Die Messung vergleicht den Verlauf innerhalb jedes Zweigs. Die beiden
Zwischenstände enthalten unterschiedliche Erfahrungen.

| Übung | Familie | Einheit | Vorher | Erhalten | Verloren | Gewonnen | Zweimal falsch | Nachher |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Block | L | Antworten | 6289 | 4234 | 2055 | 12 | 35 | 4246 |
| Block | L | Gruppen | 382 | 0 | 382 | 0 | 14 | 0 |
| Block | R | Antworten | 3586 | 3566 | 20 | 2722 | 28 | 6288 |
| Block | R | Gruppen | 0 | 0 | 0 | 384 | 12 | 384 |
| Wechsel | L | Antworten | 6260 | 6231 | 29 | 37 | 39 | 6268 |
| Wechsel | L | Gruppen | 373 | 361 | 12 | 9 | 14 | 370 |
| Wechsel | R | Antworten | 6248 | 6217 | 31 | 55 | 33 | 6272 |
| Wechsel | R | Gruppen | 373 | 367 | 6 | 9 | 14 | 376 |

Bei L zählt eine Frage in der nächsten Tabelle nur dann, wenn sie in
beiden Welten gelingt. Pro Zeile gibt es 1.584 verschiedene Fragen
einschließlich der Start-ID.

| Übung | Hinweis am erfragten Namen | Erhalten | Verloren | Gewonnen | Zweimal falsch |
|---|---|---:|---:|---:|---:|
| Block | M/N | 576 | 991 | 0 | 17 |
| Block | X/Y | 596 | 958 | 12 | 18 |
| Wechsel | M/N | 1551 | 8 | 13 | 12 |
| Wechsel | X/Y | 1512 | 21 | 24 | 27 |

Der Verlust betrifft auch Fragen zu X/Y, deren Ziel in beiden Welten
gleich ist. Allein eine Verwechslung der Weltbedeutung von M und N
erklärt das Muster nur unvollständig. Wie viel sich ohne neues Lernen
zurückholen lässt, bleibt mit diesen beiden Zeitpunkten offen.

## Reproduktion auf der CPU

Mit [Token c6697cb](https://github.com/SirGator/Nerva-Token/tree/c6697cb679f1ed87dd04c0ed5771c4cd8badac1f)
und [NERVA 5f3adc7](https://github.com/SirGator/NERVA/tree/5f3adc71fa04ccbeb41382b559caef0af9703c8c)
wurden alle zwölf Graphen der beiden Zweige ab Initialisierung 16530
bis 16532 neu trainiert. Die Prüfsummen aller 96 Inferenzexporte und
alle 14.016 freien Antworten je Export stimmen mit dem früheren Archiv
überein. Das sind Reproduktionen derselben Starts. Die neue Messung
auf dem Ryzen 9 7900X brauchte 514,82 CPU-s Training, 239,24 CPU-s
Auswertung und 0,29 CPU-s Export bei höchstens vier parallelen Graphen.
Der größte gemeldete Prozess-RSS betrug 82.676 KiB.

[Antwortarchiv](recovery/reference.json.gz) · [Prüfer](tools/recovery_reference.py)

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/recovery_reference.py" docs/benchmarks/recovery/reference.json.gz
python3 -B -m unittest discover -s "$tools" -p 'test_recovery*.py'
cargo build --offline --locked --release --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/recovery_reference.py" "$root/repeat.json.gz" --train "$root/run" --jobs 4
~~~

Die [Jahreszahlprüfung](dialog-year-steps.md) bestätigt im Archiv
75 wiederhergestellte von 108 verlorenen Antworten bei Rücknahme der
Retention. Der [Vergleich der Übungsabstände](dialog-words-bridge-check.md)
reproduziert aus 20 anderen Starts die 1.556 gegenüber 171 vollständigen
Gruppen einer ungeübten Kombination. Das sind getrennte Versuche.
