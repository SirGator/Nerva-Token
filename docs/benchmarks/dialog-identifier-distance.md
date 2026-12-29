# Die Position eines unbekannten Namens im Python-Auftrag

Die [reine Schreibübung](dialog-spelling.md) hat die Übertragung
auf Python kaum verbessert. Wir haben nun bei gleicher Anzahl an
Aufträgen verändert, wann die beiden Zeichen einer Variablen als
Reiz eintreffen. Der Graph kann die richtige Python-Operation auf
einen nie geübten Namen anwenden. **Die Fähigkeit hängt stark an der
Position des Namens und am letzten Satzzeichen.**

## Eine bekannte Operation auf einer neuen Zeichenfolge

Wir verwenden 32 zurückgehaltene Buchstabenpaare, beide Richtungen
und je acht Operationen. Text und Zahl bleiben beim Vertauschen der
Buchstaben gleich. Die Zielausdrücke werden über den Python-Syntaxbaum
verglichen. Kein erzeugter Code wird ausgeführt. Beispiele aus dem Test
des vierten Graphen sind `dp + 6` und `pd + 6` zu den Aufträgen

~~~text
Erhöhe den Wert um 6. Nur den Python-Ausdruck. Die Variable heißt dp
Erhöhe den Wert um 6. Nur den Python-Ausdruck. Die Variable heißt pd
~~~

Vier separate, ab demselben Start 16464 trainierte Graphen üben
je eine Position. Die 5.376 übrigen Lernzeilen, die 514 festen
Ports und die Zielausdrücke sind identisch. Nur in den 2.688
Zeilen mit zweistelligen Namen variieren die drei Satzteile.
Bei den ersten drei Varianten sind sogar die Zeichenhäufigkeiten
pro Zeile gleich. Die vierte lässt zusätzlich den Schlusspunkt weg.

| Reihenfolge | Richtiger Name / 512 | Operation | Zahl | Ausdruck | Beide Richtungen / 256 | Alle acht je Name / 64 |
|---|---:|---:|---:|---:|---:|---:|
| Name, Aufgabe, Format |2|507|507|2|0|0|
| Aufgabe, Name, Format |39|490|489|39|0|0|
| Aufgabe, Format, Name mit Punkt |273|489|491|272|72|14|
| Aufgabe, Format, Name ohne Punkt |374|490|487|373|154|38|

Bei 60 der 64 Namen bestehen die Eingaben aus zwei einzelnen
Buchstabenports, vier Namen haben einen zusammengeführten Port im
Vokabular. Beschränkt man sich auf Paare, bei denen beide
Richtungen getrennt kodiert werden, bleiben 224 Paare. Davon lösen
die letzten beiden Graphen 72 bzw. 154 vollständig. Das Ergebnis
lässt sich somit nicht allein durch einzelne Wortports erklären.
Zählt man nur Umkehrpaare mit allen 16 korrekten Ausdrücken, sind
es 1/32 und 14/32. Beim letzten Graphen liegen außerdem zwölf von
64 Namen bei null Treffern in acht Aufgaben.

## Hält das Ergebnis beim Wechsel der Form?

| Training ↓, Test → | Anfang | Mitte | Ende mit Punkt | Ende ohne | Ursprünglicher Auftrag |
|---|---:|---:|---:|---:|---:|
| Anfang |2|2|0|0|0|
| Mitte |0|39|0|0|0|
| Ende mit Punkt |0|0|272|3|0|
| Ende ohne |0|0|0|373|0|

Alle Zellen zählen korrekte Ausdrücke von 512. Die letzte Spalte
verwendet die [ursprünglichen Aufgaben](dialog-lexicon-speed.md).
Dort hatte die darauf trainierte Vergleichsvariante 35/512 gelöst.
Unter den 2.688 eigenen Übungszeilen mit zwei Buchstaben gelingen
den vier Graphen 71, 306, 1.570 und 1.915 Ausdrücke. Schon im
Training gelingt die Namensübernahme bei größerem Abstand selten.

Die Übertragung zwischen Formen ist auch bei kleinem Abstand schwach.
Die Variante ohne Schlusspunkt löst mit zusätzlichem Punkt 0/512
bei weiterhin 399 korrekten Operationen. Ein Wechsel der Reihenfolge
verschiebt neben dem Abstand auch die interne Aktivität bei der Ausgabe.
Eine isolierte Messung der Speicherdauer ist das daher nicht.
Ein Entwicklungsstart reicht nicht für einen allgemeinen Vergleich.

## Kosten und Nachprüfung

Je 18 Epochen mit 8.064 Beispielen, 4.536 Updates und 963.486
Zielentscheidungen. Die ersten drei Varianten haben 6.133.446
Übergänge, die letzte 6.085.062. Der Unterschied entspricht
18 × 2.688 Punkten. Zwei Takte pro Token, dieselbe dreiphasige
strukturelle Entwicklung, am Ende 1.220 Neuronen und 47.620
Synapsen je Graph. Inklusive der direkten Ein- und Ausgabeneuronen.

| Archiv | Training in s | Höchster RSS in KiB | GPU-Stichprobe in MiB | Prüfzeit in s |
|---|---:|---:|---:|---:|
| [Anfang](dialog-lexicon/distance-early-16464.json.gz) |357,61|373588|522|19,11|
| [Mitte](dialog-lexicon/distance-middle-16464.json.gz) |356,00|373196|554|19,11|
| [Ende mit Punkt](dialog-lexicon/distance-late-16464.json.gz) |364,40|375224|522|19,28|
| [Ende ohne](dialog-lexicon/distance-terminal-16464.json.gz) |372,75|372276|522|19,80|

RTX 3060 unter zusätzlicher Last. Die GPU-Angabe ist das größte
im 500-ms-Abstand erfasste Prozesssample. Die Prüfzeit umfasst
den Vergleich mit bisherigen Aufgaben, alle vier geprüften Positionen
und die eigenen Übungsfragen. Die freien Antworten stammen aus dem
direkten Netz. Der Auswerter hat keinen Einfluss auf die Generierung.

~~~sh
tools=docs/benchmarks/tools
for arm in early middle late terminal
do
  python3 -B "$tools/dialog_identifier_distance.py" \
    "docs/benchmarks/dialog-lexicon/distance-$arm-16464.json.gz"
done
python3 -B -m unittest discover -s "$tools" -p test_dialog_spelling.py
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
python3 -B "$tools/dialog_identifier_distance.py" "$root/terminal.gz" \
  --train "$root/run" --arm terminal --device 0
~~~

Die [Eingriffe am Antwortbeginn](dialog-identifier-pause.md) halten die
Zahl der Takte konstant, während sich das letzte Zeichen ändert.
