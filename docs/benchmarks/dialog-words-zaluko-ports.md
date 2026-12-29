# Welche Wortteile haben die Eingabeneuronen schon gesehen?

Ein einzelner Treffer ist hier leicht zu erreichen. Nach der Übung
ganzer Wörter stimmen 23 von 24 Antworten zum genannten Namen. Aber
**keine von 264 Fragen nach anderen Namen** führt zur verlangten
Antwort `?.`. Bei kürzeren Wortteilen gelingt in diesem Start jede
dieser Unterscheidungen, auch bei 144 neuen Verwechslungsmöglichkeiten.

## Lernbedingungen

Wir wiederholen die [Einzel- und Doppelaussagen](dialog-words-zaluko-hints.md)
mit festen Neuronen für häufige Zeichenfolgen. Der direkte Graph erhält
pro Token einen Eingabereiz und erzeugt seine zwei Antworttoken frei.
Der Wortschatz wird ausschließlich aus Trainingszeilen gebildet.
S verwendet alle 1.152 verschiedenen Einzelaufgaben. D sowie die
Kombinationen verwenden dieselben 2.208 unterschiedlichen Doppelaufgaben
mit beiden Namen und gegensätzlichen Werten für die Bestimmung des
Wortschatzes. Die Festlegung dieser Teilmenge erfolgt nur beim Aufbau der
Portliste. Jede der 14 Lernfolgen enthält 105.984 Beispiele und
211.968 überwachte Übergänge. Alle Ports konkurrieren bei jeder Ausgabe.

Von 36 Grundzeichen aus werden bis zu 32, 42 oder 75 Zeichenpaare
zusammengefasst. Wörter werden getrennt bearbeitet. Bei S und 75 sind
nur 73 Verschmelzungen möglich. Jede ID behält genau ein Eingabe- und
ein Ausgabeneuron. T1 bedeutet einen Takt pro Reiz mit zwei freien
Takten vor der ersten Antwort, T2 zwei Takte und einen freien Takt.

## Ergebnis für zwölf neue Namen

`Fremd` fragt nach einem anderen der zwölf Namen. `Ähnlich` prüft als
zusätzliche Kontrolle alle ungeübten Namen mit genau einer geänderten
Silbe. Bei diesem Start liegen die beiden Mengen auseinander. Pro
Silbenposition gibt es 48 Fälle einschließlich beider Tierarten.
`Voll` verlangt die 24 passenden und 264 fremden Antworten, gruppiert
nach der vorangehenden Definition mit beiden Tierarten. `Inaktiv` zählt
neue Namen, die einen in den Trainingseingaben nie angeregten Port benötigen.

| Lernfolge | Grenze | Takte | Inaktiv /12 | Passend /24 | Fremd /264 | Voll /12 | Ähnlich /144 | Ohne Aussage /12 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| S, einzelne Zeichen | 0 | T1 | 0 | 18 | 232 | 3 | 91 | 12 |
| S | 32 | T1 | 0 | 24 | 264 | 12 | 144 | 0 |
| S | 42 | T1 | 2 | 21 | 261 | 9 | 114 | 4 |
| S | 75 | T1 | 12 | 23 | 0 | 0 | 0 | 0 |
| S | 32 | T2 | 0 | 24 | 260 | 9 | 114 | 12 |
| D | 32 | T1 | 0 | 23 | 223 | 4 | 58 | 0 |
| D | 42 | T1 | 0 | 2 | 248 | 1 | 130 | 9 |
| D | 75 | T1 | 12 | 5 | 85 | 0 | 32 | 0 |
| D | 32 | T2 | 0 | 12 | 261 | 0 | 101 | 8 |
| S und D, gemischt | 32 | T1 | 0 | 24 | 262 | 11 | 124 | 0 |
| S und D, gemischt | 42 | T1 | 0 | 20 | 192 | 2 | 45 | 12 |
| S und D, gemischt | 75 | T1 | 12 | 7 | 0 | 0 | 0 | 10 |
| S und D, gemischt | 32 | T2 | 0 | 20 | 264 | 8 | 106 | 0 |
| S vor D | 32 | T1 | 0 | 13 | 12 | 0 | 0 | 0 |
| S und D im selben Batch | 32 | T1 | 0 | 24 | 264 | 12 | 138 | 0 |

Die Antworten auf vertraute Namen gelingen bei S mit 32 wie mit 75
Verschmelzungen in allen 144 Fällen. Die beiden Graphen unterscheiden
sich unter anderem in Schrittzahl, Portbelegung und Größe. **Inaktive
Ports sind eine mögliche Erklärung.** Die [Übung verschiedener
Zerlegungen](tools/dialog_word_exposure.py) hält deshalb den gesamten
Graphen und alle Texte gleich. Die [Folgeprüfung mit neuen
Starts](dialog-words-foils-protocol.md) kontrolliert zusätzlich die
Größe und prüft viel mehr Namen. Ein Treffer bei `?.` ohne vorherige
Definition misst hier eine Konvention, die in diesem Versuch ausschließlich
an Fragen zu abweichenden Namen geübt wurde.

Bei zwei gleichzeitigen Aussagen schafft keine Variante eine vollständige
Gruppe. Selbst die gemeinsame Übung bei T1 mit 32 Verschmelzungen erreicht
nur 789 von 1.056 Antworten zum ersten oder zweiten Namen bei 528 von
528 Abweisungen. Eine einzelne Aussage löst diese Aufgabe also noch nicht.

## Aufwand und Reproduktion

[14 Lernverläufe mit Antworten](dialog-words/zaluko-ports.json.gz)
und [erneute Prüfungen](dialog-words/similar.json.gz) der 14 Graphen und
der sieben [früheren Graphen](dialog-words/zaluko-hints.json.gz).
Alle ab Start 16530. Von 168 bis 254 Neuronen, 3.852 bis 6.045 Synapsen.
2.543.616 bis 4.345.344 Übergänge in je 4.416 Updates. 4.549,88 CPU-s
Training, 194,59 CPU-s Antworten und 0,41 CPU-s Export bei höchstens
179.392 KiB RSS je Prozess und bis zu drei parallelen Läufen. Das
erneute Abspielen benötigt 5,27 CPU-s und 64.528 KiB. Der Prüfer
vergleicht die Modellprüfsummen und sämtliche wiederholten Antworten.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_zaluko_ports.py" "$d/zaluko-ports.json.gz"
python3 -B "$tools/dialog_word_similar.py" "$d/similar.json.gz"
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
bin=target/release/examples/neural_dialog
for trial in zaluko-hints zaluko-ports
do
  python3 -B "$tools/dialog_word_zaluko_${trial#zaluko-}.py" "$root/$trial.json.gz" \
    --train "$root/$trial" --binary "$bin" --jobs 3 --seeds 16530
done
python3 -B "$tools/dialog_word_similar.py" "$root/similar.json.gz" --binary "$bin"
~~~
