# Beide Ausgaben frei aus demselben Kontext erzeugen

Die acht kurzen und acht langen Fälle mit **Hund und Kater** gelingen jeweils nach getrenntem Training über alle drei Netzwerkstarts vollständig. Das sind 48 von 48 freien Fortsetzungen bis zum Stoppzeichen. Bei gleichem Satzanfang und anderer Ortsfrage verändert sich die Antwort korrekt.

| Vorgeschichte für beide Fragen | Frage | Frei erzeugt |
|---|---|---|
| Am Tor steht ein Hund. Am Bach steht ein Kater. Auf dem Weg raschelt Laub. | Vom Tor her | bellt es. Vom Bach her miaut es. |
| dieselbe | Vom Bach her | miaut es. Vom Tor her bellt es. |

Diese beiden Texte stammen aus dem geladenen Modell 14701-2-long. Die Zuordnungen sind bekannte Trainingsbeispiele. Das Modell verarbeitet jede Frage allein und führt alle erzeugten Tokens in denselben laufenden Graphen zurück. Der Beobachter ermittelt erst nach der Ausgabe, ob beide Antworten stimmen.

## Was bei mehr Kombinationen geschieht

| Tiere | Trainingsform | Erstes Verb richtig | Ganze Antwort richtig | Beide Fragen richtig | Ohne Schreiben, beide Fragen |
|---:|---|---:|---:|---:|---:|
| 2 | Kurz | 24/24 | 24/24 | 12/12 | 12/12 |
| 2 | Lang | 24/24 | 24/24 | 12/12 | 7/12 |
| 4 | Kurz | 88/144 | 88/144 | 18/72 | 16/72 |
| 4 | Lang | 72/144 | 72/144 | 3/72 | 2/72 |
| 12 | Kurz | 413/1.008 | 92/1.008 | 6/504 | 3/504 |
| 12 | Lang | 84/1.008 | 0/1.008 | 0/504 | 0/504 |

Die Tabelle umfasst die Trainingsinhalte unter drei Initialisierungen. Bei zwölf Tieren erreicht die kurze Fassung auf den **unbekannten Validierungspaaren** 88 von 288 ersten Tierverben, eine vollständige Fortsetzung und **0 von 144** vollständigen Fragepaaren. Lang sind es 24, null und null. Der unabhängige Testsatz bleibt geschlossen. Bei geändertem Zwischensatz oder geänderter Länge schafft keine Bedingung ein vollständiges Fragepaar. Die Änderung kann auch im Training ungesehene Wörter enthalten.

Ein bekanntes Tierpaar kann beide Fragen einschließlich zweiter Antwort lösen. Bei vier und zwölf Tieren sinkt die Leistung auch auf Trainingsbeispielen. Im [Versuchsaufbau](direct-binding-load-protocol.md) erhält jedes Tierpaar mit zunehmender Zahl an Kombinationen weniger Wiederholungen und jede Aktualisierung zeigt nur ein Tierpaar. Das trennt die Folgen von Kapazität, Übungsmenge und Aktualisierungsfolge noch nicht. Der [Folgeversuch](direct-binding-batches-protocol.md) verteilt die Laute innerhalb der Updates.

Die 18 CPU-Läufe benötigen zusammen 2.536,03 Prozesslaufsekunden bei maximal 25.624 KiB RSS pro Prozess. Kurze Läufe haben 153.600, lange 190.464 Zielübergänge. Jeder Übergang benötigt drei interne Schritte.

[Messungen](direct-binding-load/results.tsv) · [Antworten und Vergleichstexte](direct-binding-load/free.tsv) · [Trainingscode](../../examples/neural_signal/binding/load.rs)

~~~bash
python3 -B docs/benchmarks/tools/direct_load.py --jobs 8
python3 -B docs/benchmarks/tools/direct_load.py --report docs/benchmarks/direct-binding-load
~~~

Die vollständige Ausführung gibt das Verzeichnis mit dem eingefrorenen Modell und dem Programm aus. Für den einzelnen gezeigten Lauf in einem frischen Verzeichnis genügen diese Befehle aus dem Token-Repository.

~~~bash
cargo build --release --locked --features checkpoint --example neural_signal
d=$(mktemp -d)
bin=target/release/examples/neural_signal
"$bin" --binding-load 14701 2 long "$d/answers.tsv" "$d/model.nvt"
for ort in Tor Bach
do
  "$bin" --complete "$d/model.nvt" "Am Tor steht ein Hund. Am Bach steht ein Kater. Auf dem Weg raschelt Laub. Vom $ort her"
done
~~~
