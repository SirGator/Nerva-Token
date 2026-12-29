# Welche Erfahrungen braucht ein unbekanntes Wort?

Explorative Reihe mit synthetischen deutschsprachigen Sätzen. In
dieser Testwelt haben Wölfe vier und Raben zwei Beine. Das Netz
erhält ausschließlich Zeichen, keine vorgegebenen Bedeutungen oder
Rollen. Die Aufgabe erfordert keine Aussage über reale Tiere oder
die tatsächliche Bedeutung eines erfundenen Wortes.

## Kontrollierter Wortschatz

Aus za, lu, ko, fe, mi und ra bilden wir Namen aus drei verschiedenen
Silben. 24 Namen kommen in den Lernbeispielen vor, zwölf werden
zurückgehalten. Jeder Name ist in jeder Rolle gleich häufig. Jede
Silbe ist in jeder Wortposition im Training vertreten. Sogar jedes
erste und letzte Silbenpaar der neuen Namen tritt an derselben
Position in anderen Trainingsnamen auf. `Zaluko` und `Koluza`
bleiben vollständig zurückgehalten.

## Getrennte Prüfungen

Gegeben sei `Ein Zaluko ist ein Wolf. Ein Lukofe ist ein Rabe. `.
Die Fragen sind gleich lang. Wir wechseln die Tierarten unabhängig,
verwenden beide Reihenfolgen der Namen und fragen nach jedem der
zwei Namen sowie einem dritten, der in der Vorgeschichte fehlt.

| Frage | Ziel im Beispiel |
|---|---|
| An welcher Stelle steht Zaluko? | `1.` |
| An welcher Stelle steht Lukofe? | `2.` |
| Wie viele Beine hat ein Zaluko? | `4.` |
| Wie viele Beine hat ein Lukofe? | `2.` |
| Wie viele Beine hat ein Femira? | `?.` |

`?.` ist ein explizit geübtes Zeichen für eine fehlende Zuordnung.
Die Vergleichsvariante `known` sieht dieses Ziel nie. Wir prüfen bei
ihr vor allem die acht beantwortbaren Fälle pro Paar. Bei allen
Varianten zählen wir diese acht, die vier Fälle mit fehlendem Hinweis
und die zwölf zusammen getrennt. Nur für die gemeinsam geübten Fragen
erwarten wir beide Aufgaben am selben Graphen. Ein kompletter
Doppelerfolg verlangt 24 freie Antworten für dasselbe Paar.

Bei `Wie viele Beine hat ein Zaluko?` **ohne vorherige Aussage**
werten wir jede Antwort gegen beide möglichen verborgenen Tierarten.
Ein festes Netz kann höchstens bei einer der beiden richtig liegen.
`?.` wird zusätzlich separat gezählt. Auch nach Übung fehlender
Zuordnungen bei zwei vorhandenen Aussagen ist der vollständige
Wegfall der Aussagen eine neue Eingabeform. Weitere Kontrollen
verwenden nur eine Definition und direkte Fragen nach Wolf oder
Rabe. Sie zeigen, ob sich gelernte Antworten auf diese abweichende
Frageform übertragen.

## Zeitverlauf

Die vier gleich großen Lernabschnitte umfassen je 1.104 Updates
zu 24 Beispielen. Das erste Viertel ist Entwicklung, das zweite
Stabilisierung und die zweite Hälfte Fine-Tuning. Die Topologie
bleibt für die Diagnose fest. Jeder der 36 Zeichenports hat ein
eigenes Eingangs- und Ausgangsneuron. 32 innere Neuronen und 2.220
Synapsen insgesamt. Ein oder zwei Takte je Zeichen. Nach dem letzten
Fragezeichen liegen einschließlich seines Reizes immer drei Takte
vor der ersten Antwort.

* `known` beginnt mit verschiedenen Tierarten und übt dann alle
  Belegungen, jeweils nur mit Fragen nach den beiden vorhandenen
  Namen. `contrast` nimmt den dritten Namen von Anfang an hinzu.
* `value` übt nur die Beinzahl, `position` nur die Position, jeweils
  mit allen Belegungen einschließlich der fehlenden Namen.
* `staged` übt zuerst Position, dann Beinzahl. `repeat` wechselt
  nach jedem Abschnitt. `mixed` mischt dieselben Batches.
  `combined` stellt beide Fragen zur selben Definition im selben
  Batch. Die vier Varianten enthalten exakt dieselben Einzelfälle.

Die anfängliche Erkundung verwendet den Entwicklungsstart 16530
und vier Messungen am Ende der Abschnitte. Sie ist keine unabhängige
Bestätigung. Der [Generator](tools/dialog_word_zaluko.py) prüft
Trainingsfolge und Antwortlängen. Die
[Tests](tools/test_dialog_word_zaluko.py) prüfen auch die
Häufigkeiten, die bekannten Teile der neuen Wörter und die Behandlung
der nicht beantwortbaren Fragen.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
tools=docs/benchmarks/tools
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_zaluko.py
python3 -B "$tools/dialog_word_zaluko.py" "$root/zaluko.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run" \
  --jobs 2 --seeds 16530 --arms position value known contrast staged \
  mixed repeat combined known-2 position-2 value-2 contrast-2 mixed-2 combined-2
~~~
