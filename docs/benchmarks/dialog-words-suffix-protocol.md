# Prüfplan zur Entwicklung der Wortreihenfolge

Der [Entwicklungsversuch](dialog-words-suffix.md) legt nahe, dass die
Vertauschung der Endsilben in einem späteren eigenen Block lernbar
wird. Wegen des Verlustes anderer Fähigkeiten prüfen wir sowohl die
reine Unterscheidung als auch die gleichzeitige Beherrschung.

## Gleiche Batches, zwei Lernfolgen

20 weitere Startwerte 16768 bis einschließlich 16787. Je Start
vergleichen wir die unveränderten Bedingungen `finish` und `shuffle`
aus dem Entwicklungsversuch. Zunächst eine Silbe austauschen und
andere Namen unterscheiden, danach gezielt die Vertauschung der
letzten beiden Silben üben. Die Kontrolle mischt dieselben Batches
einmal über beide Hälften. Pro Graph 3.816 Updates à 24 Beispiele,
direktes Modell mit 67 Eingabe-, 32 inneren und 67 Ausgabeneuronen,
lokalen Spuren, fester Struktur, einem Takt je Token und zwei
zusätzlichen Takten vor der ersten Antwort. Keine Auswahl des
besten Zeitpunkts. Vergleich am Ende von Epoche 4. Epochen 1–3
dienen der Diagnose.

## Vorab bestimmte Maßstäbe

* **Primär** müssen bei identischer Frage der zutreffende Name
  in der Definition und der Name mit vertauschten Endsilben beide
  korrekt beantwortet werden, einschließlich Punkt. Jede der 48
  unbekannten Namensformen wird mit beiden Kategorien geprüft.
  Wir fordern mindestens 384 zusätzliche Paare von 1.920, also
  20 Prozentpunkte, und einen strikten Vorteil in mindestens
  14 der 20 Starts.
* **Zuverlässigkeit** verlangt darüber hinaus mindestens 86 der
  96 Paare in mindestens 16 Starts.
* **Sekundär** zählen wir dieselben Paare, bei denen zusätzlich
  jede einzelne der drei Stellen durch eine andere Silbe ersetzt
  werden kann und alle drei Fälle abgewiesen werden. Gleiche
  Schwellen wie beim primären Vergleich. Als strengste Diagnose
  zählen wir vollständig gelöste Namen mit beiden Kategorien, allen
  anderen Testnamen und der Frage ohne Definition.
* Wir berichten die Änderung bei jeder Position und die Zahl der
  zuvor gelösten Fälle, die während der zweiten Hälfte verloren gehen.
  Startwerte sind die Wiederholungseinheit. Die einzelnen Fragen
  teilen sich Wortteile, Schablonen und Initialisierungen.

Ein positiver Befund gilt für die Lernfolge unter diesem
dreiphasigen Optimierungsplan. Die Reihenfolge beeinflusst auch die
Trainingsphase und damit die Lernrate, in der ein Beispiel wirkt.
Diese Prüfung belegt keine allgemeine Sprachkompetenz.

~~~sh
cargo build --release --locked --features checkpoint --example neural_dialog
root=$(mktemp -d)
python3 -B docs/benchmarks/tools/dialog_word_suffix_check.py \
  "$root/suffix-check.json.gz" --train "$root/suffix-check" \
  --binary target/release/examples/neural_dialog --jobs 8
~~~
