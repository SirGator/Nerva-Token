# Braucht ein neuer Variablenname die richtige Zeit oder den richtigen Reiz?

Wir tauschen in den zwei [eingefrorenen Graphen](dialog-identifier-distance.md)
nur das Ende der Frage aus. Die Variable ist in allen 512 Aufgaben
unbekannt. Ein zusätzlicher Punkt braucht zwei neuronale Takte.
`--prompt-wait 2` ersetzt genau diese zwei Takte durch ungestörte
Dynamik. Das Antwortbeginn-Ereignis bleibt bei beiden Vergleichen
an derselben Zeitposition. `--response-wait 2` lässt das Ereignis
früher eintreffen, verschiebt aber die erste Antwort um dieselbe Dauer.

| Reiz nach dem Namen | Zusatztakte | Ohne Punkt trainiert / 512 | Beide Richtungen / 256 | Mit Punkt trainiert / 512 | Beide Richtungen / 256 |
|---|---:|---:|---:|---:|---:|
| Unmittelbarer Antwortbeginn |0|373|154|3|0|
| Ein Takt Pause davor |1|174|15|16|0|
| Zwei Takte Pause davor |2|51|0|38|4|
| Punkt |2|0|0|272|72|
| Fragezeichen |2|0|0|180|36|
| Leerzeichen |2|12|0|33|6|
| Komma |2|63|0|31|2|
| Zwei Takte Pause nach Antwortbeginn |2|0|0|38|5|
| Punkt und zwei Takte Pause davor |4|1|0|49|0|
| Punkt und zwei Takte Pause danach |4|0|0|0|0|

Schon ein freier Takt vor dem Ereignis beeinflusst beim ersten
Graphen die Ausgaben stark. Nach zwei freien Takten sind noch 494
Operationen und 492 Zahlen richtig. Von den Namen sind es nur 51.
Der Punkt verändert bei gleicher Dauer auch die Operationen (399)
und Zahlen (270). Die inhaltliche und die zeitliche Störung haben
hier verschiedene Wirkungen. Eine zusätzliche Zeitspanne ist kein
allgemeines Mittel zur Verbesserung der Verarbeitung.

Beim zweiten Graphen ersetzt das Fragezeichen den gelernten Punkt
häufiger erfolgreich als eine gleich lange Pause. Die 38 Treffer
mit der Pause davor und danach enthalten unterschiedliche Zahlen
vollständig gelöster Umkehrpaare. Für die Schlussfolgerung über
gelernte Robustheit fehlen noch die gemeinsame Übung mehrerer
Satzenden und unabhängige Initialisierungen.

## Prüfung und Ressourcen

Die [32 Messungen](dialog-lexicon/pauses-16464.json.gz) enthalten
16.384 freie Antworten. Der Prüfer kontrolliert die jeweilige
Modellprüfsumme, die Tokenzahl, Platzierung und Dauer jedes Eingriffs
sowie die Übereinstimmung der beiden unveränderten Bedingungen mit
den früheren Antworten und deren Token-IDs. Keine Ersetzung,
Filterung oder Wiederholung einer Modellantwort. Bei jedem Eingriff
entwickeln sich neuronale Zustände und lokale Spuren weiter.

RTX 3060 mit gleichzeitigem Training eines weiteren Graphen.
192,51 s Laufzeit der Messprozesse, 191,97 CPU-s, höchstens
300.452 KiB RSS je Prozess. Kein zusätzliches Training der
untersuchten Graphen. Der GPU-Speicher wurde bei der Wiederholung
nicht separat gemessen.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_identifier_pause.py" docs/benchmarks/dialog-lexicon/pauses-16464.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
for arm in terminal late
do
  python3 -B "$tools/dialog_identifier_distance.py" "$root/distance-$arm-16464.json.gz" \
    --train "$root/distance-$arm-16464" --arm "$arm" --device 0
done
python3 -B "$tools/dialog_identifier_pause.py" "$root/pauses.gz" --reference "$root" \
  --binary target/release/examples/neural_dialog --root "$root"
~~~
