# Freie Fortsetzung mit einem festen Graphen auf der GPU

Im [Trainingsvergleich](direct-cuda.md) unterscheiden sich 32 von 192
Fortsetzungen trotz derselben CPU-Auswertung. Hier laden wir für beide
Ausführungen jeweils **dieselbe** eingefrorene [Wortdemo](direct-stories.md).
Die drei Archive stammen aus dem CPU-Training mit den Starts 13601 bis
13603. Die CPU reproduziert die 2.304 ursprünglichen Fortsetzungen
einschließlich der Stichproben mit festen Zufallsfolgen. Auf der RTX 3060
stimmen 2.303 Fortsetzungen mit der CPU überein.

| Auswahl | Gültig auf beiden Geräten | Unterschiedlicher Text |
| --- | ---: | ---: |
| Größte Aktivität | 384/384 | 1 |
| Native Verteilung | 127/384 | 0 |
| Top-p 0,95 | 201/384 | 0 |
| Top-p 0,90 | 247/384 | 0 |
| Top-p 0,80 | 305/384 | 0 |
| Temperaturfaktor 0,70 | 280/384 | 0 |

Beim Start 13602 und Prompt 123 mit einem Raben lautet das Ende auf
der CPU „Jetzt krächzt er.“ und auf der GPU „Sofort krächzt er.“.
In keinem Paar ändern sich Verbtreffer oder Gültigkeit. Ein guter
Greedy-Wert kann eine schwache Wahrscheinlichkeitsverteilung verdecken.
Bei der nativen Verteilung sind nur 33,1 % der Fortsetzungen gültig.
Der Vergleich gilt für einen kleinen synthetischen Test mit 135 Symbolen.
Es gibt keine Garantie für identische Ergebnisse auf anderen Geräten
oder nach längeren Fortsetzungen.

## Bedienung

Mit der Funktion `NeuralTokenInference::cuda_session(&device, rule)`
startet eine eigene Folge in Ruhe. Der Graph wird einmal übertragen.
`advance_token` führt einen Eingangspuls über vier physische Schritte
aus. Beobachtungen übertragen nur die Ausgabeaktivitäten. Die Wahl des
nächsten Tokens läuft auf der CPU. Mit `reset_sequence` lässt sich ein
neuer unabhängiger Prompt auf demselben Graphen starten. Der Zustand
der Sitzung endet beim Freigeben. Die Host-Instanz bleibt unverändert.

~~~bash
cargo build --release --locked --features cuda,checkpoint --example neural_signal --example train_neural
target/release/examples/neural_signal --device 0 --complete stories-13601.nvt "Ida sitzt auf der Mauer. Draußen ruht ein Hund" 12 1 0.5 16002
target/release/examples/train_neural --device 0 generate prose.nvt "alice was " 60 1 0.95 16002
~~~

Ohne `--device 0` läuft die Ausgabe auf der CPU. Ohne die letzten drei
Argumente verwendet sie die höchste Aktivität. Für den BPE-Aufruf ist
ein entsprechend benanntes Modell mit Tokenizer erforderlich.

## Nachvollziehen

~~~bash
python3 -B docs/benchmarks/tools/direct_stories.py /tmp/stories-check --archive docs/benchmarks/direct-stories.tsv
python3 -B docs/benchmarks/tools/direct_replay.py /tmp/stories-check
cargo test --locked --release --features cuda,checkpoint --lib neural_token::session -- --include-ignored --nocapture
~~~

Die [Messwerte](direct-replay.tsv) enthalten alle drei Starts und sechs
Auswahlverfahren. Die [Ressourcendaten](direct-replay-resources.tsv)
enthalten die Prüfsummen der Archive. Die 768 Fortsetzungen pro Start
dauerten mit Laden und Konsolenausgabe in eine Datei auf der CPU
7,74 bis 8,17 s und auf der GPU 3,32 bis 3,47 s einschließlich CUDA-Start.
Der größte Prozess-RSS betrug 26.368 bzw. 277.568 KiB ohne Grafikspeicher.
Die sechs Modi wiederholen dieselben Prompts.

Ein separater Test mit 64 Zellen, 512 Synapsen und acht Ports vergleicht
128 Eingaben nach vier Trainingsupdates. Die Aktivitäten entsprechen
an jedem Tokenende exakt der GPU-Trainingsaufzeichnung. Die maximale
Logitdifferenz zur CPU beträgt 0,000003338. Die Nutzdaten der Sitzung
bleiben bei 14.948 Byte auf dem Gerät. Der Test umfasst auch Stille,
abgelehnte Eingaben, mehrfache Beobachtung, Sampling und einen Neustart.
