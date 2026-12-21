# CPU-Messung für gemeinsame Token-Präfixe

```sh
cargo run --release --locked --example declarative_branches > declarative-branches-cpu.csv
```

Der Benchmark vergleicht den Aufruf von `greedy_declarative` pro Prompt
mit einem Aufruf von `greedy_declarative_branches` für alle Fortsetzungen
eines Präfixes. Jede Fortsetzung enthält vier vorgegebene sowie acht
generierte Tokens. Gemessen wird ab Aufruf der jeweiligen API einschließlich
Planaufbau und Ausgabeallokation. Die synthetischen Prompts und das
untrainierte Modell dienen der Laufzeitmessung. Das Modell hat vier
Schichten, einen Zielverbindungsgrad von vier und vier interne Schritte.
Der mehrskalige Readout verwendet Retentionen von 0,75 und 0,99 bei
einem Mischgewicht von 0,35.

Gemessen auf AMD Ryzen 9 7900X mit Rust 1.100.1, Framework-Commit
`bde2765` und Token-Ausführung aus `6ab2c38`. Pro Konfiguration nutzt
der Benchmark die Seeds 11, 37 und 91, je einen Aufwärmdurchlauf und
vier Messpaare mit wechselnder Ausführungsreihenfolge. Jede Wiederholung
prüft Gleichheit aller generierten Sequenzen. Die Tabelle zeigt den
Median der zwölf gepaarten Laufzeitverhältnisse pro Konfiguration.
[Rohdaten](declarative-branches-cpu.csv)

| Neuronen | Präfix-Tokens | 1 Fortsetzung | 4 Fortsetzungen | 16 Fortsetzungen |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 1,01× | 1,27× | 1,34× |
| 32 | 64 | 1,02× | 2,77× | 4,77× |
| 256 | 4 | 1,00× | 1,24× | 1,33× |
| 256 | 64 | 1,02× | 2,75× | 4,80× |

Bei 64 Präfix-Tokens und 16 Fortsetzungen sinkt die Zahl der
Token-Übergänge von 1.216 auf 256. Bei vier Präfix-Tokens und derselben
Verzweigung sinkt sie von 256 auf 196. Die Messung erfasst weder
GPU-Ausführung noch Speicherverbrauch oder Modellqualität.

## CUDA-Vergleich

```sh
cargo run --release --locked --features cuda --example declarative_branches -- --cuda > declarative-branches-cuda.csv
```

Der zweite Lauf verwendet dieselben Modellkonfigurationen, Prompts,
Seeds und Messregeln auf einer GeForce RTX 3060 mit dem regulären
CUDA-Backend. In allen 144 Messpaaren stimmen die erzeugten Tokens
zwischen Einzelausführung und gemeinsamem Präfix auf der GPU überein.
Die Device-Übereinstimmung der erzeugten Tokens wurde nicht ausgewertet.
[CUDA-Rohdaten](declarative-branches-cuda.csv)

| Neuronen | Präfix-Tokens | 1 Fortsetzung | 4 Fortsetzungen | 16 Fortsetzungen |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 0,98× | 1,23× | 1,28× |
| 32 | 64 | 1,00× | 2,75× | 4,86× |
| 256 | 4 | 1,00× | 1,25× | 1,33× |
| 256 | 64 | 1,01× | 2,83× | 4,82× |

Der Vergleich der Medianzeiten aus beiden Messläufen zeigt für den
gemeinsamen Präfix in allen zwölf Konfigurationen niedrigere CPU-Zeiten.
Bei 32 Neuronen lag das Verhältnis GPU zu CPU bei 8,7 bis 8,9. Bei 256
Neuronen lag es bei 2,1 bis 2,2. Die Pfade führen die Fortsetzungen
nacheinander aus. Der Messbereich belegt keinen Vorteil durch
gleichzeitige GPU-Ausführung mehrerer Fortsetzungen.

## Gepackte Fortsetzungen

Die aktuellen Benchmark-Aufrufe liefern zusätzlich `packed_us`.
Dieser Pfad übernimmt den Präfixzustand und gruppiert Fortsetzungen
gleicher Länge. Pro Gruppe laufen Graph-Updates gemeinsam, während
jede Fortsetzung ihren eigenen Kontextzustand behält. Der gepackte
Pfad wurde jeweils nach den beiden sequenziellen Pfaden gemessen.
Auf CPU und CUDA stimmen in jeweils 144 Messpaaren alle erzeugten
Tokens zwischen den drei Pfaden auf demselben Backend überein.
[CPU-Rohdaten](declarative-branches-packed-cpu.csv)
[CUDA-Rohdaten](declarative-branches-packed-cuda.csv)

Median der gepaarten Beschleunigung gegenüber sequenzieller
Präfix-Wiederverwendung bei 16 Fortsetzungen.

| Neuronen | Präfix-Tokens | CPU | CUDA |
| ---: | ---: | ---: | ---: |
| 32 | 4 | 1,15× | 6,15× |
| 32 | 64 | 1,15× | 2,77× |
| 256 | 4 | 1,11× | 2,27× |
| 256 | 64 | 1,11× | 1,77× |

In diesen vier Konfigurationen blieb die gepackte CPU-Ausführung
schneller als die gepackte CUDA-Ausführung. Bei 256 Neuronen, vier
Präfix-Tokens und 16 Fortsetzungen betrugen die Medianzeiten
5,89 ms auf der CPU und 6,88 ms auf der GPU.

## Größere Graphen

```sh
cargo build --release --locked --features cuda --example declarative_branches
target/release/examples/declarative_branches --scaling > declarative-branches-scaling-cpu.csv
target/release/examples/declarative_branches --scaling --cuda > declarative-branches-scaling-cuda.csv
```

Der Skalierungsmodus verwendet 1.024 und 4.096 Neuronen sowie 4, 16
und 32 Fortsetzungen für einen Präfix mit 64 Tokens. Die Fortsetzungen
sind innerhalb einer Gruppe verschieden. Modellkonfiguration,
Seeds, Ausführungsreihenfolge und Messumfang pro Konfiguration
entsprechen dem Vergleich mit kleineren Graphen. Beide Läufe
verwenden dasselbe Release-Binary und die oben genannte Hardware.
[CPU-Rohdaten](declarative-branches-scaling-cpu.csv)
[CUDA-Rohdaten](declarative-branches-scaling-cuda.csv)

| Neuronen | Fortsetzungen | Gepackte CPU (ms) | Gepacktes CUDA (ms) | CPU-Zeit ÷ CUDA-Zeit |
| ---: | ---: | ---: | ---: | ---: |
| 1.024 | 4 | 13,26 | 17,65 | 0,75× |
| 1.024 | 16 | 30,75 | 33,38 | 0,92× |
| 1.024 | 32 | 54,30 | 56,89 | 0,95× |
| 4.096 | 4 | 54,20 | 58,20 | 0,93× |
| 4.096 | 16 | 126,10 | 123,13 | 1,02× |
| 4.096 | 32 | 220,19 | 206,65 | 1,07× |

Die Zeiten sind Mediane aus zwölf Wiederholungen pro Backend und
Konfiguration. Bei 4.096 Neuronen und 32 Fortsetzungen war der
CUDA-Median bei allen drei Seeds niedriger. Bei 16 Fortsetzungen
wechselte das schnellere Backend mit dem Seed. Pro Backend lieferten
alle drei Ausführungspfade in sämtlichen 72 Messwiederholungen dieselben
Tokens. Die beiden Backend-Läufe wurden nacheinander ausgeführt.

## Gemischte Suffixlängen

```sh
cargo build --release --locked --features cuda --example declarative_branches
target/release/examples/declarative_branches --ragged > declarative-branches-ragged-cpu.csv
target/release/examples/declarative_branches --ragged --cuda > declarative-branches-ragged-cuda.csv
```

Der aktuelle Pfad verarbeitet alle aktiven Fortsetzungen in einer
gemeinsamen Welle. Jede kann nach ihrem letzten vorgegebenen Token
unabhängig in die Generierung wechseln. Fertige Fortsetzungen
verlassen den Batch samt ihrem Zustand. Der Benchmark verteilt
Suffixlängen von null bis acht Tokens auf die Fortsetzungen und
vergleicht alle drei Ausführungspfade auf demselben Backend.
Bei 16 Fortsetzungen lag die gepaarte mediane Beschleunigung
gegenüber sequenzieller Präfix-Wiederverwendung auf der CPU bei
1,10× bis 1,15× und auf CUDA bei 1,71× bis 5,05×. Alle 144
Messwiederholungen je Backend ergaben identische Ausgaben zwischen
den drei Pfaden.
[CPU-Rohdaten](declarative-branches-ragged-cpu.csv)
[CUDA-Rohdaten](declarative-branches-ragged-cuda.csv)
