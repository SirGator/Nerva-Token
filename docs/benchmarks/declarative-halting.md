# Adaptive Halteregeln bei gepackter Generierung

```sh
cargo build --release --locked --features cuda --example declarative_halting
target/release/examples/declarative_halting > declarative-halting-cpu.csv
target/release/examples/declarative_halting --cuda > declarative-halting-cuda.csv
```

Der Versuch vergleicht feste Tiefe vier mit zwei Konvergenztoleranzen.
Die adaptiven Regeln verwenden mindestens einen und höchstens vier
Schritte. Pro Graphgröße und Seed bleiben Gewichte, Präfix, Suffixe und
Readout identisch. Die drei Seeds sind 11, 37 und 91. Aus einem gemeinsamen
Präfix mit 64 Tokens entstehen 16 Fortsetzungen mit Suffixlängen zwischen
null und acht und je acht generierten Tokens. Pro Konfiguration folgt auf
einen Aufwärmdurchlauf eine Serie von vier Messungen auf einem Ryzen 9
7900X und einer RTX 3060. Die Messung umfasst die profilierte
Generierungs-API einschließlich Planaufbau.
[CPU-Rohdaten](declarative-halting-cpu.csv)
[CUDA-Rohdaten](declarative-halting-cuda.csv)

| Neuronen | Toleranz | Summe interner Schritte | Summe der Wellenmaxima | Geänderte Fortsetzungen | CPU (ms) | CUDA (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | Feste Tiefe | 996 | 320 | 0 | 7,51 | 10,65 |
| 256 | 0,01 | 994 | 320 | 0 | 7,43 | 10,62 |
| 256 | 0,1 | 744 | 249 | 11 | 5,68 | 8,22 |
| 1.024 | Feste Tiefe | 996 | 320 | 0 | 30,63 | 33,14 |
| 1.024 | 0,01 | 993 | 320 | 0 | 30,42 | 32,83 |
| 1.024 | 0,1 | 745 | 245 | 10 | 23,19 | 25,13 |

Die Tabelle zeigt Mediane. Geänderte Fortsetzungen beziehen sich auf
die feste Tiefe desselben Modells und Backends. Innerhalb jeder
Konfiguration stimmte die gepackte Generierung mit der sequenziellen
Präfix-Wiederverwendung überein. Das Modell ist untrainiert. Der
zusätzliche Loss in den Rohdaten stammt aus synthetischen Testsequenzen
und dient der Diagnose von Verhaltensänderungen. Die Messung erlaubt
keine Aussage über die Sprachqualität trainierter Modelle.
