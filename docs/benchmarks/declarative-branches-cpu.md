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
