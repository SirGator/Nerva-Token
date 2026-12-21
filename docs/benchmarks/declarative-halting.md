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

## Auswertung nach Training auf einer Kopieraufgabe

```sh
cargo run --release --locked --example halting_copy > halting-copy.csv
```

Der CPU-Lauf nutzt 81 deterministisch gemischte Kopiersequenzen pro
Verzögerung. Die Aufteilung umfasst 54 Trainings-, 12 Validierungs-
und 15 Testsequenzen. Drei Seeds trainieren je Verzögerung ein Modell
mit 32 Neuronen und fester Tiefe vier für 20 Epochen. Die Modelle
lernen die Gewichte und Retentionen gemeinsam aus dem Fehler der
vier vorherzusagenden Nutzsymbole. Alle Halteregeln verwenden
dieselben trainierten Parameter. Aus Toleranzen 0,01, 0,05 und 0,1
wird die höchste gewählt, deren mittlerer Validierungsverlust
höchstens 0,02 über der festen Tiefe liegt und deren Trefferzahl
mindestens gleich hoch ist. Auf dem Testsplit werden nur die feste
Tiefe und die auf der Validierung gewählte Regel ausgewertet.
[Rohdaten](halting-copy.csv)

| Verzögerung | Regel | Mittlerer Testverlust | Testtreffer | Mediane Laufzeit |
| ---: | --- | ---: | ---: | ---: |
| 4 | Feste Tiefe | 1,1304 | 45/180 | 716 µs |
| 4 | Toleranz 0,01 | 1,1300 | 45/180 | 511 µs |
| 16 | Feste Tiefe | 1,1274 | 45/180 | 1.591 µs |
| 16 | Toleranz 0,1 | 1,1234 | 45/180 | 649 µs |

Je Seed wurde die Laufzeit eines gepackten Aufrufs aufgezeichnet.
Die Modelle erreichen auf dem Testsplit 25 % und bleiben damit unter
der Erwartung von rund 33 % beim gleichverteilten Raten unter den
drei Nutzsymbolen. Die schnelleren Auswertungen zeigen für diese
Modelle keinen beobachteten Verlust an Treffern. Ob der Befund für
Modelle gilt, die tatsächlich kopieren gelernt haben, bleibt offen.
