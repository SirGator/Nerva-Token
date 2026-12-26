# H70-A · Was nach einem Aktivitätsreset abrufbar bleibt

**Ergebnis vom 26. Dezember 2026.** Im Hauptarm bestanden 2 von 5
neuen Modellen das vorab festgelegte Kriterium. Mit einem Eingriff, der
das Schreiben auf der bekannten Füllstrecke sperrte, beantworteten alle
fünf Modelle nach dem Aktivitätsreset alle Abfragen richtig. Die
adressierte Matrix kann die Zuordnungen also tragen. Bei freier
Schreibentscheidung verliert der gelernte Pfad diese Fähigkeit je nach
Initialisierung schon nach wenigen konkurrierenden Eingaben.

[Versuchsplan vor der Messung](h70-protocol.md) ·
[2.520 geprüfte Einzelbedingungen](h70-matrix.tsv) ·
[Auswertung](tools/h70_report.py) ·
[Rust-Versuch](../../examples/key_value_recall/h70.rs)

[H70-A2](h70-gate.md) prüft in zehn weiteren Modellen ein
nachtrainiertes Schreibgate ohne vorgegebene Füllspanne.

## Hauptmessung

Jedes Modell lernte mit 864 Updates und 20.736 Zielen die Zuordnung
von vier Schlüsseln zu drei möglichen Werten. In der Prüfung lagen
15 zurückgehaltene Belegungen in je 16 neuen Schreibreihenfolgen vor.
Die vier Anfragen gehen unabhängig aus demselben Präfix hervor.
Das Training auf dem 32-Neuronen-Modell mit vier internen Schritten
blieb für alle Eingriffe identisch. Nur beim Schreiben eines Werts
wird das Merkmal der vorigen Position als Adresse verwendet. Diese
explizite Rolleninformation gehört zum Aufbau.

Die Tabelle zeigt den Arm mit gemeinsamer Adressprojektion und 1.024
Distraktoren. Die Nenner summieren fünf Initialisierungen und drei
Füllfolgen je Modell. Ein Abfragepaar verlangt zwei richtige Antworten
auf verschiedene Schlüssel mit verschiedenen Zielwerten. Ein Schreibpaar
verlangt zwei richtige Antworten bei gleichem Schlüssel und genau einem
geänderten früheren Wert. Jede ungeordnete Kombination zählt einmal.
Die 14.400 Abfragen sind abhängige Wiederholungen.

| Eingriff | Einzelne / 14.400 | Abfragepaare / 14.880 | Schreibpaare / 1.920 | Nats/Ziel |
|---|---:|---:|---:|---:|
| Intakt | 8.196 | 6.699 | 759 | 0,7824 |
| Rekurrenz gelöscht | 8.144 | 6.696 | 743 | 0,7908 |
| Matrix gelöscht | 4.896 | 1.152 | 0 | 1,1843 |
| Beide gelöscht | 4.752 | 1.248 | 0 | 1,1903 |
| Reset, 28 inhibitorische Kanten stumm | 8.128 | 6.608 | 720 | 0,7950 |
| Reset, 28 exzitatorische Kanten stumm | 7.756 | 4.966 | 450 | 1,0672 |
| Reset, Dämpfung ohne Schreibkorrektur im Fülltext | 8.448 | 6.864 | 768 | 0,7093 |
| Reset, Schreibkorrektur bei Retention 1 im Fülltext | 8.240 | 6.826 | 753 | 0,7954 |
| Reset, Fülltext-Writes vollständig gesperrt | 14.400 | 14.880 | 1.920 | 0,0191 |

### Unterschiede zwischen den Modellen

| Seed | Abfragepaare nach Reset | Schreibpaare nach Reset | Restabruf nach Plan |
|---:|---:|---:|---|
| 101 | 98,12 % | 93,49 % | ja |
| 137 | 9,68 % | 0 % | nein |
| 173 | 9,68 % | 0 % | nein |
| 211 | 7,53 % | 0 % | nein |
| 251 | 100 % | 100 % | ja |

Die vorgesehene Mindestzahl von vier erfolgreichen Initialisierungen
wurde verfehlt. Bei allen fünf blieb der zusätzliche Verlust durch
Reset unter fünf Prozentpunkten. Drei dieser fünf lagen schon mit
intakter Aktivität bei null richtigen Schreibpaaren. Die Hemmung
erfüllte das spezifische Kriterium in 0/5 Modellen. Die
exzitatorische Kontrolle gleicht die Kantenzahl an, die räumliche
Verteilung und die Beträge der Kanten können abweichen. Die Läsion
betrifft nur die Anfrage. Der Matrixinhalt wird erst nach der
rekurrenten Abfrageberechnung in den Ausgabepfad eingemischt.

Mit getrennten Projektionen erreichten nach Reset nur 3 von 1.920
Schreibpaaren beide richtigen Antworten. Mit geschützt gehaltener
Matrix waren es 1.868. Restabruf gemäß Plan gelang in 0/5 Modellen,
das spezifische Hemmungskriterium in 1/5.

### Zeitlicher Verlauf der Schreibpaare nach Reset

| Fülltokens | Gewöhnlich | Nur Dämpfung | Retention 1 mit Korrektur | Gesperrt |
|---:|---:|---:|---:|---:|
| 0 | 100 % | 100 % | 100 % | 100 % |
| 16 | 41,56 % | 100 % | 41,41 % | 100 % |
| 64 | 41,61 % | 100 % | 41,72 % | 100 % |
| 256 | 40,05 % | 96,56 % | 41,61 % | 100 % |
| 1.024 | 38,70 % | 40,00 % | 39,22 % | 100 % |

Für die Matrix M, Gate-Stärke g, Retention ρ, normierten Schlüssel k
und Wert v verwendet der Versuch die normalisierte Delta-Regel

```
M' = (1 − g + gρ) M + g (v − ρ M k) kᵀ / max(1, ‖k‖²).
```

Der Eingriff mit Nullschlüssel erhält die Dämpfung bei gleichem g.
Bei 16 Fülltokens erhält er alle Schreibpaare. Die Korrektur bei
ρ = 1 lässt bereits fast drei Fünftel scheitern. Bei 1.024 Tokens
reicht auch die wiederholte Dämpfung allein für starke Verluste aus.
Die Effekte überlappen sich. Ihre Prozentwerte dürfen deshalb nicht
addiert werden. Vollständiges Halten entspricht g = 0. Es setzt
Kenntnis der Füllgrenzen voraus. Eine selbst gelernte
Schreibentscheidung und die Speicherung an Kanten des rekurrenten
Graphen sind eigene Prüfungen.

## Reproduktion

Quellstand `02524dd`, Schwesterprojekt NERVA `ff9e408`, CPU, Rust
1.101.0, Cargo Release mit `checkpoint`. Alle fünf neuen Seeds
verwenden die Füllfolgen 301, 307 und 313. Die drei Referenzen
verwenden die historische Folge. Die regulären langen Trefferzahlen
und Verluste reproduzieren die [Vergleichstabelle](learned-address-gate-unit-retention.tsv).
Beim älteren Schreibpaarzähler zählen beide Richtungen. Die frühere
vollständige Auswertung einschließlich Retention 1 wurde zusätzlich
mit dem alten Kommando bytegleich wiederholt. Die neue Intervention
setzt ρ nur innerhalb der Füllspanne auf 1.

```bash
cargo build --locked --release --features checkpoint --example key_value_recall
mkdir -p target/h70
for seed in 11 37 91 101 137 173 211 251
do
  target/release/examples/key_value_recall --h70 "$seed" > "target/h70/a-$seed.tsv" || exit 1
done
python3 docs/benchmarks/tools/h70_report.py --combine target/h70/a-*.tsv > target/h70/combined.tsv
cmp target/h70/combined.tsv docs/benchmarks/h70-matrix.tsv
python3 docs/benchmarks/tools/h70_report.py target/h70/combined.tsv
```
