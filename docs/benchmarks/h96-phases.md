# H96 · Fast-Training in drei Phasen

Der native Vorhersageverlust von Fast nutzt den bestehenden
[Phasenplan](../../src/model.rs). Nach einem Entwicklungsbatch
können passende Kanten neue Relais erhalten. In Stabilisierung
entfernt die vorhandene Heuristik schwache Kanten mit geringer
geschätzter Bedeutung. Fine-Tuning optimiert mit festem Graphen
und kleinerer globaler Lernrate. Batchcheckpoint und Inferenz
erhalten die Bedeutung von Eingabe- und Ausgabeneuronen. Die
kurzlebige Fast-Spur wirkt auch bei eingefrorenen Modellparametern
weiter. [Versuchsplan](h96-phases-protocol.md) · [Rohdaten](h96-phases.tsv) ·
[Trainings-API](../../src/model/fast_training/language.rs)

## Qualität bei gleichem Datenbudget

Die 1.000er-Läufe verwenden exakt dieselben Trainingsgeschichten,
Seeds, Reihenfolgen und 90.112 Zielübergänge. Sie bewerten alle
135 Tokens und dieselben 64 Testtexte je Seed. Ein Verbtreffer
setzt das korrekte Präfix voraus. Ein richtiges Paar verlangt
zwei passende Verben bei einem ansonsten identischen Präfix.
Das entspricht der H95-Messung, in der das Tier gewechselt wird.

| Arm | Nats pro Testtoken | Richtige Tierverben | Vollständige Paare |
|---|---:|---:|---:|
| Fester Graph | 0,720 | 24 / 192 | 0 / 96 |
| Phasen mit Festgraph | 0,795 | 19 / 192 | 0 / 96 |
| Phasen und dauerhafte Oja-Regel | 0,793 | 19 / 192 | 0 / 96 |
| Phasen, Oja und Strukturänderungen | 0,794 | 19 / 192 | 0 / 96 |

Der strukturverändernde Arm fügt pro Seed 64 Relais und 128
Synapsen hinzu. In der Stabilisierung entfernt er 512 Synapsen.
Übrig bleiben 1.064 Neuronen und 15.616 Kanten. Beim festen Graphen
mit Phasen ändert sich nur die Lernrate gegenüber der Referenz
mit konstantem Faktor. In diesem Budget haben die Phasen einen
höheren mittleren Verlust. Mit Oja und Strukturänderungen bleibt
das Ergebnis ähnlich. In allen Armen bleibt die Zahl richtiger
Paare bei null. Die Schwellen für das Wachstum und Pruning und
die Lernratenfaktoren waren für den Pilot festgelegt.

![Lernkurven und tatsächliche Graphstruktur in den drei Phasen](h96-phases.png)

Bei 10.000 Ausgangsneuronen und einer Initialisierung erreicht
der phasierte Festgraph 1,256 Nats, der strukturverändernde Arm
1,253 Nats. Beide treffen 2 von 24 Verben und kein vollständiges
Paar. Der strukturverändernde Lauf endet bei 10.064 Neuronen und
160.000 Kanten. Mit einem Seed und einem kürzeren Trainingsbudget
bleibt dieser Größenvergleich explorativ.

## Technische Probe bei einer Million

Der Graph startet mit 999.999 Neuronen. Das erste Update
ergänzt ein Relais und erreicht **1.000.000 Neuronen**. Die beiden
neuen Kanten und die zwei später entfernten Kanten verändern den
Graphen während des Lernens. Im dritten Update bleibt er fest.

| Phase | Neuronen danach | Kanten danach | Dauer des Updates |
|---|---:|---:|---:|
| Entwicklung | 1.000.000 | 15.999.986 | 105,66 s |
| Stabilisierung | 1.000.000 | 15.999.984 | 96,38 s |
| Fine-Tuning | 1.000.000 | 15.999.984 | 31,00 s |

Die drei Updates umfassen zusammen 66 Zielübergänge und dauern
233,04 Sekunden einschließlich permanenter lokaler Updates
und Änderungen am Graphen. Der Aufbau läuft separat und dauert
141,97 Sekunden. Die Prozessspitze beträgt 33,43 GiB
residenten RAM. Die einzige Testgeschichte prüft die Ausführung
vor und nach dem Durchlauf. Die Million ist damit für drei
aufeinanderfolgende Strukturpolitiken erprobt. Das Training über
ein für Sprachqualität aussagekräftiges Budget steht aus.

## Vergleich mit einer kleinen Referenz und mit Qwen als Ziel

Ein kleiner kausaler Transformer mit SwiGLU (82.951 Parameter)
löst auf denselben H95-Seeds und je 90.112 Zielübergängen alle
96 Testpaare. Der native Fast-Kopf mit 83.772 Parametern und
festem Graphen trifft 0 von 96, obwohl sein gesamter Endverlust
niedriger ist. Die vollständige Paaraufgabe prüft hier die
gesuchte Nutzung des Kontextes direkter. Die beiden lokalen
Zeitmessungen entstanden ohne kontrollierte Gleichlast.
[Referenzprotokoll und Messdaten](h96-reference.md)

Als konkreten Arbeitsbezug für die langfristige Qwen-27B-Frage
verwenden wir den offiziell veröffentlichten Checkpoint
`Qwen/Qwen3.8-27B` mit festgehaltener Revision. Die eigene
Qwen-Qualitätsmessung und ein kontrollierter Vergleich von
Trainingsdaten, Rechenarbeit und Speicher stehen aus.
[Arbeitsreferenz und Vergleichsplan](h96-reference.md) ·
[Offizielle Modellkarte](https://huggingface.co/Qwen/Qwen3.8-27B)

## CUDA und Lean

Der experimentelle Hybridpfad mit `use_cuda(0)` führt die
Zellübergänge auf der RTX 3060 aus. Kopf, synaptische Aktualisierung
und Rückwärtsrechnung bleiben auf der CPU. Er ist für
Fast-Training mit festem Graphen und ohne dauerhafte lokale Regel
freigegeben. Bei 1.000 und 10.000 Neuronen bestehen die
vorgegebenen numerischen Vergleiche über zwei Updates und eine
neue Validierungsfolge. Bei 128 Neuronen übersteigt die
Logitabweichung 4,51 × 10⁻⁵ die gewählte Toleranz von 2 × 10⁻⁵.
Die Kontrolle mit identischen Gewichten ergibt wesentlich
kleinere Werte. Checkpoint-Fortsetzungen auf derselben GPU stimmen
in den geprüften Fällen bitgenau. [CUDA-Training und Kontrollen](h96-cuda.md)

Lean bestätigt für das Zählmodell eine monotone Phasenfolge.
Bei höchstens $D$ Entwicklungs- und $C$ Stabilisierungsfenstern
und durchgesetzten Eingriffsgrenzen $a$ bzw. $b$ pro Fenster
gilt die Gesamtschranke $D a + C b$. Die Topologie bleibt
nach Eintritt ins Fine-Tuning unverändert. Der Satz setzt die
Grenzen auf Hostseite und einen Lauf ohne Neustart der
Phasen voraus. [Lean-Beweis und Annahmen im Math-Repository](https://github.com/SirGator/NERVA_Math/blob/021e2d493199921f18c1397e1fd9d79e711742f5/Token/README.md#h96--struktur%C3%A4nderungen-im-dreiphasigen-training)

## Reproduktion

Vom Stammverzeichnis des Token-Repositories ausführen. Die
gewählte Linux-Messung zählt residenten Prozessspeicher.
Der Millionenlauf ist Teil der vollständigen Reproduktion
und begrenzt den virtuellen Adressraum auf 38 GiB.

```bash
cargo test --locked --release --lib phased_activity_training
python3 -B docs/benchmarks/tools/h96_phases.py docs/benchmarks/h96-phases.tsv
python3 -B docs/benchmarks/tools/h96_phases_plot.py
JOBS=6 bash docs/benchmarks/tools/h96_phases_reproduce.sh
```
