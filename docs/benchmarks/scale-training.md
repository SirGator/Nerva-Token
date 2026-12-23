# Skalierung des NERVA-Token-Trainings

Der erste Pfad verwendet vier Schichten, Grad 24
und zwei interne Iterationen aus dem bestehenden
kontinuierlichen Token-Modell. Die Small-Konfiguration
verwendet 476 Neuronen, ein festes Zielvokabular von
4.096 BPE-Tokens und Fenster mit 256 Zielübergängen.
Bei 512 Zielen pro Update verarbeitet der Trainer
zwei Fenster. Innerhalb jedes Fensters fließen
neuronale Zustände fort. Die zufällig gezogenen
Fenster starten mit getrennten Zuständen.

Die erweiterte Gutenberg-Auswahl enthält neun
Trainingsbücher mit 4.844.540 normalisierten Zeichen.
Zu den drei bisherigen Büchern kommen sechs Werke
aus Gesellschaftsroman, Kriminalerzählung, Schauerroman,
Seefahrtsroman, naturwissenschaftlicher Prosa und
Weihnachtsgeschichte hinzu. Die Autoren des
Validierungsbuchs und der beiden Testbücher kommen im
Training nicht vor. Das BPE-Vokabular wird anhand der
Trainingsbücher gelernt. Bei Fortsetzung mit einem
expliziten Vokabularziel verwendet der Trainer das
Vokabular des Checkpoints und prüft dessen Größe.

[Quellen und Prüfsummen](text-pilot-gutenberg-scale-corpus.tsv) ·
[Darwin](https://www.gutenberg.org/ebooks/1228) ·
[Dickens](https://www.gutenberg.org/ebooks/46)

```sh
mkdir -p corpus-scale
for ebook in 11 12 76 514 55 16 84 1342 1661 2701 1228 46; do
  curl -fsSL "https://www.gutenberg.org/cache/epub/$ebook/pg$ebook.txt" \
    -o "corpus-scale/pg$ebook.raw"
done
python3 examples/train_text/prepare_gutenberg.py corpus-scale corpus-scale --scale
cargo build --release --locked --features cuda,checkpoint --example train_text --bin nerva-token
CORPUS=corpus-scale
target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
  "$CORPUS/small-gpu-dense-17" 8 \
  --seed=17 --neurons=476 --vocab-size=4096 --train-context=256 --eval-context=256 \
  --predictions-per-update=512 --cuda-device=0 --transformer --test-extra="$CORPUS/pg16.txt" \
  --train-extra="$CORPUS/pg12.txt" --train-extra="$CORPUS/pg76.txt" \
  --train-extra="$CORPUS/pg84.txt" --train-extra="$CORPUS/pg1342.txt" \
  --train-extra="$CORPUS/pg1661.txt" --train-extra="$CORPUS/pg2701.txt" \
  --train-extra="$CORPUS/pg1228.txt" --train-extra="$CORPUS/pg46.txt"
```

Der BPE-Trainer zählt Paare bis zu einem Zielvokabular
von 4.096 Tokens über eine begrenzte direkt adressierte
Tabelle. Er verwendet dieselbe Rangfolge bei gleichen
Paarhäufigkeiten wie die bisherige baumbasierte Version.
Für größere Zielvokabulare bleibt die sparse Zählung
verfügbar.

Der Vergleich auf der RTX 3060 mit acht Updates ergab
994.464 NERVA-Koeffizienten aus Synapsengewichten,
Embedding, Outputmatrix und Output-Bias. Der
Transformer hat 994.384 trainierbare Koeffizienten.
Der BPE-Trainer erzeugte aus den neun Büchern
1.181.065 Tokens. Der vollständige Lauf mit direkter
Paarzählung und Transformer-Referenz dauerte rund
85 Sekunden. Der vorausgehende Lauf mit der
Baumzählung und ohne Referenz dauerte rund sieben
Minuten vom Start bis zur letzten Ausgabe. Beide
NERVA-Inferenz- und Trainingsarchive bei Update 8
sind bytegleich. Die Zeiten betreffen vollständige
Einzelläufe einschließlich Training und Export.

Eine eigene Trainingsgröße kann dasselbe Vokabular
über `--vocab-size=4096 --tokenizer-from=MODEL`
übernehmen. Beim Fortsetzen verwendet
`--resume-from=CHECKPOINT --vocab-size=4096` den
Tokenizer aus dem Trainingsarchiv. Für eine
identische Fortsetzung müssen insbesondere
Korpusreihenfolge, Kontext und Vorhersagebudget
übereinstimmen.

Für längere zusammenhängende Eingaben kann der
eigenständige NERVA-Lauf beispielsweise
`--train-context=512 --bptt-window=256` verwenden.
Die Vorwärtsaktivität bleibt über die Grenze
zwischen den beiden BPTT-Abschnitten erhalten.
Gradienten enden an der Abschnittsgrenze.
Ein CUDA-Test mit 4.096 Tokens und 512 Übergängen
pro Sequenz verarbeitete zwei solche Updates.

## Fortsetzung und Vergleich

Der Acht-Update-Lauf wurde mit identischen
Trainingsfenstern sowohl auf der CPU als auch
auf CUDA bis Update 16 fortgesetzt. Die protokollierten
Trainingsverluste stimmen an Update 9 und 16 überein.
Die Verluste beider exportierter Modelle weichen
auf den vollständigen Testbüchern um weniger als
0,000001 Nats pro Token ab.

| Fortsetzung von Update 8 auf 16 | Training | Vorhersagen/s |
| --- | ---: | ---: |
| CPU, zwei Fenster | 3,664 s | 1.117,90 |
| RTX 3060, zwei Fenster | 7,303 s | 560,87 |

Die Zeitmessung umfasst Training inklusive
Gradienten und Optimizer, ohne Tokenisierung und
Auswertung. Bei zwei Fenstern pro Update ist der
gesamte CUDA-Trainingspfad langsamer als die CPU.

Ein weiterer GPU-Lauf setzt denselben Checkpoint
bis Update 128 fort. Dazu den oben gezeigten Befehl
mit dem Zielverzeichnis `small-gpu-128-17`, dem
Updateziel 128 und zusätzlich
`--resume-from="$CORPUS/small-gpu-dense-17/training.nt"`
sowie `--best-validation-every=32` ausführen.
Die Transformer-Referenz wird auf denselben Fenstern
bis Update 128 vollständig neu trainiert.

| Testbuch | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: |
| The Wonderful Wizard of Oz | 7,34663 | 7,38534 | 6,79766 |
| Peter Pan | 7,34218 | 7,35466 | 6,84041 |

Verluste sind Nats pro Token auf den vollständigen
Testausschnitten. Der erste Lauf verwendet Seed 17.
Der vollständige NERVA-Validierungsverlust sinkt
von 8,68499 bei Update 8 auf 7,34953 bei Update 128.
Der Export lässt sich über `nerva-token generate`
laden und generiert freie Fortsetzungen. Die
Stichproben nach 128 Updates enthalten weiterhin
Wortfragmente und unzusammenhängende Passagen.

[Trainingszeiten](text-pilot-gutenberg-scale-small-training.tsv) ·
[Verluste](text-pilot-gutenberg-scale-small-loss.tsv) ·
[Archivprüfsummen](text-pilot-gutenberg-scale-small-artifacts.tsv)

Eine getrennte Durchsatzprobe mit 16 Fenstern pro
Update verarbeitete auf CUDA 8.192 Vorhersagen in
14,355 Sekunden (rund 571 Vorhersagen/s).
Dazu den Small-Befehl mit `--predictions-per-update=4096`,
`--tokenizer-from="$CORPUS/small-gpu-dense-17/model.nt"`
und zwei Updates ohne Transformer ausführen.
Die Probe ändert die Batchgröße und dient dem
Durchsatzvergleich. Im Vergleich zu rund 558
Vorhersagen/s bei zwei Fenstern zeigt die größere
Batchgröße auf diesem Stand keinen großen Gewinn.

Das Skript `docs/benchmarks/tools/prose_scale_report.py`
prüft Modellgröße, Checkpoint-Grenzen, Testziele
und protokollierte Verluste und schreibt die drei
verlinkten Tabellen. Aufruf aus dem Repo mit
`python3 docs/benchmarks/tools/prose_scale_report.py "$CORPUS" docs/benchmarks`.

## Engpass im Ausgabekopf

Der Small-Checkpoint aus Update 8 wurde auf derselben RTX 3060
in abwechselnden Läufen bis Update 16 fortgesetzt. Jeder Lauf
bewertet dieselben 4.096 Vorhersageziele. Drei GPU-Wiederholungen
pro Variante und ein CPU-Lauf pro Variante messen nur die Zeit
in den Trainingsupdates. Das Trainings- und das Inferenzarchiv
sind innerhalb jedes Backends über alle Varianten bytegleich.

| Backend und Änderung | Trainingszeit | Vorhersagen/s |
| --- | ---: | ---: |
| CUDA, Ausgangsstand | 7,165 s | 571,67 |
| CUDA, gemeinsamer Upload für Zellparameter und Eingabe | 7,173 s | 571,03 |
| CUDA, gemeinsamer Upload und zusammenhängende Readout-Zugriffe | 2,947 s | 1.389,89 |
| CPU, Ausgangsstand | 3,647 s | 1.123,11 |
| CPU, zusammenhängende Readout-Zugriffe | 1,508 s | 2.716,18 |

Die neue Schleifenreihenfolge liest den Ausgabekopf beim
Rücktransport der Gradienten zeilenweise. Für jedes Merkmal
bleibt die Summationsreihenfolge über das Vokabular erhalten.
Die Beschleunigung beträgt auf CUDA rund das 2,4-Fache. Die
CPU profitiert ebenfalls. Der CUDA-Pfad verwendet weiterhin
die neuronalen Zellübergänge auf der GPU und berechnet die
Readout-Gradienten auf dem Host. Im gemessenen Aufbau bleibt
die CPU schneller.

Zur Wiederholung den Befehl für Small bis Update 128 mit
dem Zielupdate 16, dem Resume-Archiv aus Update 8, ohne
Transformer und ohne Validierungsexporte ausführen. Für CPU
`--cuda-device=0` weglassen. Die Messung verwendet die
Quellstände aus der folgenden Tabelle.

| Variante | NERVA | NERVA Token |
| --- | --- | --- |
| Ausgangsstand | `e051b8f` | `1930cad` |
| Gemeinsamer CUDA-Upload | `c759708` | `1930cad` |
| Zusätzlich zusammenhängende Readout-Zugriffe | `c759708` | `a32976a` |

[Einzelmessungen und Archivprüfsummen](text-pilot-gutenberg-scale-small-dispatch.tsv)

## Frühe Medium-Trainingsläufe

Für Medium wird die gleiche Architektur mit 2.410
Neuronen verwendet. Der Lauf lädt das BPE-Vokabular
des Small-Exports, initialisiert die Gewichte aber
neu. NERVA hat 5.001.712 Koeffizienten und die
Transformer-Referenz 5.001.536. Beide verwenden
Seed 17 und dieselben 256er-Fenster und Zieltokens.

Der Ausgabekopf benötigt hier eine kleinere Lernrate.
Mit der bisherigen Rate 0,02 beträgt der vollständige
Validierungsverlust nach vier Updates 12,79405 Nats pro
Token. Mit `--head-lr=0.002` fällt er vom gleichen
Initialisierungsstand (10,00795) auf 9,57341 nach vier
Updates und 9,04354 nach 16 Updates. Die übrigen
Modell- und Datenparameter bleiben gleich. Die beiden
Vier-Update-Werte wurden aus den eingefrorenen
Checkpoints über das ganze Validierungsbuch ausgelesen.

Für die Wiederholung im Small-Befehl `--neurons=2410`
und `--tokenizer-from="$CORPUS/small-gpu-dense-17/model.nt"`
verwenden. Der erste Lauf verwendet vier Updates und
die voreingestellte Lernrate. Der zweite verwendet
16 Updates, `--head-lr=0.002` und
`--best-validation-every=4`. Der reguläre
Transformer-Vergleich bleibt jeweils aktiv.
`--no-preview` kann die zusätzlichen Vorschauen nach
dem Archivexport überspringen.

| Medium-Lauf | Testbuch 55, NERVA | Testbuch 16, NERVA | Testbuch 55, Transformer | Testbuch 16, Transformer |
| --- | ---: | ---: | ---: | ---: |
| 4 Updates, Head-Lernrate 0,02 | 12,62779 | 12,65859 | 8,05418 | 8,05191 |
| 16 Updates, Head-Lernrate 0,002 | 9,05205 | 9,09839 | 7,92976 | 7,94852 |

Die Verluste sind Nats pro Token. Innerhalb jeder
Zeile verwenden NERVA und Transformer dieselben
Trainingsfenster und Testziele. Der Vergleich der
beiden Head-Lernraten bei gleichem Updatebudget
verwendet die oben ausgewiesene Validierung nach
vier Updates. Der Medium-Pilot bleibt ein Ein-Seed-
Versuch; die sichtbare Abnahme des Verlusts beim
kleineren Schritt ist ein Ergebnis für diesen Start.

## Large-Funktionstest und Startverluste

Der Large-Funktionstest verwendet 9.650 Neuronen,
20.002.992 Koeffizienten und denselben BPE-Tokenizer.
Er führt auf CUDA ein volles Fenster mit 256
Zielübergängen aus. Ausgehend vom Small-Befehl
sind dafür `--neurons=9650`,
`--predictions-per-update=256`,
`--head-lr=0.002`, `--no-preview` und das
Updateziel 1 gesetzt. Der reine NERVA-Lauf
verwendet `--tokenizer-from` und überspringt
`--transformer` und `--test-extra`.

| Größe | Readout-Breite | Validierung vor Training | Überschuss über ln(4096) je Readout-Merkmal |
| --- | ---: | ---: | ---: |
| Small | 119 | 8,65992 | 0,002875 |
| Medium | 603 | 10,01053 | 0,002807 |
| Large | 2.413 | 14,57448 | 0,002593 |

Der Startverlust steigt deutlich mit der Readout-Breite.
Die Initialisierung zieht die Gewichte des Ausgabekopfs
in allen drei Größen aus demselben Intervall.
Bei unabhängigen, zentrierten Gewichten ist die bedingte
Varianz eines Logits das Produkt aus Gewichtsvarianz
und der quadrierten Norm des Eingabevektors. Der
beobachtete Verlustanstieg macht dadurch die Skalierung
der Logits zu einer konkreten Untersuchung für die
größeren Modelle. Die Tabelle allein identifiziert
die Ursache nicht. Der Large-Validierungsverlust nach
einem Update beträgt 14,25447 Nats pro Token. Dieser
Lauf prüft GPU-Training und Export, ohne die
Sprachqualität des Modells zu belegen.

[Trainingsdaten](text-pilot-gutenberg-scale-larger-training.tsv) ·
[Medium-Vergleich](text-pilot-gutenberg-scale-larger-test.tsv) ·
[Validierung der Head-Lernraten](text-pilot-gutenberg-scale-larger-medium-head-rates.tsv) ·
[Archivprüfsummen](text-pilot-gutenberg-scale-larger-artifacts.tsv)

## Breitenabhängige Initialisierung des Ausgabekopfs

Die frühere Initialisierung verwendete für jede
Readout-Breite dieselbe Ziehung aus dem Intervall
zwischen −0,1 und +0,1. Die Option
`--head-init-reference-width=119` multipliziert dieselben
gezogenen Gewichte mit `sqrt(119 / readout_width)`.
Damit bleibt die Initialisierung bei der
Small-Readout-Breite von 119 gleich. Bei unabhängigen
zentrierten Gewichten ist die anfängliche
Logitvarianz proportional zur Gewichtsvarianz
mal der quadrierten Norm der Readout-Merkmale.
Der Faktor gleicht die Breite aus, wenn die
mittlere quadratische Merkmalsamplitude konstant
bleibt. Topologie, Tokenizer und Kalibrierung der
neuronalen Merkmale werden dadurch nicht geändert.

Für den Medium-Vergleich wird der bisherige
16-Update-Lauf mit Head-Lernrate 0,002, Seed 17
und 2.410 Neuronen wiederholt. Hinzu kommen
`--head-init-reference-width=119` und `--no-preview`.
Das Zielverzeichnis lautet `medium-scaled-head-17`.
Die CPU-Transformer-Referenz und Fenster bleiben
gleich. Der Large-Lauf verwendet denselben
Initialisierungsfaktor bei 9.650 Neuronen,
vier Updates und 256 Zielübergängen pro Update.
Der Large-Lauf ist ein CUDA-Funktionstest mit
Verlustmessung auf dem Haupttestbuch. Das
Zielverzeichnis ist `large-scaled-head-17`.

Small verwendet das bisherige Archiv
`small-gpu-128-17/training.nt` zum Wiedereinstieg.
Bis Update 512 werden mit denselben Daten,
256 Kontexttokens und 512 Zielübergängen pro
Update CPU-Training und eine neue parametergleiche
Transformer-Referenz ausgeführt. Die bisherigen
Lernraten werden aus dem NERVA-Archiv übernommen.
Die neuen Optionen für diesen Lauf sind
`--resume-from="$CORPUS/small-gpu-128-17/training.nt"`,
`--best-validation-every=128` und `--no-preview`.
Der Zielpfad ist `small-cpu-512-17`. Die
Initialisierungsoption gilt nur für neue Modelle.

```sh
python3 docs/benchmarks/tools/prose_scale_initialization_report.py \
  "$CORPUS" docs/benchmarks --nerva-token target/release/nerva-token
```

| Medium, 16 Updates | Validierung vor Training | Validierung danach | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: | ---: | ---: |
| Konstantes Initialisierungsintervall | 10,01053 | 9,04670 | 9,05205 | 9,09839 |
| Breitenabhängige Initialisierung | 8,64681 | 8,30485 | 8,29309 | 8,32837 |
| Transformer-Referenz | 8,36124 | 7,90118 | 7,92976 | 7,94852 |

Die Verluste sind Nats pro Token. Die
breitenabhängige Initialisierung verbessert beide
Medium-Testbücher in diesem Seed bei identischer
Head-Lernrate von 0,002. Die Ergebnisse des
Transformers bleiben im wiederholten Vergleich
exakt gleich. Er erreicht weiterhin auf beiden
Testbüchern den niedrigeren Verlust.

## Small nach 512 Updates

| Updates | Testbuch 55, NERVA | Testbuch 16, NERVA | Testbuch 55, Transformer | Testbuch 16, Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 7,34663 | 7,34218 | 7,38534 | 7,35466 |
| 512 | 6,28247 | 6,33917 | 6,34548 | 6,38276 |

Die Verluste sind Nats pro Token. Im Ein-Seed-Lauf
liegen NERVA und der Transformer nach 512 Updates
unter der Bigramm-Referenz von 6,79766 bzw.
6,84041. Der vollständige NERVA-Validierungsverlust
sinkt von 7,34953 bei Update 128 auf 6,36104 bei
Update 512. Dieses Update wird auf dem
Validierungsbuch ausgewählt. Die 384 weiteren
CPU-Updates benötigen 72,075 Sekunden reine
Trainingszeit. Die freie Generierung kann das
exportierte Modell regulär laden. Beispielausgaben
enthalten verständliche Teilphrasen, aber auch
unverbundene Satzteile und fehlerhafte Wortformen.


Bei 24 zurückgehaltenen Wortanfängen mit je drei
Sampling-Seeds erzielt Small bei beiden Budgets
0/72 exakte Erstworttreffer. Die Zahl wiederholter
Zeichen-Vierergruppen unter den ersten 64
generierten Zeichen steigt von 62 auf 81 je 4.392.
Die Stichprobe zeigt keinen Vorteil der längeren
Trainingsdauer bei diesen beiden Messwerten.

## Large mit skalierter Initialisierung

Bei Large sinkt der Startverlust mit derselben
Breitenskalierung von 14,57448 auf 8,63121 Nats
pro Token. Der erste Trainingsschritt verwendet
dieselben 256 Zielübergänge wie der vorherige
Large-Funktionstest und erreicht 8,64085 statt
14,53358 Nats Trainingsverlust pro Token.
Nach vier Updates beträgt der Validierungsverlust
8,66287 Nats pro Token. Dieser kurze Lauf belegt
einen vergleichbareren Start und liefert einen
neuen Trainingscheckpoint. Er liefert noch
keine Aussage über die Sprachqualität von
Large oder einen Vergleich mit einem
parametergleichen Large-Transformer.

[Trainingsverlauf](text-pilot-gutenberg-scale-initialization-training.tsv) ·
[Vergleich pro Testbuch](text-pilot-gutenberg-scale-initialization-test.tsv) ·
[Freie Small-Fortsetzungen](text-pilot-gutenberg-scale-initialization-generation.tsv) ·
[Modell- und Checkpointprüfsummen](text-pilot-gutenberg-scale-initialization-artifacts.tsv)

## Large bei längerer Fortsetzung

Der CUDA-Lauf mit Seed 17 setzt den skaliert
initialisierten Large-Checkpoint nach Update 4 fort.
Er verwendet 20.002.992 trainierbare Koeffizienten,
256 Kontexttokens und 256 Zielübergänge pro Update.
Der Vergleichstransformer hat 20.002.816 Parameter
und erhält dieselben Batch-Fenster ab Update 1.
Die Lernraten des NERVA-Checkpoints betragen
0,0001 für das Backbone und 0,002 für den Kopf.

| Large-Checkpoint | Vollständiger Validierungsverlust in Nats pro Token |
| --- | ---: |
| 4 | 8,658158868 |
| 32 | 9,881253120 |

Der Verlust wächst auf demselben Validierungssplit
um 1,223094252 Nats pro Token. Die ersten vier
Updates hatten die Stabilität dieses Trainingslaufs
also noch nicht gezeigt. Der Zwischenstand liefert
einen Anlass für einen kontrollierten Vergleich mit
niedrigeren Lernraten. Die Ursache des Anstiegs und
der abschließende Transformer-Vergleich bleiben offen.

Der Lernratenvergleich beginnt bei Update 0. Er
verwendet Seed 17, denselben 4.096-Token-BPE-Tokenizer
aus dem Large-Export, dieselben Trainingsfenster,
dieselbe Breitenkalibrierung und 32 Updates zu je
256 Zielübergängen. Die Backbone-Lernrate bleibt
0,0001. Die Head-Lernrate ist 0,0002. Bewertet wird
der vollständige Validierungssplit bei Update 32.
Der gemessene Startverlust von 8,631206 Nats pro
Token stimmt auf sechs Nachkommastellen mit dem
ursprünglichen Large-Start überein.

## Medium mit dem Trainingsbudget von Small

Der Medium-Fortsetzungslauf lädt
`medium-scaled-head-17/training.nt` nach Update 16.
Er verwendet dieselben 512 Updates mit je 512
Zielübergängen wie der bestehende Small-Vergleich.
Das ergibt pro Modell und Referenz 262.144
Trainingsziele einschließlich der vor dem
Wiedereinstieg verarbeiteten Ziele. Für Medium
wird die Transformer-Referenz ab Update 1 mit
denselben Fenstern trainiert.

Für den Aufruf aus dem Abschnitt zur Breitenkalibrierung
bleiben die Dokumente und Auswertungsfenster gleich.
Das Updateziel ist 512. Hinzu kommen
`--resume-from="$CORPUS/medium-scaled-head-17/training.nt"`,
`--best-validation-every=64` und `--no-preview`.
Beim Fortsetzen übernimmt der Trainer die Lernraten
aus dem Archiv. Die Initialisierungsoption entfällt.
Der Trainer prüft den Tokenizer gegen das Archiv.

| Head-Lernrate | Vollständiger Validierungsverlust bei Update 32 |
| --- | ---: |
| 0,002 | 9,881253120 |
| 0,0002 | 8,344814274 |

Mit der kleineren Head-Lernrate sank der
Validierungsverlust gegenüber dem eigenen Start
von 8,626161032 auf 8,344814274 Nats pro Token.
Bei identischem Updatebudget liegt er damit
1,536438846 Nats unter dem Lauf mit 0,002.
Der Befund betrifft Seed 17 und 8.192
Trainingsziele je Arm. Er stützt die Wahl der
kleineren Head-Lernrate für eine längere
Fortsetzung. Sprachqualität und Stabilität
jenseits dieses Messpunkts bleiben zu prüfen.

## Large-Textgenerierung nach 32 Updates

Zwei exportierte Large-Checkpoints wurden auf
denselben 24 zurückgehaltenen Prompts mit je drei
Sampling-Seeds und Temperatur 0,8 ausgewertet.
Der Vergleich berücksichtigt die ersten 64 Zeichen
jeder erzeugten Fortsetzung. Die Checkpoints
unterscheiden sich in Lernrate und Trainingsdauer.

| Checkpoint | Exakte erste Wörter | Bekannte vollständige Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: |
| Head-Lernrate 0,002, Update 4 | 2/72 | 418/584 | 71/4.392 |
| Head-Lernrate 0,0002, Update 32 | 0/72 | 334/570 | 32/4.392 |

Der neuere Checkpoint wiederholt weniger
Zeichenfolgen. Gleichzeitig enthält er weniger
bekannte Wörter und verfehlt alle erwarteten
ersten Wörter. Die Stichprobe belegt keine
Verbesserung der verständlichen Textgenerierung.
Auf dem ersten Testbuch liegt der Verlust bei
8,405459 Nats pro Token, gegenüber 6,797657
für die Bigramm-Referenz.

Die Auswertung lässt sich mit
`prose_scale_initialization_report.py` reproduzieren.
Pro Checkpoint wird `--generation-model LABEL ARCHIV`
übergeben, zusammen mit `--nerva-token` und dem Pfad
für `--generation-output`. Die Tabelle enthält
Prompts als Buch und Zieloffset sowie die generierten
Fortsetzungsausschnitte.

[Einzelmessungen und Fortsetzungen](text-pilot-gutenberg-large-generation.tsv)

## Überschneidungen zwischen Datensplits

Die Prüfung vergleicht die vollständigen Buchtexte
nach derselben Normalisierung wie für das Training,
vor Auswahl der Validierungs- und Testausschnitte.
In den 29 dokumentierten Buchpaaren über verschiedene
Splits findet sie keine identische Folge von 16
aufeinanderfolgenden normalisierten Wörtern. Die
Prüfung erfasst exakte Wortfolgen und liefert
keine Aussage über umformulierte Passagen.

```sh
python3 examples/train_text/audit_gutenberg_splits.py "$CORPUS" --scale
```

[Prüfergebnis je Buchpaar](text-pilot-gutenberg-scale-split-overlap.tsv)

## Erweiterter Trainingskorpus

Die erweiterte Zusammenstellung umfasst 26
Trainingsbücher mit 22.417.414 normalisierten
Zeichen. Das sind rund 4,63-mal so viele Zeichen
wie im Korpus mit neun Trainingsbüchern. Hinzu
kommen unter anderem Philosophie, Lyrik,
Autobiografie, Schauerliteratur und frühe
Science-Fiction. Die vorhandenen Validierungs-
und Testdokumente behalten ihre Prüfsummen.
Die 80 Buchpaare über Split-Grenzen hinweg
enthalten keine identische normalisierte
16-Wort-Folge.

Die 17 zusätzlichen Rohdateien stammen aus dem
[UK Mirror Service](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/).
Die Rohtexte verbleiben in der lokalen Messumgebung.
Die Quellenliste von Project Gutenberg führt diesen
[Spiegelserver](https://www.gutenberg.org/MIRRORS.ALL)
und die [Nutzungsbedingungen](https://www.gutenberg.org/policy/license.html).

Aus dem Token-Repository werden die vorhandenen
zwölf Rohdateien in das erweiterte Korpusverzeichnis
kopiert. Für die neuen Bücher lässt sich dieselbe
Spiegelstruktur wie bei der Messung verwenden.

```sh
mirror=https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg
mkdir -p "$EXPANDED"
cp "$CORPUS"/*.raw "$EXPANDED/"
for id in 2600 174 1400 1184 74 45 345 36 98 135 205 2376 2680 1497 3207 1232 5827; do
  prefix=$(printf %s "${id%?}" | sed 's/./&\//g')
  curl --fail --location "$mirror/$prefix$id/$id-0.txt" -o "$EXPANDED/pg$id.raw"
done
python3 examples/train_text/prepare_gutenberg.py "$EXPANDED" "$EXPANDED" --expanded
python3 examples/train_text/audit_gutenberg_splits.py "$EXPANDED" --expanded
```

[Quellen-IDs und Prüfsummen](text-pilot-gutenberg-expanded-corpus.tsv) ·
[Split-Prüfung](text-pilot-gutenberg-expanded-split-overlap.tsv)

## Zustandsübernahme über Kontextfenster hinweg

Zwei exportierte Backbones bewerten dieselben
Testübergänge einmal mit einer getrennten Sitzung
je 256 Zielübergänge und einmal mit einer einzigen
Sitzung pro Dokument. Der zweite Durchlauf führt den
neuronalen Zustand über die 256er-Grenzen fort.
Beide Durchläufe starten jedes Testbuch frisch und
bewerten dieselben 3.961 beziehungsweise 4.096
Zielübergänge. Die Modelle wurden mit 256er-Fenstern
trainiert.

| Modell und Testbuch | Reset je 256 | Zustand je Dokument |
| --- | ---: | ---: |
| Small, Update 512, Buch 55 | 6,282474 | 6,282678 |
| Small, Update 512, Buch 16 | 6,339173 | 6,339379 |
| Medium, Update 64, Buch 55 | 7,923273 | 7,923743 |
| Medium, Update 64, Buch 16 | 7,847498 | 7,847723 |

Der dokumentweit fortgeführte Zustand senkte den
Verlust in diesen vier Vergleichen nicht. Die
Unterschiede liegen unter 0,0005 Nats pro Token.
Die Rechnung bündelt Verluste je Fenster in FP32.
Der Vergleich misst den Gesamteffekt auf diesen
Dokumenten. Er beantwortet noch nicht, ob der
Zustand einzelne Übergänge direkt nach der
Fenstergrenze verbessert.

```sh
for context in 256 8192; do
  target/release/examples/train_text --evaluate-characters "$MODEL" \
    "--context=$context" "$CORPUS/pg55.txt" "$CORPUS/pg16.txt"
done
```

## Transformer-Vergleich fortsetzen

Bei einem Vergleich speichert `--transformer-checkpoint=PATH` nach dem
letzten Update Gewichte, AdamW-Zustand und Trainingskonfiguration der
Referenz. `--transformer-resume-from=PATH` aktiviert den Vergleich und
setzt die Referenz aus dem Archiv fort. Gib dabei das neue Gesamtziel für
die Update-Anzahl sowie dieselbe Lernrate, dieselben Trainingsdokumente
und dasselbe Vokabular an. Verwende für den fortgesetzten Lauf denselben
Trainer-Build und für das nächste Archiv einen freien Pfad.

Mit `--resume-from` können beide Modelle gemeinsam fortgesetzt werden.
Jedes Modell verarbeitet nur die noch fehlenden Updates. Die Fensterfolge
bleibt pro Update für beide Modelle gleich. Mit `--reference-from` kann
auch allein die Transformer-Referenz weitertrainiert werden. Die
ausgegebenen Trainingszeiten beziehen sich auf den jeweiligen Aufruf.

## Generierung und Testverlust neuerer Checkpoints

Die exportierten Checkpoints von Medium nach 128
Updates und Large nach 64 Updates wurden mit
demselben Promptverfahren wie zuvor ausgewertet.
Das Training verwendete bei Medium 512 Zielübergänge
je Update und bei Large 256. Die Checkpoints
stellen unterschiedliche Trainingsbudgets dar.

| Checkpoint | Testbuch 55 | Testbuch 16 | Exakte erste Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: |
| Medium, Update 128 | 7,605144 | 7,531969 | 0/72 | 86/4.392 |
| Large, Head-Lernrate 0,0002, Update 64 | 8,091967 | 8,039488 | 1/72 | 31/4.392 |

Die Testverluste sanken gegenüber den jeweils
früheren Messpunkten. Auf derselben Promptstichprobe
bleiben exakte Erstworttreffer selten. Beide
Checkpoints liegen auf beiden Testbüchern über
der Bigramm-Referenz.

[Generierte Fortsetzungen und Einzelmessungen](text-pilot-gutenberg-medium-large-checkpoints-generation.tsv)

## Small auf dem erweiterten Korpus

Der Lauf mit Seed 17 und 994.464 Koeffizienten
verarbeitete 262.144 Trainingsübergänge in 512 Updates.
Er behielt den zuvor trainierten BPE-Tokenizer bei.
Er kodiert 5.710.856 Trainingstokens im erweiterten
Korpus. Der Transformer mit 994.384 Parametern
erhielt dieselben Fenster. Der frühere Small-Lauf
begann auf CUDA und setzte ab Update 128 auf CPU
fort. Der erweiterte Lauf lief vollständig auf CPU.

| Korpus und Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| Bisherig, NERVA | 6,282474 | 6,339173 |
| Erweitert, NERVA | 6,184741 | 6,238157 |
| Erweitert, Transformer | 6,337574 | 6,340547 |
| Erweitert, Bigramm | 6,021248 | 6,101106 |

NERVA erzielte auf beiden Büchern geringere Verluste
als der parametergleiche Transformer. Die
Bigramm-Referenz profitierte ebenfalls vom
erweiterten Korpus und erzielte die niedrigsten
Verluste. Die Generierung traf auf derselben
Promptstichprobe wie zuvor 0 von 72 erwarteten
Erstwörtern. Die Zahl wiederholter Zeichen-
Vierergruppen sank von 81 auf 75 je 4.392.
Das bessere Testergebnis liefert damit bislang
keinen Beleg für verständlichere Fortsetzungen.

[Generierte Fortsetzungen auf dem erweiterten Korpus](text-pilot-gutenberg-expanded-small-generation.tsv)

## Lernrate der Large-Transformer-Referenz

Der parametergleiche Transformer mit der bisherigen
Lernrate 0,003 erreichte nach 128 Updates einen
Validierungsverlust von 43,551386 und auf der
Testvorschau 46,694046 Nats pro Token. Die
Validierung lag vor dem Training bei 8,350032.
Der Anstieg zeigt, dass dieser Start mit der
bisherigen Lernrate keine belastbare Referenz
für die Sprachqualität von Large liefert.

Ein Referenzlauf mit `--reference-from=MODEL`
und `--transformer-lr=0.0003` verwendet dieselben
Trainingsfenster, denselben Seed und dasselbe Budget.
Die Option betrifft den Transformer-Optimierer.
Ohne Angabe gilt weiterhin die bisherige Rate 0,003.

## Large bei gleichem Budget von 128 Updates

Beide NERVA-Läufe verwendeten Seed 17, die
breitenabhängige Initialisierung und 32.768
Zielübergänge. Die Auswertung nutzt dieselben
Trainingsfenster und Testdokumente.

| Head-Lernrate | Vollständige Validierung | Testbuch 55 | Testbuch 16 | Exakte erste Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0,002 | 8,528640 | 8,608569 | 8,499311 | 0/72 | 149/4.392 |
| 0,0002 | 7,687939 | 7,789307 | 7,701613 | 0/72 | 80/4.392 |

Die niedrigere Lernrate verbesserte alle drei
Verlustwerte und reduzierte Wiederholungen.
Beide Checkpoints verfehlten alle erwarteten
Erstwörter. Die niedrigere Lernrate erreicht
auf beiden Testbüchern weiter höhere Verluste
als die Bigramm-Referenz. Der kalibrierte
Transformer-Vergleich läuft separat.

[Generierte Fortsetzungen bei gleichem Trainingsbudget](text-pilot-gutenberg-large-update-128-generation.tsv)

## Large mit 262.144 Trainingsübergängen

Der CUDA-Lauf setzt den Export mit Head-Lernrate
0,0002 nach Update 128 bis Update 1.024 fort.
Bei 256 Zielübergängen pro Update entspricht das
dem bisherigen Small- und Medium-Budget von
262.144 Zielübergängen. Large hat weiterhin
eine Sequenz pro Update, Small und Medium zwei.
Gleich viele Trainingsübergänge bedeuten hier
unterschiedlich viele Optimiererschritte.

```sh
set --
for id in 12 76 84 1342 1661 2701 1228 46; do
  set -- "$@" "--train-extra=$CORPUS/pg$id.txt"
done
target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
  "$OUTPUT" 1024 --seed=17 --neurons=9650 --vocab-size=4096 --train-context=256 \
  --eval-context=256 --predictions-per-update=256 --cuda-device=0 \
  --resume-from="$LARGE_128_CHECKPOINT" --best-validation-every=128 \
  --no-preview --test-extra="$CORPUS/pg16.txt" "$@"
```

Der Lauf übernimmt Lernraten und Zustand des
Optimierers aus dem Trainingsarchiv. Der
Transformer-Vergleich bei Update 128 bleibt
ein eigener Lauf mit übereinstimmenden Fenstern.

## Small nach 1.536 Updates auf dem erweiterten Korpus

Der fortgesetzte Small-Lauf verarbeitet bis zu diesem
Checkpoint 786.432 Zielübergänge. Auf den beiden
Testbüchern erreicht der geprüfte Export 5,872622
und 5,841682 Nats pro Token. Damit liegt er erstmals
in diesem Lauf unter der Bigramm-Referenz des
erweiterten Korpus mit 6,021248 und 6,101106.
Auf der Validierungsvorschau liegt NERVA bei
5,965177 und der gleichzeitig trainierte Transformer
bei 6,035497. Der vollständige Testvergleich mit
dem Transformer folgt am Ende des Laufs.

Auf der festen Promptstichprobe trifft der
Checkpoint ein erwartetes Erstwort in 72 Versuchen.
Bei Update 512 waren es null. Die Wiederholungen
bleiben mit 76 gegenüber 75 von 4.392
Zeichen-Vierergruppen nahezu gleich. Der
Verlustvorteil zeigt auf diesem Messpunkt
erst einen kleinen Unterschied bei den
beobachteten Generierungswerten.

[Generierte Fortsetzungen bei Update 1.536](text-pilot-gutenberg-expanded-small-update-1536-generation.tsv)

## Kalibrierter Transformer nach 128 Updates

Die Referenz mit 20.002.816 Parametern, Lernrate
0,0003 und Seed 17 absolvierte dieselben 32.768
Zielübergänge wie NERVA Large. Die Testdateien
enthalten 3.961 beziehungsweise 4.096 Vorhersagen.

| Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| NERVA Large, Head-Lernrate 0,0002 | 7,789307 | 7,701613 |
| Transformer, Lernrate 0,0003 | 7,670663 | 7,595944 |
| Bigramm | 6,797657 | 6,840410 |

Die Verluste sind Nats pro Token. Der kalibrierte
Transformer liegt auf beiden Büchern vor NERVA.
Beide neuronalen Modelle liegen beim kurzen
Trainingsbudget über dem Bigramm-Verlust. Die
Bigramm-Häufigkeiten wurden aus dem gesamten
Trainingskorpus gezählt und bilden eine Referenz
mit anderem Trainingsverfahren und Datenbudget.

Eine weitere Transformer-Referenz verwendet
dieselbe Lernrate und dieselben Fenster wie
der bisherige Transformer-Lauf. Sie trainiert
bis Update 1.024 und ermöglicht den Vergleich
mit NERVA bei 262.144 Trainingsübergängen.

## Small mit trainierter Zustandsübernahme

Zwei Läufe setzen denselben Small-Checkpoint
auf dem erweiterten Korpus von Update 1.536
bis Update 2.048 fort. Beide ziehen dieselben
512-Token-Fenster innerhalb einzelner Dokumente
und bewerten jeweils nur die letzten 256
Zielübergänge. Bei `--prefix-ablation=warm`
verarbeitet NERVA auch die ersten 256 Tokens des
Fensters. Der Zustand fließt in die Vorhersage
des bewerteten Abschnitts ein. Bei
`--prefix-ablation=cold` beginnt der bewertete
Abschnitt mit frisch initialisiertem Zustand.

Seed, Tokenizer, Lernraten und Bewertungsfenster
stimmen überein. Das Budget umfasst 262.144
zusätzliche bewertete Zielübergänge je Arm.
Der warme Arm verarbeitet zusätzliche
Präfix-Tokens. Sein Rechenaufwand ist deshalb
separat auszuweisen. Beide Exporte können
anschließend mit und ohne Zustandsreset je
256 Zielübergänge auf denselben Testdokumenten
ausgewertet werden.

## Small nach 3.072 Updates auf dem erweiterten Korpus

Der überprüfte Export erreichte auf den beiden
Testbüchern 5,645822 und 5,737150 Nats pro
Token. Bei Update 1.536 lagen die Werte bei
5,872622 und 5,841682. Die Validierungsvorschau
liegt bei 5,800773 für NERVA und 5,881544 für
den gleichzeitig trainierten Transformer.

Auf denselben 72 generierten Fortsetzungen
sank die Zahl exakter Erstworttreffer von eins
auf null. Die wiederholten Zeichen-Vierergruppen
stiegen von 76 auf 84. Die weitere Verbesserung
des Testverlusts zeigt sich in diesen beiden
Generierungsmaßen nicht. Die Auswertung nutzt
den Export aus der Validierung bei Update
3.072. Der Vergleich bis Update 4.096 läuft weiter.

[Generierte Fortsetzungen bei Update 3.072](text-pilot-gutenberg-expanded-small-update-3072-generation.tsv)

## Medium nach 512 Updates

Das Training auf dem Korpus mit neun
Trainingsbüchern endete nach 262.144
Zielübergängen. Der Trainingslauf lud den
finalen Export erneut und prüfte den
Tokenizer und den Testverlust.

| Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| NERVA Medium | 6,653695 | 6,638318 |
| Transformer | 7,719602 | 7,676799 |
| Bigramm | 6,797657 | 6,840410 |

Medium erzielt in diesem Seed geringere
Testverluste als beide Referenzen. Die
vollständige Validierung liegt bei 6,709061.
Auf 72 generierten Fortsetzungen bleiben die
exakten Erstworttreffer bei null. Gegenüber
Update 128 sinken die wiederholten Zeichen-
Vierergruppen von 86 auf 65 je 4.392.

Ein zweiter Medium-Lauf auf den 26 Trainingsbüchern
verwendet denselben BPE-Tokenizer, Seed 17, dieselbe
Breitenkalibrierung, 512 Updates mit je 512
Zielübergängen, dieselben Lernraten und eine passend
trainierte Transformer-Referenz. Der gemessene
Startverlust stimmt mit dem ersten Lauf überein.

[Generierte Fortsetzungen bei Update 512](text-pilot-gutenberg-medium-update-512-generation.tsv)

## Ergebnis der trainierten Zustandsübernahme

Beide Small-Arme haben die 512 zusätzlichen
Updates abgeschlossen. Die Tests bewerten
dieselben 3.961 beziehungsweise 4.096
Zielübergänge. Alle Verluste sind Nats pro
Token.

| Training | Testbuch 55, Reset je Fenster | Testbuch 55, Zustand je Dokument | Testbuch 16, Reset je Fenster | Testbuch 16, Zustand je Dokument |
| --- | ---: | ---: | ---: | ---: |
| Ohne Präfix | 5,765243 | 5,764877 | 5,804370 | 5,804096 |
| Mit Präfix | 5,764577 | 5,764182 | 5,803657 | 5,803384 |

Beim Training mit Präfix sank der Testverlust
in beiden Betriebsarten um weniger als 0,001
Nats pro Token. Die Verbesserung durch
dokumentspezifische Zustandsübernahme lag
in beiden Armen ebenfalls unter 0,001.
Die vollständigen Validierungsverluste
lagen bei 5,895580 ohne und 5,895640
mit Präfix.

Die im Trainer gemessene Trainingszeit lag bei
210,080 Sekunden ohne und 371,685 Sekunden
mit Präfix. Die Prozesse liefen gleichzeitig
mit weiteren Jobs. Der Zeitvergleich ist daher
eine Messung unter Last. In dieser Messung
hatte das zusätzliche Präfix keinen klaren
Qualitätsvorteil. Größere Zeithorizonte,
andere Modellzustände und einzelne Übergänge
direkt an der Grenze bleiben offen.

## Zielübergänge direkt nach der Fenstergrenze

`--score-window-boundaries` vergleicht dieselben
acht Zielübergänge nach jeder 256er-Grenze.
Die kalte Sitzung startet mit dem letzten Token
vor dem Zielbereich. Die warme Sitzung verarbeitet
zusätzlich die 256 davor liegenden Tokens. In
beiden Testbüchern ergeben sich je 120 Ziele.
Die Sitzungen beginnen an jeder Grenze frisch.

| Small-Training | Buch 55, kalt | Buch 55, warm | Buch 16, kalt | Buch 16, warm |
| --- | ---: | ---: | ---: | ---: |
| Ohne Trainingspräfix | 5,942288 | 5,929929 | 5,939300 | 5,929976 |
| Mit Trainingspräfix | 5,940263 | 5,927133 | 5,939278 | 5,930045 |

Der zusätzliche Kontext senkt den lokalen
Verlust um 0,009 bis 0,013 Nats pro Token.
Die Verbesserung tritt auch beim Modell ohne
Trainingspräfix auf. Die lokale Messung
stützt damit keinen besonderen Vorteil des
Trainingspräfixes und erlaubt keine Aussage
über weiter zurückliegende Informationen.

```sh
target/release/examples/train_text --score-window-boundaries "$MODEL" 256 8 \
  "$EXPANDED/pg55.txt" "$EXPANDED/pg16.txt"
```

## Small nach 4.096 Updates auf dem erweiterten Korpus

Seed 17 absolvierte 2.097.152 Zielübergänge.
NERVA setzte ab Update 512 fort. Der Transformer
trainierte ab Update 1 auf denselben Fenstern.
Beide verwenden denselben 4.096-Token-Tokenizer
und 256 Kontexttokens.

| Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| NERVA Small, Update 4.096 | 5,629258 | 5,693691 |
| Transformer, Update 4.096 | 5,744846 | 5,754632 |
| Bigramm | 6,021248 | 6,101106 |

NERVA liegt im Test auf beiden Büchern vor
beiden Referenzen. Sein niedrigster vollständiger
Validierungsverlust in diesem Lauf lag bei
Update 3.072 mit 5,801633. Bei Update 4.096
betrug er 5,801980. Die Tabelle berichtet den
vorab festgelegten Endpunkt.

Auf den 72 festen Prompts und Sampling-Saaten
erreichte der finale Export einen exakten
Erstworttreffer. Die wiederholten Zeichen-
Vierergruppen lagen bei 87 von 4.392.
Die Fortsetzungen enthalten verständliche
Satzteile, aber auch Wortformen wie
`undievarent` und grammatische Brüche.
Der Testverlust belegt daher noch keine
zuverlässig verständliche freie Generierung.

Die Messung verwendet den finalen Export
mit SHA-256
`988ad4f00e9a61c7e10fea79439d515a95d2a3c25fa8f529c93710f1042d47e5`.
Das Trainingsarchiv hat SHA-256
`7fcb8c0c9116c5b1b25ef57f26997edb08e7bced9e9f1ce40304056fde95cdfc`.
Die Wiederholungen mit Seed 37 und 91
verwenden dieselben Daten und Budgets.

[Generierte Fortsetzungen bei Update 4.096](text-pilot-gutenberg-expanded-small-update-4096-generation.tsv)

## Prompt-Nutzung bei gleichem Promptende

Für Small auf dem erweiterten Korpus wurden
identische Fortsetzungen sowohl nach dem eigenen
Präfix als auch nach einem fremden Präfix aus
demselben Testbuch bewertet. Die letzten zwei
Tokens der Präfixe stimmen jeweils überein.
Die Fenster sind innerhalb eines Falls disjunkt.
Die Prüfung verwendet dieselben 34 gerichteten
Vergleiche aus Buch 55 und 24 aus Buch 16 an
beiden Checkpoints.

| Update | Buch 55, 4 Ziele | Buch 55, 16 Ziele | Buch 16, 4 Ziele | Buch 16, 16 Ziele |
| --- | ---: | ---: | ---: | ---: |
| 512 | 0,002082 | 0,000520 | 0,005369 | 0,001342 |
| 4.096 | 0,008178 | 0,002045 | 0,011989 | 0,002997 |

Die Tabelle zeigt den mittleren Verlust mit
fremdem Präfix abzüglich des Verlusts mit
eigenem Präfix in Nats pro Token. Positive Werte
begünstigen das eigene Präfix. Bei 24 und 48
Präfixtokens ergeben sich dieselben Werte
auf sechs Nachkommastellen. Die kleinen
Unterschiede konzentrieren sich auf den
Beginn der Ziele und belegen keine Nutzung
des zusätzlichen Kontexts zwischen Token
24 und 48.

```sh
target/release/examples/train_text --score-context-swaps "$MODEL" \
  "$EXPANDED/pg55.txt" "$EXPANDED/pg16.txt"
```

[Einzelmessungen zum Kontexttausch](text-pilot-gutenberg-expanded-small-context-swaps.tsv)

## Small mit drei Seeds bei Update 1.024

Die drei exportierten Checkpoints verwenden
262.144 Trainingsübergänge bis Update 512 und
insgesamt 524.288 bis Update 1.024. Sie erhalten
denselben Korpus, Tokenizer und dieselben
Trainingsfenster. Die Modellgewichte beginnen
mit unabhängigen Saaten.

| Seed | Vollständige Validierung NERVA | Testbuch 55 NERVA | Testbuch 16 NERVA | Validierungsvorschau NERVA | Validierungsvorschau Transformer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 6,070075 | 5,982956 | 5,963256 | 6,069315 | 6,128299 |
| 37 | 6,057103 | 5,951221 | 5,955077 | 6,055688 | 6,155521 |
| 91 | 6,053213 | 5,948963 | 5,928598 | 6,051727 | 6,127837 |

Alle drei NERVA-Exporte liegen auf beiden
Testbüchern unter dem Bigramm-Verlust des
erweiterten Korpus von 6,021248 und 6,101106.
Auf der gemeinsamen Validierungsvorschau
liegt NERVA jeweils vor der passend
trainierten Transformer-Referenz. Die
Testverluste der Transformer werden bei
Update 4.096 verglichen. Dieser Zwischenstand
misst keine Qualität freier Fortsetzungen.

## Generierungsdurchsatz für drei Modellgrößen

Der Greedy-Benchmark erzeugt für 16 Prompts
mit je zwölf Eingangstokens je 32 neue Tokens.
Die Prompts stammen aus dem vollständigen
normalisierten Testbuch 55. Alle drei Modelle
verwenden denselben Tokenizer. Gemessen wurden
Small bei Update 4.096, Medium bei Update 512
und Large mit kleinerer Head-Lernrate bei
Update 128.

| Größe | CPU, eine Spur | CUDA, eine Spur | CPU, 16 Spuren | CUDA, 16 Spuren |
| --- | ---: | ---: | ---: | ---: |
| Small | 2.380,79 | 2.100,22 | 2.317,71 | 2.203,01 |
| Medium | 358,21 | 348,02 | 365,77 | 365,59 |
| Large | 84,84 | 83,19 | 87,14 | 86,96 |

Die Werte sind erzeugte Tokens pro Sekunde,
berechnet aus dem Median von fünf Durchläufen
je Backend und Spurzahl. Alle CPU- und
CUDA-Ausgaben waren tokenidentisch mit der
jeweiligen CPU-Referenz. Gemessen wurde auf
einem Ryzen 9 7900X und einer GeForce RTX 3060
unter gleichzeitiger Trainingslast. CUDA
brachte in dieser Messung keinen Durchsatzvorteil.
Die Zahlen umfassen die gesamte Generierung.
Sie messen weder GPU-Leerlaufbedingungen noch
den gesamten GPU-Speicherbedarf.

```sh
target/release/examples/train_text --profile-cuda-generate "$MODEL" "$PG55_FULL"
```

[Messwerte für eine, vier und 16 Spuren](text-pilot-gutenberg-scale-greedy-throughput.tsv)

## Weniger Vokabularprojektionen bei der Generierung

Die gepackte Generierung berechnet Scores erst,
wenn tatsächlich ein neuer Token gewählt wird.
Alle Prompt-Tokens durchlaufen weiterhin den
neuronalen Zustandsübergang. Die formale Zählung
ergibt für 16 Prompts mit je zwölf Tokens und
32 neuen Tokens je Prompt einen Rückgang von
689 bis 704 auf 512 Vokabularprojektionen.
[Lean-Beweis für reine Projektion und Greedy-Auswahl](https://github.com/SirGator/NERVA_Math/blob/38d76be/Token/Complexity/GenerationProjection.lean)

| Spuren | CPU vorher | CPU mit Änderung | CUDA vorher | CUDA mit Änderung |
| --- | ---: | ---: | ---: | ---: |
| 1 | 84,84 | 102,38 | 83,19 | 100,37 |
| 4 | 86,70 | 106,25 | 86,36 | 104,23 |
| 16 | 87,14 | 104,70 | 86,96 | 105,32 |

Die Werte sind erzeugte Tokens pro Sekunde für
denselben Large-Export und dieselben Prompts aus
Buch 55. Die Mediane stammen aus je fünf
Durchläufen unter paralleler Trainingslast.
In jedem Durchlauf stimmte die Ausgabe mit der
jeweiligen CPU-Referenz überein. Damit ergibt
sich unter der beobachteten Last für alle sechs
Konfigurationen ein Durchsatzgewinn von rund
20 bis 23 Prozent.

Auch die deklarative Stichprobengenerierung
berechnet keine Vokabular-Scores während der
vorgegebenen Prompt-Tokens und nach dem letzten
gezogenen Token. Beim Small-Export bei Update
4.096 stimmten die vollständigen Auswertungstabellen
vor und nach dieser separaten Änderung für alle
72 Fortsetzungen bytegenau überein.

## Drei Modellgrößen bei 131.072 Trainingsübergängen

Die Checkpoints wurden mit demselben BPE-Tokenizer
und denselben beiden Testbüchern ausgewertet.
Das Training verwendete in allen drei Läufen
den Korpus mit neun Trainingsbüchern und 256
Kontexttokens. Die Checkpoints entsprechen
demselben kumulierten Budget an Zielübergängen.

| Modell | Updates | Vollständige Validierung | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: | ---: | ---: |
| Small | 256 | 6,737445 | 6,630480 | 6,693544 |
| Medium | 256 | 7,242594 | 7,227465 | 7,191590 |
| Large | 512 | 7,207062 | 7,208433 | 7,162743 |

Die Verluste sind Nats pro Token. Small erzielt
bei diesem Budget auf beiden Büchern den besten
Verlust. Large liegt auf beiden Büchern leicht
vor Medium. Die größeren Modelle wurden mit
kleineren Head-Lernraten trainiert. Large
verwendet 256 Zielübergänge pro Update, Small
und Medium 512. Die Seed-17-Messung trennt
Modellgröße, Lernrate und Updatezahl deshalb
nicht kausal. Der nächste gemeinsame
Budgetpunkt liegt bei 262.144 Zielübergängen.

## Small nach 4.096 Updates mit drei Seeds

Die beiden Wiederholungen sind abgeschlossen.
Je Seed wurden 2.097.152 Trainingsübergänge
auf dem erweiterten Korpus verarbeitet.

| Seed | NERVA Buch 55 | Transformer Buch 55 | NERVA Buch 16 | Transformer Buch 16 |
| --- | ---: | ---: | ---: | ---: |
| 17 | 5,629258 | 5,744846 | 5,693691 | 5,754632 |
| 37 | 5,648434 | 5,715880 | 5,698098 | 5,743317 |
| 91 | 5,641602 | 5,696466 | 5,670222 | 5,744257 |

NERVA erreicht auf beiden Testbüchern und
bei allen drei Seeds geringere Verluste als
die parametergleiche Transformer-Referenz.
Auf der Validierungsvorschau lag der
Transformer bei Seed 91 am Endpunkt knapp vorn.
Die Bestätigung gilt für diese Datenaufteilung,
diese Modellgröße und dieses Trainingsbudget.

Die festen Prompts ergaben bei Seed 17 und 37
je einen exakten Erstworttreffer und bei Seed 91
keinen. Das sind zwei Treffer in 216
Fortsetzungen. Ein einziges erwartetes
Erstwort ist ein enger Test für generativen
Text. Zusammen mit den beobachteten Brüchen
in den Fortsetzungen zeigt die Auswertung,
dass der geringere Testverlust noch keine
zuverlässige freie Generierung belegt.

[Fortsetzungen für Seed 37 und 91](text-pilot-gutenberg-expanded-small-replication-generation.tsv)

## Medium nach 512 Updates auf dem erweiterten Korpus

Der CUDA-Lauf mit Seed 17 und 5.001.712
trainierbaren Koeffizienten erreichte 262.144
Trainingsübergänge und bestand die Prüfung des
neu geladenen Exports. Der Korpuswechsel
erhielt den bereits trainierten Tokenizer,
die Testdokumente, die Trainingsbudgetierung
und die NERVA-Lernraten.

| Korpus und Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| Neun Bücher, NERVA Medium | 6,653695 | 6,638318 |
| 26 Bücher, NERVA Medium | 6,551871 | 6,524676 |
| 26 Bücher, Transformer mit Lernrate 0,003 | 8,681957 | 8,064085 |
| 26 Bücher, Bigramm | 6,021248 | 6,101106 |

Der erweiterte Korpus senkt in diesem Seed den
Medium-Testverlust. Die Referenz mit Lernrate
0,003 bleibt deutlich dahinter. Ihre
Validierungsvorschau liegt nach dem Training bei
8,165774, vor dem Training bei 8,361244. Eine
zweite Referenz mit 0,0003 wurde bei unverändertem
Seed und Budget gestartet, um die konkurrierende
Architektur mit kalibrierter Lernrate zu vergleichen.

Bei 72 Fortsetzungen blieb die Zahl exakter
Erstworttreffer bei null. Die wiederholten
Zeichen-Vierergruppen stiegen gegenüber dem
kleineren Korpus von 65 auf 84. Der niedrigere
Testverlust belegt damit noch keine Verbesserung
der freien Generierung.

[Generierte Fortsetzungen von Medium auf dem erweiterten Korpus](text-pilot-gutenberg-expanded-medium-update-512-generation.tsv)

## Kalibrierte Medium-Referenz auf dem erweiterten Korpus

Der Transformer mit Lernrate 0,0003 wurde
über dieselben 262.144 Trainingsübergänge
trainiert wie NERVA Medium. Der gespeicherte
NERVA-Export wurde als Referenz für die
Testauswertung geladen.

| Modell | Testbuch 55 | Testbuch 16 |
| --- | ---: | ---: |
| NERVA Medium | 6,551871 | 6,524676 |
| Transformer, Lernrate 0,0003 | 6,680785 | 6,645605 |
| Bigramm | 6,021248 | 6,101106 |

Die kalibrierte Referenz schließt einen
großen Teil des Abstands zur Referenz mit
0,003. NERVA bleibt in Seed 17 auf beiden
Testbüchern knapp vorn. Die Bigramm-
Referenz erreicht weiterhin den niedrigsten
Verlust.

## Direkter Vergleich der Textausgabe

`--compare-prompts=PFAD` liest eine Promptzeile
pro Anfrage. Nach dem Transformer-Training
erzeugt der Trainer für jeden Prompt genau 64
Greedy-Tokens mit beiden Modellen. Er prüft
vor dem Training, dass Prompt und Fortsetzung
in das gemeinsame Auswertungsfenster passen.
Ein Start mit `--reference-from` verwendet
das gespeicherte NERVA-Modell und trainiert
ausschließlich die Transformer-Referenz.
Mit `--vocab-size` übernimmt der Referenzlauf
den archivierten Tokenizer und prüft die angegebene
Vokabulargröße. Ein ausdrücklich angegebener
Tokenizer muss mit dem archivierten übereinstimmen.

Der erste Vergleich verwendet den finalen
Small-Export bei Update 4.096, Seed 17,
den erweiterten Korpus und dieselben 24
zurückgehaltenen Prompts wie die
Stichprobenauswertung. Beide Modelle
erhalten dieselben Tokenfolgen. Der
Lauf erzeugt eine Ausgabezeile pro
Prompt mit beiden Fortsetzungen.

Der Bericht prüft die vollständige Ausgabe gegen die
24 festgelegten Prompts aus den beiden Testbüchern
und speichert beide Texte je Prompt.

```sh
python3 -B docs/benchmarks/tools/prose_paired_greedy.py \
  "$CORPUS" docs/benchmarks "$RUN/run.log" "$RUN/paired-greedy.tsv"
```

Die Kennzahlen zur Wiederholung und zum Wortschatz
verwenden je 64 Zeichen, da 64 BPE-Tokens je nach
Modell unterschiedlich lange Texte ergeben.
Erstworttreffer und Wiederholungsraten beschreiben
Teilmerkmale der Ausgabe. Verständlichkeit und
Zusammenhang erfordern eine Bewertung der Texte.

## Verblindete Bewertung von Verständlichkeit und Zusammenhang

Der Bewertungsbogen mischt die Reihenfolge der Fälle und
verteilt beide Modelle gleichmäßig auf die Seiten A und B
(bei einer ungeraden Fallzahl mit höchstens einem Fall
Unterschied). Er enthält den Prompt und beide vollständigen
Fortsetzungen. Bewerte jede Seite separat mit 0, 1 oder 2
Punkten je Merkmal.

| Punkte | Verständlichkeit | Zusammenhang |
| --- | --- | --- |
| 0 | Kein überwiegend verständlicher Textabschnitt | Kein erkennbarer Anschluss an den Prompt oder Zerfall in unverbundene Fragmente |
| 1 | Einzelne verständliche Sätze oder Teilsätze mit erheblichen Störungen | Erkennbarer Anschluss, gefolgt von deutlichen Brüchen, Schleifen oder Themenwechseln |
| 2 | Der größte Teil ist ohne Rekonstruktion verständlich | Die Fortsetzung knüpft an den Prompt an und hält einen nachvollziehbaren Zusammenhang aufrecht |

Ein durch das feste Generierungslimit abgeschnittenes letztes
Wort zählt für sich allein bei keinem Merkmal als Fehler.
Bewertende erhalten den Bogen ohne die Quelldatei mit den
Modellnamen. Bei mehreren Bewertenden wird je Person eine
Kopie desselben Bogens ausgewertet.

```sh
python3 -B docs/benchmarks/tools/prose_blind_review.py \
  "$RUN/paired-greedy.tsv" "$RUN/blind-review.tsv" --seed 17
# Bewerteten Bogen mit unverändertem Seed auflösen.
python3 -B docs/benchmarks/tools/prose_blind_review.py \
  "$RUN/paired-greedy.tsv" "$RUN/blind-review.tsv" --seed 17 --score
```

Der Bericht gibt Mittelwerte und die Zahl der fallweisen
Vorteile und Gleichstände je Merkmal aus. Er prüft sämtliche
Fälle und Texte gegen die ursprüngliche Zuordnung.

## CPU-Latenz der Greedy-Referenz

Der Decoder berechnet pro erzeugtem Token nur die
letzte Attention-Abfrage und den Ausgabekopf für
diese Position. Schlüssel und Werte stammen weiterhin
aus dem gesamten rollierenden Kontext. Die Abfrage
verwendet dessen letzte RoPE-Position.

Eine lokale CPU-Messung mit Small-Form (Breite 104,
Feedforward-Breite 457, Vokabular 4.096) erzeugte mit
Seed 17 jeweils 64 Tokens aus einem 192-Token-Prompt.
Prompt-Token `i` war `(193 * i + 5) % 4096`, das
Kontextlimit lag bei 256. Der Median aus drei
gepaarten Messungen sank von 4,134 auf 0,173 Sekunden.
Alle Fortsetzungen waren tokenidentisch. Ein separater
CLI-Vergleich mit zwei Trainingsupdates ergab
byteidentische Checkpoints für beide Modelle sowie
identische Verluste und Fortsetzungen. Die gemessene
Beschleunigung gilt für die Greedy-Generierung der
CPU-Referenz mit dieser Modellform.

## Gepaarte Small-Fortsetzungen auf dem erweiterten Korpus

Beide Modelle nutzten Seed 17, ein Vokabular von 4.096
BPE-Tokens und je 4.096 Updates mit 512 Trainingszielen.
NERVA hat 994.464 und der Transformer 994.384 Parameter.
Die Fortsetzungen folgen auf dieselben 24 vorab
festgelegten Prompts aus den beiden Testbüchern.

| Modell | Testbuch 55 | Testbuch 16 | Exakte Erstwörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Small | 5,62926 | 5,69369 | 1 / 24 | 121 / 1.464 |
| Transformer | 5,74485 | 5,75463 | 1 / 24 | 335 / 1.464 |
| Bigramm | 6,02125 | 6,10111 | – | – |

Die Verluste sind Nats pro Token. Die Wiederholungszahlen
beziehen sich auf die ersten 64 Zeichen jeder Fortsetzung.
NERVA wiederholt in dieser Probe weniger Zeichenfolgen.
In beiden Modellen treten auffällige Wiederholungen und
inhaltliche Brüche auf. Die anschließende Bewertung
der Verständlichkeit und des Zusammenhangs ist unten
dokumentiert.
[Alle 48 Fortsetzungen und Kennzahlen](text-pilot-gutenberg-expanded-small-update-4096-paired-greedy.tsv)

## CPU-Projektionen beim Referenztraining

Vorwärts- und Rückwärtsrechnung verwenden Blöcke von
32 Ausgabekanälen, damit mehrere Eingabezeilen dieselben
Gewichte und Gewichtsgradienten im Cache wiederverwenden.
Die Summationsreihenfolge je Ausgabewert sowie je
Eingabe- und Gewichtsgradient bleibt erhalten.

Die lokale Messung auf einem Ryzen 9 7900X verwendet
die drei Referenzformen, Vokabular 4.096, Seed 17 und
eine Sequenz mit 256 Zielübergängen pro Update. Für
Update `u` ab null lautet Token `i` im Messbatch
`(193 * i + 5 + u) % 4096`.

| CPU-Referenz | Median vorher | Median mit Blöcken |
| --- | ---: | ---: |
| Small | 0,107 s | 0,110 s |
| Medium | 0,754 s | 0,687 s |
| Large | 4,771 s | 3,301 s |

Je Modell wurden drei gepaarte Updates gemessen. In
jedem Vergleich waren Trainingsverlust, resultierende
Parameter und beide AdamW-Momentvektoren exakt gleich.
Der größte Zeitgewinn zeigte sich bei Large. Die kleine
Messreihe bezieht sich auf synthetische Batches und
liefert keine Laufzeitmessung der vollständigen Korpusläufe.

## Modellgestützte Bewertung der Small-Fortsetzungen

Ein Codex-Durchgang bewertete die 24 gepaarten
Fortsetzungen mit dem A/B-Bogen und der festgelegten
Skala von 0 bis 2. Die Seitenzuordnung wurde erst
nach Erfassung der Bewertungen aufgelöst. Einzelne
Ausgaben waren aus der vorangegangenen Arbeit bekannt.
Die Bewertungen sind eine qualitative Stichprobe
durch eine einzige Instanz. Ein unabhängiger
menschlicher Vergleich steht aus.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,375 | 0,333 | 6 | 5 | 13 |
| Zusammenhang | 0,292 | 0,125 | 6 | 2 | 16 |

Die stärkste Bewertung von 2 wurde in keinem Fall
vergeben. Bei beiden Modellen führten Wiederholungen,
Wortentstellungen und Brüche zu niedrigen Bewertungen.
Einige Fortsetzungen knüpften kurz an den Prompt an,
bevor sie in wiederholte Fragmente übergingen.
[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-small-update-4096-review.tsv)

## Textvergleich aus vorhandenen Checkpoints

Mit `--reference-from=MODEL` und
`--transformer-resume-from=CHECKPOINT` lassen sich beide
Modelle direkt auswerten. Gib dazu als Updateziel genau
den gespeicherten Transformer-Schritt an. Beide Modelle
bleiben auf ihrem gespeicherten Gewichtestand. Dokumente,
Tokenizer, Fenstergröße, Batch und Lernrate müssen dem
Referenzlauf entsprechen. Eine kleinere Updatezahl als
im Checkpoint wird abgelehnt.

Ein CLI-Test lud die beiden Modelle nach zwei Updates
und wiederholte die Auswertung bei demselben Ziel.
Verluste, Greedy-Fortsetzungen und das erneut ausgegebene
Transformer-Archiv stimmten exakt überein. Das Log wies
null Zeit für Referenzupdates aus. Beim separaten
Referenztraining zeigt das Log nun das erste Update,
danach jeden 128. Schritt und das letzte Update an.

Für den Medium-Textvergleich wird das exportierte
NERVA-Modell bei Update 512 verwendet. Die kalibrierte
Transformer-Referenz wird für denselben Seed und
dieselben 24 Prompts erneut trainiert, da der
ursprüngliche Lauf nur das Vergleichslog gespeichert hat.
Der neue Lauf speichert auch das Transformer-Archiv.

## Wirksame Historie an festen Fenstergrenzen

`--score-window-boundaries` akzeptiert mit
`--histories=0,1,4,8,16,32,64,256,512,1024,2048`
mehrere Längen für die Vorgeschichte. Alle Varianten
bewerten dieselben acht Übergänge an jeder ausgewählten
256er-Grenze. Die erste gemeinsame Grenze liegt bei
2.048 Tokens. Die kürzeste Variante enthält das letzte
Eingabetoken vor den acht Zielen. Die übrigen Varianten
verarbeiten davor zusätzlich die angegebene Historie.
Alle Sitzungen beginnen mit zurückgesetztem Zustand.

Bei den Small-Exporten aus Update 4.096 und 7.168 ergibt
das je 64 Ziele pro Buch und Modell. Der Verlust bei
Historie 16 stimmt auf die neun ausgegebenen
Nachkommastellen mit allen getesteten Historien bis
2.048 überein. Bereits ein zusätzliches Token senkte
den Verlust in drei der vier Buch-Modell-Kombinationen
stärker als um 0,04 Nats pro Token. Auf Buch 16 bei
Update 4.096 schnitt ein zusätzliches Token sogar
etwas besser ab als die längeren Varianten.

Der Backbone konnte den Zustand hier über lange
Vorgeschichten führen. Ein zusätzlicher Nutzen älterer
Tokens zeigte sich an diesen Zielpositionen nur innerhalb
der ersten 16 Schritte. Die Messung gilt für den
jeweiligen Backbone-Readout und die ausgewählten
Testpositionen.
[Alle Historien, Verluste und Modellprüfsummen](text-pilot-gutenberg-expanded-small-horizon.tsv)

## Medium-Replikation mit Seeds 37 und 91

Die Seed-Reihe von Small wird für Medium mit den Seeds
37 und 91 ergänzt. Pro Seed werden NERVA und die
kalibrierte Transformer-Referenz von der jeweiligen
Initialisierung aus über 512 Updates trainiert. Beide
sehen 262.144 Trainingsübergänge in derselben Folge
von Fenstern aus den 26 Trainingsbüchern. Tokenizer,
Kontextlänge 256, Testsplits und die 24 Testprompts
entsprechen dem Lauf mit Seed 17. Die NERVA-Head-
Lernrate beträgt 0,002, die Transformer-Lernrate 0,0003.
NERVA trainiert per CUDA, der Transformer per CPU.
Beide Checkpoints werden für spätere Auswertungen
gespeichert. Die zwei Wiederholungen laufen nacheinander.

## Abgeschlossener Large-Vergleich bei Update 1.024

NERVA Large mit 20.002.992 trainierbaren Koeffizienten
und die Transformer-Referenz mit 20.002.816
Parametern erreichten je 262.144 Trainingsübergänge
auf dem Neun-Bücher-Korpus. Beide nutzten Seed 17,
den 4.096-Token-Tokenizer, eine Sequenz pro Update
und 256 Kontexttokens. Der NERVA-Lauf setzte den
Checkpoint aus Update 128 fort. Die Referenz
verwendete eine Lernrate von 0,0003.

| Modell | Buch 55, 3.961 Ziele | Buch 16, 4.096 Ziele |
| --- | ---: | ---: |
| NERVA Large | 6,878736 | 6,856978 |
| Transformer | 6,479358 | 6,491449 |
| Bigramm | 6,797657 | 6,840410 |

Die Verluste sind Nats pro Token. Der Transformer
liegt auf beiden Büchern vorn. NERVA verbessert sich
gegenüber seinem Checkpoint bei Update 128 von
7,789307 und 7,701613, bleibt aber auf beiden Büchern
über der Bigramm-Referenz. Der vollständige
Validierungsverlust von NERVA sinkt von 7,687939
auf 6,911139. Dieser Vergleich betrifft einen Seed
auf dem Neun-Bücher-Korpus. Der Large-Durchlauf auf
dem erweiterten Korpus läuft getrennt.

Der Endexport und das Trainingsarchiv stimmen
bytegenau mit dem Validierungscheckpoint aus
Update 1.024 überein. Das Modellarchiv umfasst
95.027.558 Bytes und hat SHA-256
`cef4fbb0cfc41473d2cfb107d796c26c012203099821287de60034d7292d07a2`.
Das Trainingsarchiv umfasst 295.057.580 Bytes und
hat SHA-256
`3d68c461da56915c08710c81620929d02e77284c444598a4dce6f29baa6de7f5`.

## Gepaarte Medium-Fortsetzungen auf dem erweiterten Korpus

Der abgeschlossene Vergleich verwendet Seed 17, die
kalibrierte Transformer-Lernrate von 0,0003 und
262.144 Trainingsübergänge pro Modell. Die
Testverluste der wiederholten Transformer-Referenz
stimmen mit dem ursprünglichen Lauf überein.

| Modell | Testbuch 55 | Testbuch 16 | Exakte Erstwörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Medium | 6,551871 | 6,524676 | 1 / 24 | 39 / 1.464 |
| Transformer | 6,680785 | 6,645605 | 0 / 24 | 979 / 1.464 |
| Bigramm | 6,021248 | 6,101106 | – | – |

Beide generativen Modelle lieferten 64 Greedy-Tokens
pro Prompt. Die Wiederholungszahlen verwenden dieselben
ersten 64 Zeichen. In diesem Lauf wiederholte der
Transformer häufig sehr kurze Muster. NERVA wiederholte
weniger, enthielt jedoch Wortentstellungen und
Satzbrüche. Die Zahlen betreffen diesen Seed und diese
Decoding-Einstellung. Die Referenz ist als
Trainingsarchiv mit SHA-256
`95bacb662cb6bad8b4541df0e6081484125733651390031399c2241a0bae4165`
gespeichert.
[Alle 48 Medium-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-512-paired-greedy.tsv)

## CUDA-Auswertung eines gespeicherten Large-Modells

`--evaluate-characters` kann mit einem für CUDA gebauten
Trainer direkt aus dem Export auf der GPU auswerten.
Ohne Geräteoption bleibt die CPU der Standard.

```sh
target/release/examples/train_text --evaluate-characters "$LARGE_MODEL" \
  --context=256 --cuda-device=0 "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" "$CORPUS/pg16.txt"
```

Auf einem Ausschnitt aus dem gehaltenen Testbuch 55
bewerteten beide Backends dieselben 260 Zielübergänge
und 997 Zeichen. Der Verlust betrug 6,750265650 Nats
pro Token auf der CPU und 6,750265657 mit CUDA.

## Large-Textstichprobe bei Update 1.024

Die 24 Testprompts wurden wie in der früheren
Large-Probe mit den drei Sampling-Seeds 73, 149
und 223 ausgewertet. Für jeden Prompt, Seed und
Zieloffset stimmt die Zuordnung mit der früheren
Messung überein. Verglichen werden die ersten
64 Zeichen von 72 Fortsetzungen je Checkpoint.

| NERVA Large, Head-Lernrate 0,0002 | Exakte Erstwörter | Bekannte vollständige Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: |
| Update 128 | 0 / 72 | 445 / 698 | 80 / 4.392 |
| Update 1.024 | 1 / 72 | 525 / 711 | 76 / 4.392 |

Bekannte Wörter sind im Trainingskorpus belegt.
Der spätere Export verwendet in dieser Stichprobe
mehr davon. Einzelne Fortsetzungen enthalten weiterhin
starke Wortentstellungen und syntaktische Brüche.
Die Stichprobe ist ein Vergleich zwischen
NERVA-Checkpoints. Für die kalibrierte Transformer-
Referenz auf diesem Korpus liegen Testverluste vor.

Die vollständige Auswertung des Large-Exports auf
Validierung und beiden Testbüchern bestätigte für
CPU und CUDA dieselben 4.217, 3.961 und 4.096
Vorhersagen. Die größte Abweichung im Verlust
betrug 0,000000119 Nats pro Token.
[Alle 72 Large-Fortsetzungen bei Update 1.024](text-pilot-gutenberg-large-update-1024-generation.tsv)

Mit `--transformer-checkpoint-every=N` speichert der
Trainer zusätzlich Zwischenstände. Bei
`--transformer-checkpoint=reference.nt --transformer-checkpoint-every=128`
heißt der erste Zwischenstand
`reference.nt.update-128`. Der Endstand bleibt
`reference.nt`. Bereits veröffentlichte Dateien
bleiben erhalten. Für einen Neustart wird der
gewünschte Zwischenstand mit
`--transformer-resume-from` geladen. Soll das
NERVA-Training ebenfalls fortgesetzt werden,
lade zusätzlich dessen Trainingscheckpoint mit
`--resume-from`. Die Zeitmessung des Trainings
erfasst die Updates ohne die Speicherzeit.

Im CLI-Test führte die Wiederaufnahme bei Update 2
zum selben finalen Transformer-Archiv wie ein
durchgehender Lauf mit vier Updates. Die automatische
Speicherung am Trainingsende und die Ablehnung eines
Intervalls ohne Zielpfad wurden ebenfalls geprüft.

## Modellgestützte Bewertung der Medium-Fortsetzungen

Ein Codex-Durchgang bewertete die 24 Medium-Paare
mit demselben A/B-Verfahren und derselben Skala von
0 bis 2 wie Small. Die Modellzuordnung wurde erst
nach Erfassung der Bewertung aufgelöst. Einzelne
Ausgaben waren aus der vorangegangenen Arbeit bekannt.
Ein unabhängiger menschlicher Vergleich steht aus.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,958 | 0,042 | 22 | 0 | 2 |
| Zusammenhang | 0,292 | 0,000 | 7 | 0 | 17 |

NERVA erzeugte häufiger verständliche Teilsätze,
wiederholte aber über verschiedene Prompts hinweg
dieselbe Satzformel. Die Transformer-Ausgaben
verfielen in dieser Greedy-Stichprobe häufig in
Wort- oder Zeichenfolgen aus wenigen wiederholten
Tokens. Die höchste Bewertung von 2 wurde für kein
Merkmal vergeben. Die Beurteilung gilt für Seed 17
und diese Decoding-Einstellung. Die beiden
Medium-Replikationen laufen weiterhin.
[Ausgefüllter Medium-Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-512-review.tsv)

## Gepaarte Stichprobe mit probabilistischem Decoding

`--compare-sample-seed=N` schaltet den direkten
Promptvergleich von Greedy auf Sampling um. Beide
Modelle verwenden denselben Sampler mit Temperatur
0,8, vollständigem Vokabular (`top_p=1`) und ohne
Wiederholungsstrafe. Je Prompt beginnen beide
Zufallsströme mit demselben Seed. Der verwendete
Prompt-Seed ist der Basis-Seed plus nullbasierter
Promptindex. Greedy bleibt der Standard.

Der neue Medium-Vergleich lädt den unveränderten
NERVA-Export und das gespeicherte Transformer-
Trainingsarchiv bei Update 512. Mit den Basis-Seeds
73, 149 und 223 erzeugt er auf den vorhandenen 24
Prompts je 64 Tokens pro Modell und Seed. Die
Messung prüft, wie sich die im Greedy-Vergleich
beobachteten Wiederholungen bei anderem Decoding
verändern.

Der Bericht verarbeitet mehrere Sampling-Logs zusammen.
Er verlangt eine vollständige Ausgabe für alle 24
Prompts je Seed und einheitliche Temperatur- und
Top-p-Werte. Jeder exportierte Datensatz enthält
Seed, Modell und Prompt.

```sh
python3 -B docs/benchmarks/tools/prose_paired_greedy.py \
  "$CORPUS" docs/benchmarks "$RUN/sampling-73.log" "$RUN/paired-sampling.tsv" \
  --sample-log "$RUN/sampling-149.log" --sample-log "$RUN/sampling-223.log"
```

Der erste vollständige Sampling-Durchlauf mit Basis-Seed
73 lag bei 23 wiederholten Zeichen-Vierergruppen für
NERVA und 35 für den Transformer (je 1.464 Gruppen).
Im Greedy-Lauf waren es 39 beziehungsweise 979.
Keines der beiden Modelle traf in diesem Sampling-
Durchlauf ein vorgegebenes Erstwort. Damit hängt der
starke Wiederholungsunterschied der Greedy-Probe
zumindest in diesem Durchlauf wesentlich vom Decoding
ab. Die Auswertung aller drei Seeds steht unten.

## Gepaarte Trainingsfenster mit Zustandsreset oder Zustandsübernahme

`--reset-training-every=256` zerlegt bereits gezogene
Trainingsabschnitte in getrennte Sitzungen. Ein
Abschnitt mit 1.024 Zielübergängen ergibt vier
Sitzungen. Das letzte Eingabetoken vor einer Grenze
wird für die erste Vorhersage im folgenden Abschnitt
bereitgestellt. Jeder Zielübergang wird genau einmal
gewertet. Mit `--bptt-window=256` bleiben dieselben
Trainingsabschnitte zusammenhängend. Der Zustand fließt
dann über die Grenze weiter, der Gradient endet dort.

Der gepaarte CPU-Lauf setzt denselben Small-Checkpoint
aus Update 8.192 mit demselben Tokenizer, denselben
26 Trainingsbüchern und demselben Samplingstrom fort.
Beide Arme verarbeiten zwei dokumentinterne Abschnitte
mit je 1.024 Zielübergängen pro Update bis Update 8.320.
Das sind 262.144 zusätzliche Zielübergänge pro Arm.
Nach dem Training vergleicht dieselbe Grenzprobe auf
den beiden Testbüchern mehrere Historien bis 2.048
Tokens. Der Vergleich untersucht Zustandsübernahme
an den internen Grenzen dieser Trainingsabschnitte.

Im CLI-Kontrolltest ergab ein Resetintervall in voller
Abschnittslänge ein byteidentisches Archiv zum
Training ohne interne Grenzen. Bei kürzerem Intervall
bewerteten beide Betriebsarten das gleiche Budget
und erzeugten unterschiedliche Trainingsstände.

## Medium-Sampling auf drei Seeds

Die drei Auswertungen verwendeten dieselben
Medium-Archive aus Update 512. Die Validierungs-
und Testverluste stimmten über alle Durchläufe
überein. Je Modell und Seed wurden alle 24
Testprompts mit 64 erzeugten Tokens ausgewertet.

| Sampling-Seed | NERVA, wiederholte Vierergruppen | Transformer, wiederholte Vierergruppen |
| --- | ---: | ---: |
| 73 | 23 / 1.464 | 35 / 1.464 |
| 149 | 21 / 1.464 | 26 / 1.464 |
| 223 | 14 / 1.464 | 40 / 1.464 |
| Gesamt | 58 / 4.392 | 101 / 4.392 |

Die Wiederholungsrate sank gegenüber Greedy bei
NERVA von 2,66 auf 1,32 Prozent und beim
Transformer von 66,87 auf 2,30 Prozent.
Damit bleibt NERVA in allen drei Samplingläufen
bei dieser Metrik vorn, während der Abstand zum
Transformer stark schrumpft. Beide Modelle
erreichten null von 72 erwarteten Erstwörtern
und erzeugten weiterhin entstellte Wörter und
Satzbrüche. Eine Bewertung der Verständlichkeit
und des Zusammenhangs dieser Sampling-Ausgaben
steht aus.
[Alle 144 Fortsetzungen mit Sampling-Metadaten](text-pilot-gutenberg-expanded-medium-update-512-paired-sampling.tsv)

## Ergebnis der gepaarten Small-Zustandsprobe

Beide Arme erreichten Update 8.320 und bewerteten
dieselben 3.961 beziehungsweise 4.096 Testziele.

| Trainingszustand an 256er-Grenzen | Validierung | Buch 55 | Buch 16 |
| --- | ---: | ---: | ---: |
| Erhalten | 5,556549 | 5,434395 | 5,506983 |
| Zurückgesetzt | 5,556467 | 5,434315 | 5,506953 |

Die Unterschiede liegen in allen Fällen unter
0,0001 Nats pro Token. In der Grenzprobe blieben
die Verluste beider Arme bei Historien von 16 bis
2.048 Tokens bis zur ausgegebenen Genauigkeit
gleich. Das Nachtraining mit fortgeführtem
Zustand verlängerte die wirksame Vorgeschichte
in dieser Messung nicht.
[Grenzauswertung und Modellprüfsummen](text-pilot-gutenberg-expanded-small-state-control.tsv)

## Gedächtnis-Readouts auf dem trainierten Small-Backbone

Die bestehenden `--fit-memory`, `--fit-attention`
und `--fit-associative` akzeptieren jetzt
`--train-context`, `--predictions-per-update` und
`--eval-context`. Damit kann das Readout-Nachtraining
mit dem 256er-Fenster der Größenreihe arbeiten.

Die Folgeprobe verwendet denselben Small-Checkpoint
aus dem Reset-Arm bei Update 8.320. Verglichen
werden Nachtraining mit Mischanteil null,
Mehrskalen-Gedächtnis mit Mischanteil 0,15 und
kausale Fenster-Attention mit Mischanteil 0,15.
Die Arme teilen Seed, Korpus, Warm-Präfix,
Vorhersagebudget und Ausgangsgewichte. Jeder Arm
trainiert 128 Updates mit je zwei Abschnitten zu
256 Zielübergängen. Den Zielübergängen gehen im
Training jeweils 256 Kontexttokens voraus. Der
langsame Gedächtniskanal startet bei Retention
0,99 mit Obergrenze 0,999. Die Attention sieht
höchstens 256 Merkmalsvektoren.

Zur Auswertung werden jedes Archiv mit seinem
Readout und derselbe trainierte Backbone mit
abgeschaltetem Readout geprüft. Die Grenzprobe
hält die Testziele bei Historien bis 2.048 Tokens
fest. Diese Läufe verwenden denselben NERVA-Kern
und bleiben von der laufenden Größenreihe
getrennt.

## Ergebnis der Small-Readout-Folgeprobe

Alle drei Läufe schlossen die 128 zusätzlichen
Updates ab. Die Prüfungen der geladenen Exporte
ergaben dieselben Testwerte wie vor dem Export.

| Small-Variante | Validierung | Buch 55 | Buch 16 |
| --- | ---: | ---: | ---: |
| Ausgangscheckpoint bei Update 8.320 | 5,556467 | 5,434315 | 5,506953 |
| Nachtraining mit Mischanteil null | 5,635927 | 5,507658 | 5,594245 |
| Nachtraining mit Mehrskalen-Gedächtnis | 5,627297 | 5,496892 | 5,585461 |
| Nachtraining mit Fenster-Attention | 5,625089 | 5,492861 | 5,582486 |

Gegenüber der Nullmix-Kontrolle verbesserten
beide Readouts die beiden Testverluste. Der
Ausgangscheckpoint erreichte weiterhin in allen
drei Spalten den geringsten Verlust. Die langsame
Retention des Mehrskalen-Gedächtnisses sank von
0,99 auf 0,97226226.

In der gepaarten Grenzprobe senkte Attention den
Verlust bei Erweiterung der Historie von 16 auf
256 Tokens um 0,00916 und 0,01279 Nats pro
Token. Mehrskalen-Gedächtnis senkte ihn um 0,00067
und 0,00114. Bis 2.048 Tokens änderten sich die
Werte gegenüber 256 Tokens um höchstens
0,000012. Die Auswertung derselben drei Archive
mit abgeschaltetem Readout ergab ab 16 Tokens
bis 2.048 unveränderte Verluste je Modell und
Testbuch. Damit war weiter zurückliegender
Kontext innerhalb des 256er-Fensters in den
Speicherarmen messbar. Das gemeinsame Nachtraining
lieferte keinen besseren Endcheckpoint als den
vorhandenen Small-Export.
[Verluste, Grenzwerte und Modellprüfsummen](text-pilot-gutenberg-expanded-small-readouts-8320.tsv)

## Nachtraining mit eingefrorenem Backbone

Für das Mehrskalen-Gedächtnis und den assoziativen
Speicher aktiviert `--freeze-backbone` das
Nachtraining der Vokabularprojektion und der
Retentionen. Ein Warm-Präfix speist dabei weiterhin
den Speicherzustand. Seine Zielübergänge gehen
nicht in den Verlust ein. Embeddings,
Backbone-Gewichte und Topologie bleiben fest.

Die Folgeprobe reproduziert Startcheckpoint,
Trainingskorpus, Fensterlänge, Warm-Präfix,
Trainingsbudget und Testauswertung der
vorherigen Readout-Probe. Sie vergleicht eine
Nullmix-Kontrolle mit dem Mehrskalen-Gedächtnis
und dem projizierten assoziativen Speicher.
Damit lässt sich prüfen, ob sich die Verluste
durch Nachtraining des Readouts verbessern,
wenn der trainierte Backbone erhalten bleibt.

## Ergebnis mit eingefrorenem Small-Backbone

Alle drei Readout-Arme schlossen 128 Updates mit
demselben Vorhersagebudget ab. Die Prüfung nach
erneutem Laden der Exporte bestätigte die
Auswertung jedes Arms.

| Readout-Nachtraining | Validierung | Buch 55 | Buch 16 |
| --- | ---: | ---: | ---: |
| Ausgangscheckpoint bei Update 8.320 | 5,556467 | 5,434315 | 5,506953 |
| Fester Backbone, Mischanteil null | 5,581489 | 5,454235 | 5,529481 |
| Fester Backbone, Mehrskalen-Gedächtnis | 5,562018 | 5,442559 | 5,508611 |
| Fester Backbone, projizierter assoziativer Speicher | 5,565320 | 5,442582 | 5,512686 |

Beide Speicherarme verbesserten den Testverlust
gegenüber der Nullmix-Kontrolle. Mehrskalen-
Gedächtnis blieb auf Buch 16 rund 0,00166 Nats
pro Token hinter dem Ausgangscheckpoint. Der
Ausgangscheckpoint erzielte wieder auf allen drei
Dokumenten den niedrigsten Verlust. Die
Verluste beim Nachtraining des Mehrskalen-
Gedächtnisses lagen mit festem Backbone näher
am Ausgangscheckpoint als mit gemeinsam
trainiertem Backbone.

Die Grenzprobe ergab bei beiden Speicherarmen
einen kleinen Verlustvorteil bei 256 gegenüber
16 Historientokens. Bei 2.048 Tokens änderten
sich die Werte der beiden Speicherarme
gegenüber 256 um höchstens 0,000000059 Nats
pro Token. Die Auswertung mit abgeschaltetem
Readout ergab ab 16 Tokens dieselben Verluste
bis 2.048.
[Verluste, Grenzwerte und Modellprüfsummen](text-pilot-gutenberg-expanded-small-frozen-readouts-8320.tsv)

## Vergleichbare Inferenzmessung auf den drei Exporten

`--profile-cuda-generate MODEL TEST --sliding-prompts`
wählt aus den überlappenden 12-Token-Fenstern
16 verschiedene Prompts mit demselben ersten
Token. Die Protokollausgabe enthält für jeden
Prompt sowohl seine Token-IDs als auch den
decodierten Text. So lässt sich zwischen
verschiedenen Modellarchiven prüfen, dass
dieselben Eingaben verwendet wurden.

Die Messung verwendet die Exporte aus Small bei
Update 4.096, Medium bei Update 512 und Large
bei Update 1.024. Sie misst mit einer, vier
und 16 Spuren jeweils 512 neu erzeugte
Greedy-Tokens auf CPU und CUDA. Die fünf
Messläufe je Konfiguration vergleichen die
Tokenfolgen mit einer seriellen CPU-Referenz.
Während des Profilprozesses erfasst die
Messung dessen GPU-Speicherbelegung einmal
pro Sekunde. Der größte erfasste Wert ist
eine Stichprobe der Prozessbelegung.

## Gemessene Inferenzkosten von Small, Medium und Large

Alle drei Archive verarbeiteten dieselben 16
Prompttexte und Token-IDs. In allen CPU- und
CUDA-Messungen mit einer, vier und 16 Spuren
stimmten die erzeugten Tokens exakt mit der
jeweiligen seriellen CPU-Referenz überein.

| Modell, 16 Spuren | CPU-Tokens/s | CUDA-Tokens/s | CPU-Median für den Batch | CUDA-Median für den Batch |
| --- | ---: | ---: | ---: | ---: |
| Small | 2.648,10 | 2.530,08 | 193,346 ms | 202,365 ms |
| Medium | 436,77 | 453,86 | 1.172,247 ms | 1.128,112 ms |
| Large | 105,92 | 105,80 | 4.833,763 ms | 4.839,122 ms |

Die Tabelle zeigt jeweils den Median aus fünf
Durchläufen mit 512 erzeugten Tokens pro Batch.
Gemessen wurde auf einem Ryzen 9 7900X und einer
RTX 3060 unter paralleler Trainingslast. Der
größte im Sekundentakt beobachtete Wert der
GPU-Prozessbelegung betrug bei jeder Größe
138 MiB. Dieser Wert beschreibt die Abtastung
des Gesamtprozesses während des gepaarten
Profils. Kurzlebige Speicherbelegung zwischen
zwei Abtastungen bleibt offen. Der geringe
Unterschied der End-to-End-Zeiten motiviert
eine getrennte Messung der Backbone-Schritte
und der Vokabularprojektion.
[Alle Spurzahlen, Laufzeiten und Modellprüfsummen](text-pilot-gutenberg-three-scale-inference.tsv)

Die optionale Profilansicht `--component-times`
zeichnet zusätzlich die Zeitanteile für gepackte
Backbone-Wellen einschließlich Eingabe- und
Merkmalsaufbereitung sowie für die
Vokabularprojektion auf dem Host auf. Jede
Profilkonfiguration prüft, dass exakt eine
Vokabularprojektion pro erzeugtem Token
anfällt. Die Komponentenmessung läuft
getrennt vom unveränderten Durchsatzprofil.

## Parallele Vokabularprojektion für Large

Die gepackte Greedy-Generierung verarbeitet die
aktiven Spuren gemeinsam. Pro Spur bleibt die
Reihenfolge der Skalarprodukte und die
Gleichstandsregel erhalten. Für große FP32-
Ausgabeköpfe und mindestens vier aktive Spuren
verteilt der CPU-Teil die Projektion auf bis zu
vier Worker. Die Änderung gilt auch bei
CUDA-Backbone-Ausführung, da die Ausgabeprojektion
im profilierten Pfad auf dem Host liegt.

| Large, 16 Spuren | Gesamt vorher | Gesamt parallel | Vokabularprojektion vorher | Vokabularprojektion parallel |
| --- | ---: | ---: | ---: | ---: |
| CPU-Backbone | 4.884 ms | 2.746 ms | 3.139 ms | 843 ms |
| CUDA-Backbone | 5.023 ms | 2.716 ms | 3.182 ms | 854 ms |

Beide Messreihen verwendeten identische 16 Prompts
und erzeugten je 512 Tokens pro Batch. Der
Durchsatz stieg von rund 105 auf 186 Tokens pro
Sekunde beim CPU-Backbone und von rund 102 auf
189 beim CUDA-Backbone. Alle gemessenen
Fortsetzungen stimmten tokenidentisch mit der
seriellen CPU-Referenz überein. Je Konfiguration
wurden fünf Durchläufe unter paralleler
Trainingslast gemessen. Mit
`--component-times --lanes=16` lässt sich diese
Konfiguration gezielt wiederholen.

## Medium-Replikation mit Seed 37

Der zweite Medium-Lauf erreichte nach 512 Updates
den vorab festgelegten Endpunkt von 262.144
Trainingsübergängen pro Modell. Der finale
NERVA-Export und sein Trainingsarchiv stimmten
bytegenau mit dem Validierungscheckpoint aus
Update 512 überein. Das Transformer-Archiv wurde
ebenfalls gespeichert. Der dritte Lauf mit Seed 91
ist unten dokumentiert.

| Modell, Seed 37 | Buch 55 | Buch 16 | Exakte Erstwörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Medium | 6,528071 | 6,497230 | 1 / 24 | 198 / 1.464 |
| Transformer | 6,658424 | 6,657466 | 0 / 24 | 861 / 1.464 |
| Bigramm | 6,021248 | 6,101106 | – | – |

Der Verlustvorteil gegenüber der kalibrierten
Transformer-Referenz trat damit bei Seed 17
und 37 auf beiden Testbüchern auf. Die
Bigramm-Referenz blieb bei beiden Seeds vorn.
Im Greedy-Vergleich wiederholte NERVA bei Seed
37 mehr Zeichen-Vierergruppen als bei Seed 17
(198 statt 39). Die Transformer-Referenz
wiederholte weniger (861 statt 979). Diese
Replikation betrifft die Greedy-Einstellung.
[Fortsetzungen für Medium mit Seed 37](text-pilot-gutenberg-expanded-medium-update-512-seed37-paired-greedy.tsv)

## Small mit weitergereichtem Zustand im Training

Zwei Fortsetzungen starteten beim selben Small-Checkpoint aus Update
8.192. Beide verwendeten Seed 17, 128 weitere Updates, einen Batch
aus zwei 1.024-Token-Fenstern und ein BPTT-Fenster von 256 Tokens.
Die Auswertung verwendete Kontextlänge 256. Der Vergleich variiert
die Weitergabe des Zustands zwischen den BPTT-Abschnitten.

| Zustand | Validierung bei 8.192 | Validierung bei 8.320 | Buch 55 | Buch 16 |
| --- | ---: | ---: | ---: | ---: |
| Weitergereicht | 5,665514 | 5,556549 | 5,434395 | 5,506983 |
| Zurückgesetzt | 5,665514 | 5,556467 | 5,434315 | 5,506953 |

Die Verluste unterscheiden sich um höchstens 0,000082 Nats pro
Token. In der Horizontmessung blieben die erfassten Verluste für
beide Modelle je Testbuch von 16 bis 2.048 Historientokens
auf neun Nachkommastellen gleich. Die Messung umfasst 64
vorhergesagte Tokens pro Testbuch und Horizont. Damit liefert
dieser einzelne Fortsetzungslauf keinen empirischen Beleg dafür,
dass die Zustandsweitergabe in dieser Konfiguration längere
Abhängigkeiten nutzbar macht. Da beide Arme die größere
Trainingsfenster- und Batch-Konfiguration verwenden, lässt sich
die Verbesserung seit Update 8.192 nicht der Zustandsweitergabe
zuschreiben.

[Messwerte der Horizontauswertung](text-pilot-gutenberg-expanded-small-document-state-horizons.tsv)

## Small-Stabilität der gespeicherten Zustände

Der vorhandene Framework-Aufruf
`continuous_bounds(model.execution(), model.embedding_scale() *
model.config().embedding_bound)` wurde auf drei Small-Exporte
aus dem erweiterten Korpus angewandt. Alle verwenden feste zwei
synchrone Schritte pro Token. Die Eingabeschranke beträgt 0,9.
Die berechnete Schranke des langsamen Zustands ist bei allen
drei Exporten null.

| Update | Obere Verstärkung je internem Schritt |
| ---: | ---: |
| 4.096 | 0,891157 |
| 8.192 | 0,890004 |
| 13.312 | 0,886811 |

Die Werte sind nach oben gerundet. Unter den Annahmen der
Kontraktionsschranke, insbesondere gemeinsamer Eingabe und
gemeinsamem Rauschen, schrumpft bei Update 13.312 eine anfängliche
Zustandsdifferenz in reeller Arithmetik nach 16 gemeinsamen
Tokens auf höchstens 2,15 % und nach 64 auf höchstens
0,000022 % ihres Anfangswerts. Grundlage ist die wiederholte
Anwendung der Schranke auf zwei Schritte je Token.
[Lean-Satz zum gemeinsamen Eingabesuffix](https://github.com/SirGator/NERVA_Math/blob/main/Token/Stability/Contraction.lean)

Die Schranke quantifiziert den Einfluss früherer Tokens auf den
Backbone-Zustand. Sie liefert keine entsprechende Zahl für den
Testverlust und keinen Nachweis über die nutzbare Historie
anderer Speichermechanismen.

## Small nach 16.384 Updates

Seed 17 erreichte mit Kontext 256 und 512 vorhergesagten
Tokens je Update insgesamt 8.388.608 Trainingsübergänge
pro Modell. NERVA setzte seinen 4.096-Updates-Checkpoint
fort. Der Transformer trainierte ab seiner Initialisierung
mit denselben gesampelten Trainingsfenstern. NERVA hat
994.464 Parameter und der Transformer 994.384.

| Endpunkt | NERVA Buch 55 | Transformer Buch 55 | NERVA Buch 16 | Transformer Buch 16 |
| ---: | ---: | ---: | ---: | ---: |
| 4.096 Updates | 5,629258 | 5,744846 | 5,693691 | 5,754632 |
| 16.384 Updates | 5,527758 | 5,287541 | 5,539038 | 5,362297 |

Beide Modelle verbesserten ihren Testverlust. Beim längeren
Budget lag der Transformer auf beiden Testbüchern vorn.
Die Tabelle vergleicht jeweils die letzten Trainingsstände.
Der beste anhand des vollständigen Validierungsbuchs gewählte
NERVA-Checkpoint liegt bei Update 13.312 mit einem Verlust
von 5,640830 Nats pro Token. Der letzte Stand erreichte
5,671856. Beide NERVA-Modellarchive und ihre Trainingsarchive
wurden gespeichert.

Die zweite Transformer-Ausführung sichert die Zwischenstände
für die gesonderte Auswertung des ausgewählten NERVA-Modells.
Der hier ausgewertete Erstlauf speicherte keinen
Transformer-Checkpoint. Gepaarte Generierungen für das
ausgewählte Paar und Wiederholungen mit weiteren Seeds stehen
aus.

## Medium-Replikation mit Seed 91

Der dritte Medium-Lauf erreichte den vorab festgelegten
Endpunkt bei 512 Updates und 262.144 Trainingsübergängen
pro Modell. NERVA-Export und Trainingsarchiv stimmen
bytegenau mit dem anhand der Validierung ausgewählten
Checkpoint bei Update 512 überein. Das Transformer-Archiv
und alle 24 gepaarten Greedy-Ausgaben wurden geprüft.

| Modell, Seed 91 | Buch 55 | Buch 16 | Exakte Erstwörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Medium | 6,484097 | 6,497241 | 0 / 24 | 78 / 1.464 |
| Transformer | 6,618754 | 6,616212 | 0 / 24 | 787 / 1.464 |
| Bigramm | 6,021248 | 6,101106 | – | – |

Bei diesem Budget lag NERVA für alle drei Trainingsseeds
auf beiden Testbüchern vor der kalibrierten Transformer-
Referenz. Das Bigramm erzielte auf beiden Büchern den
niedrigsten Verlust. Die Greedy-Fortsetzungen von NERVA
enthielten in allen drei Seeds weniger wiederholte
Zeichen-Vierergruppen als der Transformer. Aus diesen
Kennzahlen allein folgt keine Aussage zur Verständlichkeit.
Die Sampling-Auswertung der Replikationen läuft separat.

[Fortsetzungen für Medium mit Seed 91](text-pilot-gutenberg-expanded-medium-update-512-seed91-paired-greedy.tsv)

## Medium-Sampling über drei Trainingsseeds

Für die Trainingsseeds 37 und 91 wurde die
Sampling-Auswertung aus Seed 17 wiederholt. Beide
Modelle erhielten je Trainingsseed dieselben 24
Prompts mit jeweils drei Sampling-Seeds (73, 149 und
223), Temperatur 0,8 und Top-p 1. Die Auswertung
lud die trainierten Archive auf der CPU und prüfte
alle 144 Fortsetzungen pro Trainingsseed.

| Trainingsseed | NERVA Wiederholungen Greedy | Transformer Wiederholungen Greedy | NERVA Wiederholungen Sampling | Transformer Wiederholungen Sampling | Exaktes Erstwort Sampling NERVA / Transformer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 39 | 979 | 58 | 101 | 0 / 0 |
| 37 | 198 | 861 | 72 | 109 | 0 / 0 |
| 91 | 78 | 787 | 85 | 85 | 0 / 1 |

Die Zählung verwendet 1.464 Zeichen-Vierergruppen je
Modell für Greedy und 4.392 für Sampling. Sampling
senkte die Wiederholungsrate des Transformers von
53,8–66,9 % auf 1,9–2,5 %. Bei NERVA lag die
Sampling-Rate über die drei Trainingsseeds zwischen
1,3 % und 1,9 %. Bei Seed 91 lagen die Modelle
beim Sampling gleichauf. Insgesamt gab es unter
216 Prompts pro Modell einen exakten Erstworttreffer
beim Transformer und keinen bei NERVA. Ob die
Fortsetzungen verständlich sind, bleibt separat zu
bewerten.

[Sampling-Fortsetzungen für Seed 37](text-pilot-gutenberg-expanded-medium-update-512-seed37-paired-sampling.tsv)
[Sampling-Fortsetzungen für Seed 91](text-pilot-gutenberg-expanded-medium-update-512-seed91-paired-sampling.tsv)

## Verblindete Stichprobe der Medium-Samplingausgaben

Ein Codex-Durchgang bewertete zwölf Promptpaare aus
den archivierten Sampling-Ausgaben. Die Stichprobe
enthält je zwei Paare pro Testbuch und Trainingsseed.
Die Auswahl erfolgte ohne Sichtung der Fortsetzungen
mit Zufallsstartwert 243. Die Reihenfolge und A/B-
Zuordnung wurden mit Startwert 41 gemischt und erst
nach der Bewertung aufgelöst. Die Skala von 0 bis 2
entspricht dem früheren Greedy-Vergleich.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,083 | 0,000 | 1 | 0 | 11 |
| Zusammenhang | 0,000 | 0,000 | 0 | 0 | 12 |

Nur eine NERVA-Fortsetzung enthielt einen hinreichend
verständlichen Teilsatz für einen Punkt. Die
Fortsetzungen beider Modelle enthielten in dieser
Stichprobe häufig Wortfragmente und Satzbrüche.
Das seltenere Wiederholen beim Sampling reichte
in diesen Fällen nicht für einen erkennbaren
Zusammenhang mit dem Prompt. Die Bewertung ist
modellgestützt und umfasst eine kleine Stichprobe.
Eine unabhängige menschliche Bewertung steht aus.

Die Tupel geben Buch, Zielposition und Sampling-Seed an.

| Trainingsseed | Ausgewählte Tupel |
| ---: | --- |
| 17 | (55, 6156, 149), (55, 2464, 73), (16, 4926, 149), (16, 7388, 73) |
| 37 | (55, 14770, 73), (55, 12312, 73), (16, 2467, 223), (16, 9851, 223) |
| 91 | (55, 3696, 223), (55, 13539, 223), (16, 11077, 223), (16, 8618, 73) |

[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-medium-sampling-blind-review.tsv)

## CPU und CUDA für ein Trainingsupdate bei Medium und Large

Gemessen wurde ein vollständiges NERVA-Update mit zwei
Fenstern à 256 Vorhersagen. Die Eingaben sind die ersten
514 BPE-Tokens aus dem vorbereiteten Buch 11, aufgeteilt
in zwei Fenster mit je 257 Tokens. Beide Backends starten
bei jeder Messung neu aus demselben Trainingsarchiv bei
Update 512. Gemessen wurde ausschließlich der Aufruf
`train_batch_through_sequence_parallel` mit zwei
Ausführungsspuren. Laden, Tokenisierung, Backend-Auswahl
und Transformer-Training sind ausgenommen.

| Modell | CPU Median | RTX 3060 Median | CPU Vorhersagen/s | RTX 3060 Vorhersagen/s | Verlustdifferenz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Medium, Seed 91 | 1,883 s | 3,011 s | 272 | 170 | 0,000000477 |
| Large, Seed 17 | 7,818 s | 13,772 s | 65 | 37 | 0,000000000 |

Die Backend-Reihenfolge wechselte über drei Paare je
Modell. Parallel liefen weitere Trainingsexperimente.
Der CPU-Pfad war bei dieser Batchgröße in beiden
Modellen schneller. Der CUDA-Pfad nutzt gepackte
Zellübergänge, während die Gradientenberechnung und der
Ausgabekopf in diesem Trainingspfad auf dem Host laufen.
Die Messung erfasst den gesamten Updateaufruf. Eine
Zeitaufteilung nach Komponenten oder eine Aussage für
größere Batches lässt sich daraus nicht ableiten.

### Komponenten des CUDA-Updates

Ein instrumentierter Build wiederholte dieselben
Updates mit jeweils drei CUDA-Messungen pro Modell.
Die Messung der aufgezeichneten Vorwärtsläufe umfasst
den Framework-Aufruf einschließlich Aufzeichnung und
Datenbewegung. Die Kopfzeit umfasst die Projektion
auf das Vokabular und deren Gradienten. Die
Optimiererzeit enthält auch die Vorbereitung und
Anwendung des Updates.

| Modell | Vorwärtslauf mit Aufzeichnung | Ausgabekopf | Graph-Rückwärtslauf | Optimierer |
| --- | ---: | ---: | ---: | ---: |
| Medium | 0,603 s | 1,392 s | 0,861 s | 0,111 s |
| Large | 2,701 s | 6,367 s | 4,035 s | 0,586 s |

Die Spalten sind separat gebildete Mediane. Der
Ausgabekopf war in beiden Modellen der größte
gemessene Zeitblock. Er wird in der gepackten
CUDA-Schleife für jede Trainingsspur einzeln auf
dem Host berechnet. Die Messung zeigt damit einen
konkreten Ansatzpunkt für Stapelverarbeitung der
Vokabularprojektion und ihrer Gradienten. Sie misst
noch keinen Geschwindigkeitsgewinn einer solchen
Änderung.

Der Trainingskopf berechnet die Exponentialwerte für
Cross-Entropy und Softmax-Gradient jetzt gemeinsam
und akkumuliert Gewichtsgradienten zeilenweise. Bei
Wiederholung des vollständigen Updates blieben die
protokollierten Verluste für beide Modelle und Backends
gleich. Die CPU-Mediane lagen bei 1,674 s und 7,629 s,
die CUDA-Mediane bei 3,036 s und 13,330 s. Gegenüber
der vorherigen Messung unter laufender Hintergrundlast
ist damit kein konsistenter CUDA-Geschwindigkeitsgewinn
belegt.

Die gepackte CUDA-Trainingsschleife verteilt die
Host-Projektion großer Vokabularköpfe jetzt auf bis
zu vier CPU-Arbeiter. Pro Spur bleiben Rechenreihenfolge
und Ausgabezuordnung erhalten. Die Gradienten werden
weiterhin in der bisherigen Reihenfolge akkumuliert.
Bei zwei Fenstern pro Update sank der Large-Median von
13,330 s auf 12,136 s. Die drei Large-CUDA-Messungen
lagen zwischen 12,013 s und 12,326 s. Bei Medium lag
der Median bei 3,056 s gegenüber 3,036 s. Die
protokollierten Verluste blieben unverändert. Die
Messungen liefen erneut unter Hintergrundlast.

## Fortsetzung nach einem Validierungsrückschritt

Bei langen Vergleichsläufen kann
`--keep-validation-checkpoints` zusammen mit
`--best-validation-every=N` gesetzt werden. Der
Trainer prüft und speichert dann an jedem
Validierungspunkt sowohl `training.nt` als auch
`model.nt` im Verzeichnis `validation-UPDATE`.
Die Auswahl des niedrigsten Validierungsverlusts
bleibt davon unabhängig. Bei Gleichstand gewinnt
weiterhin der frühere Stand.

Mit demselben Intervall für
`--transformer-checkpoint-every=N` und einem
`--transformer-checkpoint=PATH` lässt sich nach einer
Unterbrechung das jüngste vollständig gespeicherte
Archivpaar laden. Beide Archive müssen dieselbe
Updatezahl haben, damit die Weiterführung dasselbe
Trainingsbudget behält. Ohne
`--keep-validation-checkpoints` bleiben wie bisher
nur verbesserte Validierungsstände erhalten.

Der CLI-Test mit Medium, Seed 91, startete beide Modelle
aus ihren Archiven bei Update 768. Ein CPU-Lauf führte
Updates 769 und 770 direkt aus. Ein zweiter Lauf setzte
beide Modelle aus den beim ersten Lauf gespeicherten
Archiven bei Update 769 fort. Bei Update 770 waren das
NERVA-Modellarchiv, sein Trainingsarchiv und das
Transformer-Trainingsarchiv byteidentisch zwischen
beiden Wegen. Der vollständige NERVA-Validierungsverlust
betrug in beiden Fällen 6,265319717 Nats pro Token.

## Small am gewählten Validierungscheckpoint

Der NERVA-Checkpoint mit dem niedrigsten vollständigen
Validierungsverlust stammt aus Update 13.312. Für die
Auswertung wurde der separate Transformer-Lauf bei
derselben Updatezahl archiviert. Beide Archive
verwendeten Seed 17, Kontext 256 und 6.815.744
Trainingsübergänge pro Modell. Der Auswertungsaufruf
trainierte keines der beiden Modelle weiter.

| Modell | Buch 55 | Buch 16 | Greedy-Wiederholungen | Sampling-Wiederholungen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Small | 5,455067 | 5,543103 | 96 / 1.464 | 19 / 1.464 |
| Transformer | 5,324523 | 5,421772 | 334 / 1.464 | 42 / 1.464 |
| Bigramm | 6,021248 | 6,101106 | – | – |

Der Transformer lag bei gleichem Updatebudget auf
beiden Testbüchern vorn. Die 24 gepaarten Greedy-
Fortsetzungen ergaben jeweils einen Erstworttreffer.
In der Sampling-Auswertung mit Seed 17, Temperatur
0,8 und Top-p 1 gab es keinen. Beide Verfahren
verwendeten dieselben 24 Prompts. Die Wiederholungen
sind Zeichen-Vierergruppen. Verständlichkeit und
Promptbezug werden von diesen Zählwerten nicht erfasst.

[Greedy-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-13312-paired-greedy.tsv)
[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-13312-paired-sampled.tsv)

### Verständlichkeit der ausgewählten Small-Ausgaben

Ein Codex-Durchgang bewertete acht verblindete
Sampling-Paare auf derselben Skala von 0 bis 2 wie
den Medium-Vergleich. Die Stichprobe wurde vor der
Sichtung mit Zufallsstartwert 243 gewählt. Sie
verwendet die Zielpositionen 11078, 7387, 8617 und
1234 aus Buch 55 sowie 9851, 12310, 6159 und 3693
aus Buch 16. Die Modellzuordnung wurde mit
Startwert 41 gemischt und erst nach der Bewertung
aufgelöst.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,250 | 0,125 | 2 | 1 | 5 |
| Zusammenhang | 0,250 | 0,125 | 1 | 0 | 7 |

Einzelne Fortsetzungen enthielten verständliche
Teilsätze oder einen kurzen Anschluss an den
Prompt. Danach folgten jeweils erhebliche
Satzbrüche. Keine Fortsetzung erhielt zwei Punkte
in einem Merkmal. Die Stichprobe umfasst nur
den ersten Trainingsseed und eine modellgestützte
Bewertung. Eine unabhängige menschliche
Bewertung steht aus.

[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-small-update-13312-sampling-review.tsv)

Für nur ein Trainingsfenster teilt der gepackte
CUDA-Pfad einen großen Vokabularkopf in zusammenhängende
Zeilenbereiche auf. Die Teilergebnisse werden in
Vokabularreihenfolge zusammengesetzt. Der Test mit
ungleich langen Bereichen bestätigt dieselben Logits
wie die serielle Projektion.

Auf Large mit 256 Vorhersagen je Update sank der
CUDA-Median über je drei Wiederholungen von 5,999 s
auf 5,230 s. Alle Wiederholungen starteten aus
demselben Large-Archiv bei Update 512 und verwendeten
das erste 257-Token-Fenster aus dem vorbereiteten
Buch 11. Der Trainingsverlust blieb bei 5,693399906
Nats pro Token. Die beiden Messserien liefen unter
Hintergrundlast nacheinander.

### Durchsatz nach Batchgröße

Der Batchvergleich ist als Trainer-Kommando verfügbar.
Die Ausgabe enthält pro Messpaar Laufzeit, Durchsatz
und Verlust. Jeder Versuch lädt das unveränderte
Archiv, bevor die gemessene Trainingsoperation beginnt.

```sh
cargo run --release --example train_text --features checkpoint,cuda -- \
  --profile-cuda-train "$MEDIUM_TRAINING_CHECKPOINT" "$PG11" 2 4 8
cargo run --release --example train_text --features checkpoint,cuda -- \
  --profile-cuda-train "$LARGE_TRAINING_CHECKPOINT" "$PG11" 2 4
```

Die Messung verwendet den Stand mit paralleler
Vokabularprojektion und dieselben Medium- und Large-
Archive wie der Zweifenstervergleich. Das erste
Update lädt für jeden Versuch das jeweilige Archiv
bei Update 512 und verwendet die ersten zwei, vier
oder acht disjunkten 257-Token-Fenster aus dem
vorbereiteten Buch 11. Die CPU-Arbeiterzahl
entspricht jeweils der Fensterzahl. Gemessen
wurden drei alternierende Paare pro Batchgröße
unter laufender Hintergrundlast.

| Modell | Fenster | CPU Median | CUDA Median | CPU Vorhersagen/s | CUDA Vorhersagen/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Medium | 2 | 1,552 s | 2,984 s | 330 | 172 |
| Medium | 4 | 1,810 s | 5,194 s | 566 | 197 |
| Medium | 8 | 2,282 s | 10,121 s | 898 | 202 |
| Large | 2 | 6,919 s | 10,696 s | 74 | 48 |
| Large | 4 | 8,327 s | 17,928 s | 123 | 57 |

Bei Medium brachte die Verdopplung von vier auf
acht Fenster auf CUDA nur rund 3 % mehr Durchsatz.
Die CPU gewann dabei rund 59 %. Auch bei Large
vergrößerte sich der Abstand, obwohl der
CUDA-Durchsatz stieg. Keine der gemessenen
Batchgrößen machte den CUDA-Trainingspfad
schneller als den CPU-Pfad. Die maximale
Verlustdifferenz je gepaarter Konfiguration
lag unter 0,000001 Nats pro Token. Die
vergrößerten Batches dienen hier zur
Durchsatzmessung und wurden nicht als
Trainingsbudget für den Modellvergleich verwendet.

## Medium-Zwischenstand bei 1.024 Updates

Die CUDA-Fortsetzung mit Seed 91 schrieb bei
Update 1.024 beide Trainingsarchive. Das Paar
wurde auf der CPU ohne weitere Updates ausgewertet.
Beide Modelle hatten 524.288 Trainingsübergänge
gesehen. Der vollständige NERVA-Validierungsverlust
sank von 6,570449 bei Update 512 auf 6,134432.

| Modell | Buch 55, 512 Updates | Buch 55, 1.024 Updates | Buch 16, 512 Updates | Buch 16, 1.024 Updates |
| --- | ---: | ---: | ---: | ---: |
| NERVA Medium | 6,484097 | 6,006001 | 6,497241 | 6,015346 |
| Transformer | 6,618754 | 6,028462 | 6,616212 | 6,019951 |
| Bigramm | 6,021248 | 6,021248 | 6,101106 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf
beiden Testbüchern. NERVA lag bei diesem Zwischenstand
auf beiden Büchern vor der Bigramm-Referenz. Der
Transformer lag auf Buch 16 davor. Im Sampling
mit Seed 73 und 24 gepaarten Prompts erzielte
kein Modell einen exakten Erstworttreffer. NERVA
zählte 29 wiederholte Zeichen-Vierergruppen,
der Transformer 34, jeweils von 1.464. Der
Zwischenstand beruht auf einem Trainingsseed.
Der Lauf bis Update 4.096 setzt unverändert fort.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1024-seed91-paired-sampling.tsv)

## Gemeinsame Tokenisierung der Größenreihe

Für fünf exportierte Modelle wurde der archivierte
`Tokenizer` vollständig geladen und mit dem Small-Export
bei Update 13.312 auf Gleichheit geprüft. Bei Medium
wurden die Endstände der Seeds 37 und 91 bei Update 512
sowie die Fortsetzung von Seed 91 bei Update 1.024 geprüft.
Bei Large wurde der gespeicherte Stand bei Update 768
geprüft. Alle fünf Archive enthielten denselben
Tokenizer mit 4.096 Tokens. Die Trainingsprotokolle der
Größenreihe weisen jeweils 5.710.856 Korpustokens und
einen Auswertungskontext von 256 Tokens aus.

Ein Vergleich bei 262.144 Trainingsübergängen verwendet
512 Updates für Small und Medium mit je 512 Vorhersagen
und 1.024 Updates für Large mit je 256 Vorhersagen.
Damit ist die Anzahl der vorhergesagten Tokens gleich,
während sich Optimiererupdates, Batchgröße und
Rechenaufwand unterscheiden. Die folgende Tabelle
vergleicht Seed 17 auf denselben beiden Testbüchern
bei gemeinsamem Tokenbudget. Alle Verluste sind
in Nats pro Token angegeben.

| Größe | Parameter NERVA / Transformer | Buch 55 NERVA / Transformer | Buch 16 NERVA / Transformer |
| --- | ---: | ---: | ---: |
| Small | 994.464 / 994.384 | 6,184741 / 6,337574 | 6,238157 / 6,340547 |
| Medium | 5.001.712 / 5.001.536 | 6,551871 / 6,680785 | 6,524676 / 6,645605 |
| Large | 20.002.992 / 20.002.816 | 6,791845 / 6,449754 | 6,728199 / 6,446758 |
| Bigramm | – | 6,021248 | 6,101106 |

NERVA Small und Medium lagen vor ihrer jeweiligen
Transformer-Referenz. Bei Large lag der Transformer
auf beiden Büchern vorne. Die Bigramm-Referenz
erreichte auf beiden Büchern den niedrigsten Verlust.
Die Lernraten wurden je Größe gewählt. Diese
Einzelmessung bei gleichem Tokenbudget erlaubt daher
keine Aussage über die bei gleichem Rechenbudget
erreichbare Qualität oder die Wirkung der
Modellgröße allein.

Der über das Validierungsbuch gewählte Large-Export
stammt aus Update 1.024 mit einem Validierungsverlust
von 6,803925. Modell- und Trainingsarchiv stimmen
bytegenau mit dem archivierten Kandidaten dieses
Updates überein. Die gepaarte Generierung mit den
gespeicherten Referenzgewichten läuft separat.

### Vokabularprojektion auf der GPU

Der gepackte CUDA-Trainingspfad verwendet die
Framework-Projektion für große FP32-Köpfe bei
mindestens zwei Fenstern und insgesamt mindestens
128 Vorhersagen. Die Gewichte bleiben während
einer Trainingswelle auf der GPU. Änderungen
durch den Optimierer werden beim nächsten
Update erneut geladen. Projektionsgradienten
und Optimierer laufen weiterhin auf dem Host.

Im Large-Benchmark mit zwei Fenstern und
512 Vorhersagen sank der CUDA-Median bei
GPU-residenter Projektion von 10,696 s in der
jüngsten Host-Messreihe auf 9,807 s. Die drei
neuen Messungen lagen zwischen 9,677 s und
9,860 s. Der protokollierte Verlust blieb
6,332310677. Bei nur einem Fenster fiel die
GPU-Projektion langsamer aus als der parallele
Host-Pfad. Deshalb verwendet dieser Fall
weiterhin die Host-Projektion. Die Messreihen
liefen nacheinander unter Hintergrundlast.

### Kontraktionsschranke für Medium und Large

Die Small-Messung mit `continuous_bounds` wurde auf
zwei Medium-Exporte und einen Large-Export angewandt.
Alle geprüften Zustandsübergänge verwenden zwei
feste interne Schritte pro Token. Die Tabelle
enthält aufgerundete Obergrenzen in reeller
Arithmetik bei identischer Eingabefolge und
identischem Rauschen.

| Export | Verstärkung pro Schritt | Verbleibende Zustandsdifferenz nach 16 gemeinsamen Tokens |
| --- | ---: | ---: |
| Small, Seed 17, Update 13.312 | 0,886811 | 2,15 % |
| Medium, Seed 91, Update 512 | 0,895457 | 2,93 % |
| Medium, Seed 91, Update 1.024 | 0,875379 | 1,42 % |
| Large, Seed 17, Update 896 | 0,883883 | 1,93 % |

Auch die größeren geprüften Modelle verlieren
unter diesen Annahmen den Einfluss eines früheren
Zustands geometrisch. Der größte Export hat keine
größere theoretische Obergrenze als der geprüfte
Small-Export. Die Zwischenstände haben
unterschiedliche Trainingsbudgets. Die Tabelle
belegt weder eine Gesetzmäßigkeit über
Modellgrößen noch die tatsächlich nutzbare
Kontextlänge.

### Gemessener Historieneffekt über die Größenreihe

Für die Exporte Small 13.312, Medium 1.024 und
Large 896 wurden pro Testbuch dieselben 64
Zielpositionen ausgewertet. Für jedes Modell und
Testbuch blieb der Verlust von 16 bis 2.048
Historientokens auf neun Nachkommastellen gleich.
Bei Large sank der Verlust auf Buch 55 schon
zwischen null und vier Historientokens von
6,818369 auf 6,779064, auf Buch 16 von 6,939187
auf 6,892285. Jenseits dieser kurzen Historie
waren die Veränderungen klein.

Die Messung verwendet dieselben Positionen in
allen drei Modellen und für alle Historienlängen.
Sie betrifft ausgewählte Checkpoints mit
unterschiedlichen Trainingsbudgets. Am geprüften
Endpunkt zeigte der größere Backbone auf diesen
Zielpositionen keinen messbaren Nutzen aus
Historie jenseits der ersten 16 Tokens.

[Alle 72 Horizontmessungen](text-pilot-gutenberg-expanded-scale-history-horizons.tsv)

Die GPU-residente Projektion berechnet jetzt auch
die Gradienten vom Ausgabekopf zu den Backbone-
Merkmalen. Sie verwendet dieselbe Gewichtsmatrix
und dieselbe Akkumulationsreihenfolge wie die
CPU-Referenz. Die Gewichtsgradienten des Kopfes
und der Optimierer verbleiben auf dem Host.

Im wiederholten Large-Benchmark mit zwei Fenstern
sank der CUDA-Median von 9,807 s auf 9,284 s bei
identischem protokolliertem Trainingsverlust.
Der CPU-Median derselben Wiederholung lag bei
7,330 s. Die Messreihen liefen unter paralleler
Last. Ein GPU-Durchsatzvorteil für das vollständige
Update bleibt offen.

Der Large-Archivvergleich lädt in beiden CUDA-Builds
dasselbe Trainingsarchiv bei Update 512 und verarbeitet
dieselben zwei 257-Token-Fenster aus dem vorbereiteten
Buch 11. Der Build mit paralleler Host-Projektion und
der Build mit GPU-residenter Vorwärtsprojektion und
Eingabegradienten erzeugten nach diesem Update
byteidentische Modell- und Trainingsarchive. Beide
meldeten 512 Ziele und einen Verlust von 6,332310677
Nats pro Token. Dieser Check prüft neben dem Verlust
auch die gespeicherten Gewichte und Optimiererzustände
für das gewählte Update.

Der GPU-Pfad akkumuliert jetzt zusätzlich die
Gewichtsgradienten des Ausgabekopfs auf der GPU.
Die Summen bleiben bis zum Ende der Trainingswelle
nach Spur getrennt, auch wenn Sequenzen zu
unterschiedlichen Zeitpunkten enden. Bei Large
mit zwei Fenstern lag der Median bei 7,984 s,
gegenüber 9,284 s ohne GPU-Gewichtsgradienten.
Die CPU erreichte in derselben Messreihe 7,659 s.
Der vollständige Updatepfad war damit weiterhin
etwas schneller auf der CPU. Die gemessenen
Updateverluste und die Large-Modell- und
Trainingsarchive nach einem gepaarten Update
blieben gegenüber dem ursprünglichen Host-Pfad
byteidentisch. Biasgradienten und Optimierer
laufen weiterhin auf dem Host.

Mit GPU-Gewichtsgradienten wurde der Large-Batchtest
über das Trainer-Kommando wiederholt. Bei vier Fenstern
sank der CUDA-Median gegenüber der früheren Reihe von
17,928 s auf 12,381 s. Der CPU-Median derselben neuen
Reihe lag bei 8,774 s. Acht Fenster ergaben 25,175 s
auf CUDA und 13,019 s auf CPU. Der CUDA-Durchsatz
lag bei 82,71 beziehungsweise 81,35 Vorhersagen/s und stieg nicht
weiter, der CPU-Durchsatz dagegen von 116,71 auf
157,31. Die größte CPU/CUDA-Verlustabweichung betrug
0,000000477 Nats pro Token. Unter der laufenden
Hintergrundlast brachte ein größerer Batch auch mit
GPU-Kopfgradienten keinen CUDA-Durchsatzvorteil.

## Medium-Replikation mit Seed 37

Die Replikation setzt NERVA und den kalibrierten Transformer
ab Update 512 fort. Bei Update 1.024 hatten beide Modelle
524.288 Zielübergänge verarbeitet. Der vollständige
NERVA-Validierungsverlust betrug 6,135048 Nats pro Token.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 6,034636 | 6,004246 |
| Transformer | 6,017354 | 6,040940 |
| Bigramm | 6,021248 | 6,101106 |

Der NERVA-Vorsprung gegenüber beiden Referenzen aus
Seed 91 wiederholte sich auf Buch 16. Auf Buch 55 hatte
der Transformer den niedrigsten Verlust. Im Sampling
mit Seed 73 verfehlten beide Modelle alle 24 erwarteten
Erstwörter. NERVA wiederholte 25 von 1.464 Zeichen-Vierergruppen,
der Transformer 13.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1024-seed37-paired-sampling.tsv)

## Medium bei 1.536 Updates

Bei 786.432 Trainingsübergängen pro Modell wurden die
passenden NERVA- und Transformer-Archive von Seed 91
auf der CPU geladen und ohne weitere Updates ausgewertet.
Der vollständige NERVA-Validierungsverlust fiel gegenüber
Update 1.024 von 6,134432 auf 5,970759 Nats pro Token.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,854260 | 5,850722 |
| Transformer | 5,880698 | 5,905082 |
| Bigramm | 6,021248 | 6,101106 |

Beide trainierten Modelle lagen auf beiden Büchern vor
der Bigramm-Referenz. NERVA erzielte auf beiden Büchern
den niedrigeren Testverlust. Bei 24 gepaarten Prompts
mit Sampling-Seed 73 traf NERVA ein erwartetes erstes
Wort, der Transformer keines. NERVA wiederholte
24 von 1.464 Zeichen-Vierergruppen, der Transformer 28.
Dieser Zwischenstand stammt aus einem Trainingsseed.
Ein einzelner Erstworttreffer belegt keine
zusammenhängende Textgenerierung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1536-seed91-paired-sampling.tsv)

## Small-Replikation bei Update 13.312

Für Seed 37 wurde der bereits für Seed 17 ausgewertete
Budgetpunkt wiederholt. Beide gespeicherten Modelle hatten
6.815.744 Trainingsübergänge und wurden ohne weitere Updates
auf denselben zwei Testbüchern und 24 Prompts ausgewertet.

| Modell | Buch 55 | Buch 16 | Greedy-Wiederholungen | Sampling-Wiederholungen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Small | 5,496652 | 5,557036 | 100 / 1.464 | 20 / 1.464 |
| Transformer | 5,333200 | 5,405226 | 325 / 1.464 | 59 / 1.464 |
| Bigramm | 6,021248 | 6,101106 | – | – |

Der niedrigere Testverlust des Transformers und die geringere
Zahl wiederholter Zeichen-Vierergruppen bei NERVA traten in
beiden Trainingsseeds auf. Bei Seed 37 traf Greedy einmal
das erwartete erste Wort für NERVA und keinmal für den
Transformer. Im Sampling mit Seed 73, Temperatur 0,8 und
Top-p 1 gab es für beide null Erstworttreffer. Seed 17
verwendete auch beim Sampling den Seed 17. Aussagen zur
Verständlichkeit erfordern eine separate Bewertung.

[Greedy-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-13312-seed37-paired-greedy.tsv)
[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-13312-seed37-paired-sampling.tsv)

### Verständlichkeit der Small-Replikation

Ein modellgestützter Bewertungsdurchgang verwendete dieselben
acht Zielpositionen wie bei Seed 17. Die Seitenzuordnung der
Seed-37-Fortsetzungen wurde mit Startwert 59 gemischt und erst
nach der Bewertung aufgelöst. Die Skala reicht von 0 bis 2.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,500 | 0,250 | 3 | 1 | 4 |
| Zusammenhang | 0,125 | 0,125 | 0 | 0 | 8 |

Beide Modelle lieferten einzelne verständliche Fragmente.
Keine Fortsetzung erhielt in einem Merkmal die Höchstwertung.
Im zweiten Trainingsseed ging der Vorteil bei den
Wiederholungszahlen mit einem kleinen Unterschied in der
Verständlichkeit einher. Beim Zusammenhang waren alle
acht Paare gleich bewertet. Die Bewertung ist auf diese
Stichprobe und einen modellgestützten Durchgang begrenzt.

[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-small-update-13312-seed37-sampling-review.tsv)

### Archivierte Large-Referenz

Der separate Large-Transformer-Lauf speicherte das Modell
nach Update 1.024. Er reproduzierte auf beiden Testbüchern
die Transformer-Verluste des ursprünglichen Vergleichs auf
neun Nachkommastellen (6,449753778 und 6,446757622).
Der Validierungsverlust lag erneut bei 6,526403.
Damit steht ein archivierter Referenzstand für die
gepaarte Generierung am gemeinsamen Tokenbudget bereit.

## Gemeinsamer CUDA-Rückwärtsaufruf für den Ausgabekopf

Der gepackte Pfad kann bereits hochgeladene Logitgradienten
in beiden Rückwärtskernels verwenden. Der Archivvergleich
mit zwei Fenstern und 512 Vorhersagen lieferte denselben
Verlust von 6,332310677 Nats pro Token und byteidentische
Modell- und Trainingsarchive zur Referenz des Host-Pfads.

Drei Läufe pro Backend und Version starteten aus demselben
Large-Trainingsarchiv bei Update 512. Die beiden Versionen
wurden nacheinander unter Hintergrundlast gemessen.

| Version | CPU-Median | CUDA-Median | CUDA-Spanne |
| --- | ---: | ---: | ---: |
| Getrennte Aufrufe | 6,366 s | 6,847 s | 6,642–7,026 s |
| Gemeinsamer Aufruf | 6,630 s | 7,102 s | 6,952–7,439 s |

Die CPU-Zeit änderte sich in ähnlicher Größenordnung wie die
CUDA-Zeit. Die Messreihe weist keinen Durchsatzgewinn durch
den eingesparten Upload nach.

### Large-Greedy-Generierung am gemeinsamen Tokenbudget

Die ausgewählten NERVA- und Transformer-Archive von Seed 17
wurden bei Update 1.024 ohne weitere Updates auf denselben
24 unbekannten Prompts verglichen. Jedes Modell hatte
262.144 Trainingsübergänge verarbeitet.

| Modell | Exakte Erstwörter | Zeichen-Vierergruppen mit Wiederholungen |
| --- | ---: | ---: |
| NERVA Large | 0 / 24 | 183 / 1.464 |
| Transformer | 0 / 24 | 681 / 1.464 |

Die kleinere Wiederholungszahl von NERVA erfasst nur
Wiederholungen innerhalb einer einzelnen Fortsetzung.
In 22 von 24 vollständigen NERVA-Fortsetzungen erschien
trotzdem dieselbe Phrase „yes, i said, leaving the“.
Das ist ein beobachteter Rückfall auf dieselbe Fortsetzung
bei verschiedenen Prompts. Die getrennte Sampling-Auswertung
mit denselben Archiven läuft.

[Alle Greedy-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1024-seed17-paired-greedy.tsv)

Die Audit-CLI zählt jetzt auch die am weitesten verbreitete
Fünfwortfolge über die vollständigen Ausgaben jedes Modells.
Großschreibung und Satzzeichen spielen bei der Zählung keine
Rolle. Mehrere Vorkommen in einer Ausgabe zählen einmal.
Für mehrere Sampling-Seeds wird die Kennzahl je Seed berechnet.
Im Large-Greedy-Lauf erreichte NERVA 22 von 24 und der
Transformer 6 von 24 Ausgaben für ihre jeweils häufigste
Wortfolge. Die Kennzahl misst gemeinsam verwendete Wortfolgen
und bewertet den Inhalt der Fortsetzungen nicht.

### Gemeinsame Wortfolgen über die archivierten Größenläufe

Die Kennzahl für gemeinsame Fünfwortfolgen wurde auf archivierte
Fortsetzungen derselben 24 Prompts angewandt. Die Tabelle gibt
jeweils die Anzahl der Fortsetzungen an, in denen die häufigste
Wortfolge des Modells vorkommt.

| Archiv | Dekodierung | NERVA | Transformer |
| --- | --- | ---: | ---: |
| Small, Update 13.312, Trainingsseed 17 | Greedy | 20 / 24 | 4 / 24 |
| Small, Update 13.312, Trainingsseed 37 | Greedy | 22 / 24 | 4 / 24 |
| Large, Update 1.024, Trainingsseed 17 | Greedy | 22 / 24 | 6 / 24 |
| Small, Update 13.312, Trainingsseed 17 | Sampling, Seed 17 | 1 / 24 | 1 / 24 |
| Small, Update 13.312, Trainingsseed 37 | Sampling, Seed 73 | 1 / 24 | 1 / 24 |
| Medium, Update 1.536, Trainingsseed 91 | Sampling, Seed 73 | 1 / 24 | 1 / 24 |

Die Konzentration auf dieselbe Wortfolge bei Greedy trat bei
NERVA bereits in beiden Small-Trainingsseeds auf. Mit Sampling
gab es in den hier geprüften Small- und Medium-Ausgaben keine
gemeinsame Fünfwortfolge über mehrere Prompts. Die begrenzten
Verständlichkeitsbewertungen der Small-Stichproben zeigen,
dass größere Vielfalt allein kein Maß für Sprachqualität ist.
Die Checkpoints wurden mit unterschiedlichen Tokenbudgets trainiert.

### Generierung aus gespeicherten Vergleichspaaren

Für zusätzliche Sampling-Seeds lässt sich der bestehende
`train_text`-Auswertungsaufruf um `--generation-only` ergänzen.
Der Aufruf benötigt `--reference-from`, `--transformer-resume-from`
und `--compare-prompts`. Die Updatezahl muss der im Transformer-
Archiv entsprechen. Die Trainingsdaten und Einstellungen dienen
weiterhin zur Prüfung seiner Archividentität. Der Aufruf führt
die gepaarte Generierung ohne Training, erneute Verlustmessung
oder Archivexport aus.

Am Small-Paar mit Trainingsseed 37 und Update 13.312 waren
alle 24 Promptzeilen im Greedy- und im Sampling-Vergleich
mit Seed 73 bytegenau gleich zur vollständigen Auswertung.
Eine abweichende Transformer-Updatezahl wurde abgewiesen.

## Medium bei 1.792 Updates

Bei 917.504 Trainingsübergängen pro Modell wurden die
Archivstände von Trainingsseed 91 ohne weitere Updates
auf der CPU verglichen. Der vollständige NERVA-
Validierungsverlust sank gegenüber Update 1.536 von
5,970759 auf 5,910259 Nats pro Token.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,777791 | 5,825823 |
| Transformer | 5,836963 | 5,870138 |
| Bigramm | 6,021248 | 6,101106 |

Beide Modelle verbesserten sich auf beiden Büchern.
NERVA blieb auf beiden Testbüchern unter dem
Transformer-Verlust. Im Sampling mit Seed 73 traf
NERVA erneut eines von 24 erwarteten Erstwörtern.
Der Transformer traf keines. Die Wiederholungszahlen
lagen bei 33 beziehungsweise 30 von 1.464 Zeichen-
Vierergruppen. Keines der beiden Modelle verwendete
eine Fünfwortfolge in mehreren Fortsetzungen.

Die Replikation mit Trainingsseed 37 setzt beide
Archive ab Update 1.024 mit unveränderten Lernraten
bis zum selben Messpunkt fort. Der NERVA-Arm nutzt
für diese Fortsetzung CUDA.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1792-seed91-paired-sampling.tsv)

### Large-Sampling mit drei Dekodierungs-Seeds

Die Greedy-Archive bei Update 1.024 wurden mit
Sampling-Seeds 73, 149 und 243, Temperatur 0,8 und
Top-p 1 auf denselben 24 Prompts erneut ausgewertet.
Das Audit bestätigte 72 gepaarte Fortsetzungen.
Alle drei Auswertungen verwenden Trainingsseed 17.

| Modell | Exakte Erstwörter | Zeichen-Vierergruppen mit Wiederholungen | Höchste Zahl geteilter Fünfwortfolgen je Seed |
| --- | ---: | ---: | ---: |
| NERVA Large | 0 / 72 | 73 / 4.392 | 1 / 24 |
| Transformer | 0 / 72 | 87 / 4.392 | 1 / 24 |

Innerhalb jedes Sampling-Seeds kam bei beiden Modellen
keine Fünfwortfolge in mehreren Fortsetzungen vor.
Damit trat die bei Greedy gemessene Konzentration auf
dieselbe Wortfolge im Sampling nicht auf. Die Kennzahlen
messen Vielfalt und exakte Erstwörter. Verständlichkeit
und Promptbezug wurden in diesem Vergleich nicht bewertet.

[Alle Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1024-seed17-paired-sampling.tsv)

## Kontexttausch bei Medium und Large

Medium bei Update 1.792 (Seed 91) und Large bei Update 1.024
(Seed 17) wurden auf denselben Fällen wie Small geprüft.
Für jeden Fall wird dieselbe Fortsetzung nach einem eigenen
und einem fremden Präfix aus demselben Testbuch bewertet.
Die letzten beiden Präfixtokens stimmen überein. Das Audit
bestätigte für jedes Modell dieselben 34 gerichteten Fälle
auf Buch 55 und 24 auf Buch 16, jeweils für 24 und 48
Präfixtokens und für vier und 16 Zielübergänge.

| Export | Buch 55, 4 Ziele | Buch 55, 16 Ziele | Buch 16, 4 Ziele | Buch 16, 16 Ziele |
| --- | ---: | ---: | ---: | ---: |
| Medium | +0,000758 | +0,000190 | −0,001723 | −0,000431 |
| Large | −0,002317 | −0,000579 | +0,001281 | +0,000320 |

Die Werte sind Mittelwerte aus Verlust mit fremdem Präfix
abzüglich Verlust mit eigenem Präfix in Nats pro Token.
Positive Werte begünstigen das eigene Präfix. Bei beiden
Modellen wechselte das Vorzeichen zwischen den Büchern.
Die protokollierten Einzelverluste bei 24 und 48 Tokens
stimmten auf neun Nachkommastellen überein. Der zusätzliche
Kontext zwischen diesen Längen brachte in dieser Stichprobe
keinen messbaren Vorteil. Die Checkpoints hatten
unterschiedliche Trainingsbudgets. Daraus lässt sich
kein allgemeiner Größeneffekt ableiten.

[Alle 464 Einzelmessungen](text-pilot-gutenberg-expanded-medium-large-context-swaps.tsv)

### Verständlichkeit der Large-Samplingfortsetzungen

Ein modellgestützter Durchgang bewertete acht Paare aus
Sampling-Seed 73 auf derselben Skala von 0 bis 2 wie bei
Small. Die acht Zielpositionen entsprechen der vor der
Small-Sichtung gewählten Stichprobe. Die Large-Paare
wurden mit Startwert 67 verblindet.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,125 | 0,000 | 1 | 0 | 7 |
| Zusammenhang | 0,125 | 0,000 | 1 | 0 | 7 |

Die beiden Teilbewertungen für NERVA bezogen sich auf
eine erkennbare Phrase und einen kurzen Promptanschluss
in unterschiedlichen Fällen. Keine Fortsetzung erreichte
die Höchstwertung. Diese acht Paare aus einem
Dekodierungs-Seed liefern keine unabhängige menschliche
Bewertung oder Aussage über andere Trainingsbudgets.

[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-large-update-1024-seed17-sampling-review.tsv)

## Small-Abschluss mit Trainingsseed 37

Der zweite Small-Lauf erreichte Update 16.384 und
8.388.608 Trainingsübergänge pro Modell. Beide Modelle
verwendeten Kontext 256 und dieselben gesampelten Fenster.
Die Tabelle vergleicht die letzten Trainingsstände.

| Trainingsseed | NERVA Buch 55 | Transformer Buch 55 | NERVA Buch 16 | Transformer Buch 16 |
| --- | ---: | ---: | ---: | ---: |
| 17 | 5,527758 | 5,287541 | 5,539038 | 5,362297 |
| 37 | 5,531597 | 5,292508 | 5,547901 | 5,350131 |

Der Transformer erreichte an diesem Trainingsbudget
in beiden Seeds auf beiden Testbüchern den niedrigeren
Verlust. Der NERVA-Validierungsverlust von Seed 37
betrug am Ende 5,664224. Das Validierungsbuch wählte
Update 15.360 mit 5,650323 Nats pro Token.
Die gepaarte Auswertung mit den bei Update 15.360
gespeicherten Referenzgewichten läuft separat.

### Small, Seed 37, am ausgewählten Validierungscheckpoint

Die Archivstände bei Update 15.360 wurden bei gleicher
Trainingsmenge von 7.864.320 Zielübergängen pro Modell
ohne weitere Updates ausgewertet.

| Modell | Buch 55 | Buch 16 | Greedy-Wiederholungen | Sampling-Wiederholungen |
| --- | ---: | ---: | ---: | ---: |
| NERVA Small | 5,465548 | 5,571668 | 150 / 1.464 | 18 / 1.464 |
| Transformer | 5,282284 | 5,400370 | 240 / 1.464 | 35 / 1.464 |

Beide Modelle verfehlten in beiden Dekodierungen
alle 24 erwarteten Erstwörter. Bei Greedy trat die
häufigste Fünfwortfolge von NERVA in 12 Fortsetzungen auf,
beim Transformer in acht. Im Sampling mit Seed 73
lagen die Werte bei eins und zwei. Der ausgewählte
NERVA-Checkpoint erzielte gegenüber dem letzten Stand
einen niedrigeren Verlust auf Buch 55 und einen höheren
auf Buch 16. Der Transformer blieb auf beiden Büchern
vorn.

[Greedy-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-15360-seed37-paired-greedy.tsv)
[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-small-update-15360-seed37-paired-sampling.tsv)

## Large-Fortsetzung auf 524.288 Trainingsübergänge

Der fortgesetzte Vergleich lädt das letzte Large-
Trainingsarchiv und das separate Transformer-Archiv
bei Update 1.024. Der Large-Trainingsstand wurde vor
dem Start bytegenau mit dem archivierten
Validierungskandidaten dieses Updates verglichen.
Das Ziel ist Update 2.048 mit 256 Zielübergängen pro
Update. NERVA und Transformer behalten ihre
Lernraten und Optimiererzustände. Beim NERVA-Arm
wird CUDA verwendet. Vorbereitet sind Archivpaare
alle 256 Updates. Das neue Budget entspricht dem
Medium-Messpunkt bei Update 1.024, weiterhin mit
unterschiedlichen Batchgrößen und Optimiererschritten.

Der Start verwendet die gleichen Trainingsbücher in
derselben Reihenfolge wie der zuvor ausgewertete
Large-Lauf. Nach Laden der Archive prüft der
Transformer-Trainer die Identität des Korpus und
setzt die Fensterfolge an der archivierten Updatezahl fort.

## Kontextgleiche Auswertung quantisierter Large-Exporte

`train_text --evaluate MODEL --eval-context=256 TEST...`
bewertet ein Inferenzarchiv über die vollständigen Testbücher
mit derselben Fenstereinteilung wie der Trainingsbericht.
Der Aufruf initialisiert keinen Transformer und benötigt
keinen Trainingskorpus. Am Small-Endstand mit Seed 37
reproduzierte er beide Verlustwerte und Zielzahlen exakt.

Für Large bei Update 1.024 wurden aus demselben FP32-
Archiv drei Varianten mit den vorhandenen Exportbefehlen
erstellt. Die kombinierte Variante quantisiert zuerst
Embedding und Ausgabekopf, danach die Synapsen.

| Archiv | Bytes |
| --- | ---: |
| FP32 | 95.027.558 |
| Embedding und Ausgabekopf in INT8 | 35.758.452 |
| Synapsen in INT8 | 94.371.368 |
| Beide INT8-Verfahren | 35.102.262 |

Die vollständige Verlustprüfung läuft mit Kontext 256
auf denselben zwei Testbüchern. Dateigröße und
Inferenzgeschwindigkeit werden getrennt gemessen.

Die Verlustmessung bewertete für alle vier Archive
dieselben 3.961 Ziele auf Buch 55 und 4.096 Ziele auf
Buch 16. Die Werte sind Nats pro Token.

| Archiv | Buch 55 | Buch 16 | Top-1-Treffer Buch 55 / Buch 16 |
| --- | ---: | ---: | ---: |
| FP32 | 6,791845243 | 6,728198737 | 216 / 234 |
| Embedding und Ausgabekopf in INT8 | 6,791635652 | 6,728157133 | 215 / 233 |
| Synapsen in INT8 | 6,791844183 | 6,728217036 | 216 / 234 |
| Beide INT8-Verfahren | 6,791634827 | 6,728176177 | 215 / 233 |

Die kombinierte Variante reduzierte die Dateigröße um
63,1 %. Auf beiden Büchern änderte sich der Verlust
um weniger als 0,000211 Nats pro Token. Die Zahl der
Top-1-Treffer sank um jeweils einen. Die Messung gilt
für diesen Checkpoint und belegt weder identische
Generierung noch einen Geschwindigkeitsgewinn.

### Generierungsdurchsatz der Large-Quantisierung

Der FP32- und der kombinierte INT8-Export generierten
mit 16 parallelen Anfragen dieselben 512 neuen Tokens
an Anzahl. Die zugehörigen 16 Startprompts waren
tokenidentisch. Gemessen wurde nacheinander unter
gleichzeitiger Trainingslast auf dem Ryzen 9 7900X
und der GeForce RTX 3060.

| Archiv | CPU, Tokens/s | CUDA, Tokens/s | CPU-Zeit für Vokabularprojektion | CUDA-Zeit für Vokabularprojektion |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 179,36 | 175,57 | 0,872 s | 0,918 s |
| Kombiniert INT8 | 92,96 | 92,55 | 3,226 s | 3,220 s |

CPU und CUDA erzeugten innerhalb jedes Archivtyps
dieselben Tokens wie seine jeweilige serielle CPU-Referenz.
Zwischen FP32 und INT8 wurde hier keine Tokengleichheit
geprüft. Der höhere Zeitbedarf der Vokabularprojektion
war der größte gemessene Unterschied. Der kleinere
Export erzielte damit im aktuellen Implementierungspfad
einen niedrigeren Durchsatz.

Die Projektion großer INT8-Ausgabeköpfe nutzt jetzt bis zu
vier CPU-Arbeiter für disjunkte Vokabularzeilen. Die
Akkumulationsreihenfolge innerhalb einer Zeile bleibt
gleich. Die vollständigen Verlusttabellen des
kombinierten INT8-Archivs blieben byteidentisch.

Bei demselben Large-Benchmark mit 16 parallelen Anfragen
stieg der Durchsatz von 92,96 auf 147,01 Tokens/s mit
CPU-Backbone und von 92,55 auf 150,58 Tokens/s mit
CUDA-Backbone. Die Zeit der Vokabularprojektion sank
von 3,226 s auf 1,158 s beziehungsweise von 3,220 s
auf 1,179 s. Die Projektion selbst läuft in beiden
Fällen auf der CPU. Die Messreihen liefen nacheinander
unter Trainingslast. Der FP32-Durchsatz der früheren
Messreihe blieb höher.

## Gedächtnis-Readouts auf dem trainierten Medium-Backbone

Der Kontexttausch bei Medium und Large zeigte keinen
stabilen Vorteil des passenden Präfixes. Die laufende
Folgeprobe wiederholt deshalb den gefrorenen
Small-Readout-Vergleich auf dem Medium-Archiv bei
Update 2.048 mit Seed 91 und vollständigem
Validierungsverlust 5,878657 Nats pro Token.

Alle drei Arme beginnen mit demselben Trainingsarchiv.
Sie verwenden 128 Updates mit je zwei Fenstern,
256 Warm-Präfixtokens und 256 vorhergesagten Tokens
pro Fenster. Die Reihenfolge der 26 Trainingsbücher,
die Lernfenster und die beiden Testbücher stimmen
überein. Verglichen werden die Nullmix-Kontrolle,
Mehrskalen-Gedächtnis und projizierter assoziativer
Speicher. Beide aktiven Readouts verwenden Mischanteil
0,15. Der bestehende Pfad hält Embedding, Backbone
und Topologie fest. Die Probe ändert die laufende
Größenreihe nicht.

Das Basismodell und die exportierten Readouts werden
auf den gleichen Zielpositionen mit 16, 256 und
2.048 Historientokens geprüft. Die Auswertung mit
abgeschaltetem Readout verwendet jeweils das gleiche
trainierte Archiv. So lässt sich der Einfluss des
aktuellen Readouts vom Nachtraining der gemeinsamen
Vokabularprojektion unterscheiden.

### Medium-Basisvergleich bei Update 2.048

Das gepaarte Archiv von Seed 91 wurde vor dem
Gedächtnis-Nachtraining ohne weitere Updates ausgewertet.
Beide Modelle hatten 1.048.576 Trainingsübergänge
verarbeitet.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,716652 | 5,798289 |
| Transformer | 5,752199 | 5,840535 |
| Bigramm | 6,021248 | 6,101106 |

Beide Modelle verbesserten ihren Testverlust gegenüber
Update 1.792. NERVA lag auf beiden Büchern weiterhin
unter dem Transformer-Verlust. Im Sampling mit Seed 73
traf der Transformer eines der 24 erwarteten Erstwörter,
NERVA keines. NERVA hatte 21 wiederholte Zeichen-
Vierergruppen gegenüber 30 beim Transformer, jeweils
von 1.464. Beide Modelle teilten keine Fünfwortfolge
über verschiedene Fortsetzungen.

Der Basisexport erzielte auf den 64 Zielpositionen
je Buch bei 16, 256 und 2.048 Historientokens dieselben
protokollierten Verluste (5,814941108 und 5,903955340).
Diese zuletzt genannten Werte gelten für die Stichprobe
zur Historienlänge, die Tabelle für die vollständigen
Testbücher.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-2048-seed91-paired-sampling.tsv)

### Vokabularprojektion beim Einfrieren des Backbones

Beim Readout-Training mit eingefrorenem Backbone werden
jetzt zunächst nur die benötigten Merkmale erzeugt.
Die Vokabularprojektion erfolgt erst nach dem Mischen
des Readouts und nur für überwachte Positionen. Damit
entfallen die Projektionen des Warm-Präfixes und die
unverwendeten Backbone-Logits des aktiven Readouts.

Ein gepaarter CPU-Check führte für jeden der drei
Medium-Arme dasselbe einzelne Update ab dem
Checkpoint 2.048 aus. Die Modellarchive und
protokollierten Verluste blieben byteidentisch
beziehungsweise numerisch gleich.

| Arm | Vorher | Mit späterer Projektion |
| --- | ---: | ---: |
| Nullmix | 2,294 s | 1,812 s |
| Mehrskalen-Gedächtnis | 3,625 s | 1,899 s |
| Assoziativer Speicher | 4,374 s | 2,261 s |

Die Zeiten stammen aus jeweils einem Update unter
Hintergrundlast. Der bereits gestartete vollständige
Trainingsvergleich verwendet den ursprünglichen Build.

### Ergebnis des Medium-Gedächtnisvergleichs

Alle drei Arme trainierten 65.536 zusätzliche Zielübergänge.
Die Evaluation bestätigte identische Ergebnisse vor und
nach dem Laden der Exporte.

| Variante | Validierung | Buch 55 | Buch 16 |
| --- | ---: | ---: | ---: |
| Medium-Basisexport | 5,878657 | 5,716652 | 5,798289 |
| Nullmix | 5,846366 | 5,676593 | 5,771598 |
| Mehrskalen-Gedächtnis | 5,834281 | 5,673231 | 5,758895 |
| Assoziativer Speicher | 5,833204 | 5,670233 | 5,758240 |

Beide Readouts verbesserten den Verlust gegenüber der
Nullmix-Kontrolle. Auf den festen Historien-Zielpositionen
verbesserte längere Historie den Verlust jedoch nicht
konsistent. Beim Mehrskalen-Readout änderte sich der
Verlust von 16 auf 256 Historientokens um +0,000025
und −0,000014. Beim assoziativen Readout stieg er um
0,002293 und 0,002580. Die langsame Mehrskalen-
Retention sank von 0,99 auf 0,7017424. Der
Verlustvorsprung der Readouts über ganze Testbücher
zeigt daher keinen Vorteil für die längeren Historien
dieser Stichprobe.

Der nachfolgende Vergleich hält die langsame Retention
bei 0,99 beziehungsweise 0,999 fest und wiederholt den
adaptiven Arm mit demselben Build. Die neue Untergrenze
`--min-slow-retention` erlaubt zusammen mit der bisherigen
Obergrenze eine feste Retention der langsamen Skala.
Die schnelle Skala und die Vokabularprojektion bleiben
in diesen Versuchen trainierbar.

[42 gepaarte Historienmessungen](text-pilot-gutenberg-expanded-medium-frozen-readouts-2048-horizons.tsv)

### Sitzungsbasierte Generierung aus einem Inferenzexport

`nerva-token generate-session MODEL COUNT` verarbeitet
Eingabezeilen als aufeinanderfolgende Tokenabschnitte.
Pro Zeile erzeugt der Befehl genau `COUNT` zusätzliche
Tokens und gibt nur diesen neuen Text aus. Er hält
Graph- und Readout-Zustand zwischen den Aufrufen
im Speicher. Die Zeile `:reset` setzt die Sitzung
zurück. `--archived-readout` aktiviert das mit
einem deklarativen Archiv gespeicherte Readout.

```sh
printf '%s\n' 'there was once ' ' and then ' ':reset' 'there was once ' |
  nerva-token generate-session "$MEDIUM_READOUT" 16 --archived-readout
```

Die Tokenisierung erfolgt pro Eingabeabschnitt. Der
Test vergleicht eine Fortsetzung über 260 erzeugte
Tokens in mehreren Befehlen mit der einmaligen
Generierung derselben Tokenfolge. Anschließendes
Anhängen und Zurücksetzen stimmen ebenfalls mit
der jeweiligen Einzelgenerierung überein. Bei einem
geladenen Medium-Gedächtnisarchiv stimmten die erste
Ausgabe und ihre Wiederholung nach `:reset` mit
der direkten Greedy-Generierung überein.

### Medium mit adaptiver und fester langsamer Retention

Alle drei Arme verarbeiteten dieselben zusätzlichen
65.536 Trainingsübergänge. Der adaptive Lauf mit
späterer Projektion reproduzierte das frühere
Medium-Archiv und beide Historientabellen bytegenau.
Die Trainingszeit sank in dieser Wiederholung unter
Hintergrundlast von 457,023 s auf 267,797 s.

| Langsame Retention | Validierung | Buch 55 | Buch 16 | Historie 16 → 2.048, Buch 55 | Historie 16 → 2.048, Buch 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptiv, Endwert 0,7017424 | 5,834281 | 5,673231 | 5,758895 | +0,000025 | −0,000014 |
| Fest bei 0,99 | 5,830407 | 5,670761 | 5,757575 | +0,010899 | −0,006173 |
| Fest bei 0,999 | 5,830665 | 5,670486 | 5,757253 | +0,014476 | −0,002982 |

Die feste Retention von 0,99 erreichte den niedrigsten
Validierungsverlust. Die Zeilen für die Historienänderung
geben den Verlust bei 2.048 abzüglich des Verlusts bei
16 Historientokens auf denselben 64 Zielen pro Buch an.
Mit fester Retention änderte längere Historie den Verlust
stärker. Der Effekt war auf Buch 55 ungünstig und auf
Buch 16 günstig. Beide festen Varianten verbesserten
die vollständigen Testverluste gegenüber dem adaptiven
Arm. Der Richtungseffekt auf der Historienstichprobe
zeigt, dass länger wirksamer Zustand sowohl nützliche
als auch störende Information erhalten kann.
Die Versuchsreihe verwendet einen Trainingsseed.

[36 Historienmessungen mit Readout-Kontrollen](text-pilot-gutenberg-expanded-medium-fixed-retention-2048-horizons.tsv)

### Generierung mit und ohne das trainierte Medium-Gedächtnis

Der gepaarte Archivvergleich akzeptiert jetzt
`--generation-only --reference-readout=archived` für das
gespeicherte Readout und `--reference-readout=backbone`
für denselben Export ohne dieses Readout. Der
Transformer bleibt in beiden Aufrufen unverändert.
Die Option ist auf reine Generierungsvergleiche beschränkt.

Verglichen wurde die per Validierung gewählte feste
Retention 0,99 mit und ohne Mehrskalen-Gedächtnis.
Beide NERVA-Arme verwenden dieselben nachtrainierten
Gewichte. Der Transformer-Referenzstand stammt aus
Update 2.048 vor den zusätzlichen 65.536 Übergängen
des NERVA-Readout-Trainings. Diese Referenz dient zur
Einordnung. Die Speicherablation ist der Vergleich
zwischen den beiden NERVA-Armen.

| Variante | Greedy: häufigste Fünfwortfolge | Greedy: wiederholte Zeichen-Vierergruppen | Sampling: wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: |
| NERVA mit Gedächtnis | 24 / 24 | 185 / 1.464 | 25 / 1.464 |
| Derselbe Export ohne Gedächtnis | 20 / 24 | 155 / 1.464 | 32 / 1.464 |
| Transformer | 21 / 24 | 307 / 1.464 | 30 / 1.464 |

Das Gedächtnis veränderte 20 der 24 Greedy-Fortsetzungen
und alle 24 Fortsetzungen mit Sampling-Seed 73.
Bei Greedy konzentrierten sich die Fortsetzungen
mit Gedächtnis stärker auf eine gemeinsame Wortfolge.
In der Sampling-Reihe erreichte bei allen drei
Varianten jede Fünfwortfolge höchstens eine Fortsetzung.
Beide NERVA-Arme trafen in keiner Dekodierung das
erwartete erste Wort, der Transformer jeweils einmal.
Die Transformer-Ausgaben waren in beiden
Archivaufrufen exakt gleich.

[Greedy-Fortsetzungen](text-pilot-gutenberg-expanded-medium-fixed-099-update-2048-greedy.tsv)
[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-fixed-099-update-2048-sampling.tsv)

### Verblindete Medium-Gedächtnisablation

Die Stichprobe verwendet dieselben acht vorab
ausgewählten Zielpositionen wie die Small- und
Large-Bewertungen. Verglichen wurden die Sampling-
Ausgaben von Seed 73 aus demselben NERVA-Archiv
mit und ohne Readout. Die Reihenfolge und Seiten
wurden mit Startwert 91 gemischt und erst nach
der modellgestützten Bewertung aufgelöst.
Für den vorhandenen Bewertungshelfer wurden
`memory` und `backbone` auf dessen zwei
Eingabelabels `nerva` und `transformer` abgebildet.
Die Stichprobe enthält keine Transformer-Ausgaben.

| Merkmal | Mit Gedächtnis | Ohne Gedächtnis | Vorteil mit | Vorteil ohne | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,125 | 0,250 | 0 | 1 | 7 |
| Zusammenhang | 0,125 | 0,125 | 1 | 1 | 6 |

Keine Fortsetzung erhielt in einem Merkmal die
Höchstwertung. Einzelne brauchbare Fragmente und
kurze Promptanschlüsse traten in beiden Armen auf.
Die Stichprobe zeigt keinen Vorteil des gespeicherten
Readouts für die bewertete Sprachqualität. Sie
verwendet einen Trainingsseed, einen Sampling-Seed
und einen modellgestützten Bewertungsdurchgang.

[Ausgefüllter Bewertungsbogen](text-pilot-gutenberg-expanded-medium-fixed-099-update-2048-sampling-review.tsv)

## Medium-Replikation bei 1.536 Updates

Der zweite Trainingsseed 37 erreichte 786.432
Trainingsübergänge pro Modell. Der vollständige
NERVA-Validierungsverlust betrug 5,956091 Nats pro
Token. Beide Archive wurden ohne weitere Updates
auf denselben Testbüchern wie Seed 91 ausgewertet.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,885444 | 5,836785 |
| Transformer | 5,869777 | 5,895872 |
| Bigramm | 6,021248 | 6,101106 |

NERVA lag in beiden Trainingsseeds auf Buch 16 vorn.
Auf Buch 55 wechselte der Vorsprung zwischen den
Seeds. Beide trainierten Modelle lagen bei beiden
Seeds und beiden Büchern vor der Bigramm-Referenz.
Mit Sampling-Seed 73 traf bei Seed 37 keines der
Modelle eines der 24 erwarteten Erstwörter.
NERVA wiederholte 30 und der Transformer 36 von
jeweils 1.464 Zeichen-Vierergruppen. Die Replikation
läuft bis Update 1.792 weiter.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1536-seed37-paired-sampling.tsv)

Die sitzungsbasierte Generierung unterstützt jetzt auch
`--sample-seed`, `--temperature` und `--repetition-penalty`.
Sie hält den Zufallszustand und das begrenzte Fenster
der zuletzt eingegebenen und erzeugten Tokens über
die angeforderten Abschnitte hinweg. `:reset` setzt
beide zusammen mit dem neuronalen Zustand zurück.
Ein Test mit aktivem Sampling und Wiederholungskosten
reproduzierte dieselben 260 Tokens aus mehreren
Abschnitten und nach dem Reset. Am geladenen
Medium-Archiv wurde auch die getrennte, unabhängige
Verarbeitung mit `generate-stream` erneut geprüft.

## CUDA-Eingabegradienten mit zeilenweisem Gewichtsformat

Der Large-Updatebenchmark startete erneut aus demselben
Trainingsarchiv bei Update 512. Das zeitliche Bündeln
der Gewichtsgradienten in Gruppen von 32 Schritten
reproduzierte Modell- und Trainingsarchiv bytegenau.
Es verbesserte die Updatezeit jedoch nicht. Der
CUDA-Median lag mit zwei Fenstern bei 7,406 s
gegenüber 7,408 s, mit vier bei 12,609 s gegenüber
11,516 s. Der Standardpfad verwendet weiterhin die
ursprüngliche Akkumulation der Gewichtsgradienten.

Für die Eingabegradienten wurde separat die
Gewichtsmatrix in Zeilenform auf dem Gerät
bereitgestellt. Benachbarte Threads lesen dadurch
benachbarte Gewichte. Die Vorwärtsprojektion nutzt
weiterhin die transponierte Matrix. Die zusätzliche
Darstellung belegt den Speicher einer weiteren Kopie
der Gewichtsmatrix auf der GPU.

Im Zweifenster-Benchmark lag der Median ohne zeitliche
Bündelung bei 6,675 s auf CUDA und 6,812 s auf CPU.
Der CUDA-Ausgangswert derselben Versuchsreihe war
7,408 s. Jede Messung umfasst drei Updates bei
Hintergrundlast. Der protokollierte Verlust blieb
6,332310677. Beide Archive eines gepaarten Large-
Updates blieben byteidentisch. Alle 13 ausgeführten
CUDA-Integrationstests des Frameworks bestanden.

### CUDA-Projektion für ein Large-Trainingsfenster

Mit der zeilenweisen Gewichtsstruktur wurde die CUDA-
Projektion beim einzelnen 256-Token-Fenster erneut
geprüft. Drei gepaarte CPU/CUDA-Updates je Variante
starteten jeweils aus dem gleichen Large-Archiv bei
Update 512 und verwendeten dasselbe Buchfenster.

| Pfad | CPU-Median | CUDA-Median | CUDA-Durchsatz |
| --- | ---: | ---: | ---: |
| Einzelnes Fenster, parallele Host-Projektion | 6,301 s | 5,263 s | 48,64 Ziele/s |
| Einzelnes Fenster, CUDA-Projektion | 6,110 s | 3,752 s | 68,23 Ziele/s |

Beide CUDA-Pfade erzeugten beim gepaarten Archivcheck
byteidentische Modell- und Trainingsarchive bei
5,693399906 Nats pro Token. Die CUDA-Projektion
wird für geeignete große FP32-Köpfe daher auch mit
einer Spur verwendet. Gemessen wurde unter laufender
Hintergrundlast. Der bereits gestartete Large-Lauf
verwendet bis zum nächsten Prozessstart den Build,
mit dem er begonnen hat.

## Medium-Replikation bei 1.792 Updates

Bei 917.504 Trainingsübergängen pro Modell erreichte
Seed 37 den vollständigen Validierungsverlust
5,897406 Nats pro Token. Dieser letzte Stand wurde
auch vom Validierungsbuch gewählt.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,799702 | 5,821715 |
| Transformer | 5,813083 | 5,869351 |
| Bigramm | 6,021248 | 6,101106 |

Bei diesem Budget lag NERVA in beiden Seeds auf
beiden Testbüchern vor der jeweiligen Referenz.
Seed 37 bestätigte damit den Richtungseffekt auf
Buch 55 erst am längeren Trainingsstand. Im
Sampling mit Seed 73 verfehlten beide Modelle
alle 24 erwarteten Erstwörter. NERVA wiederholte
25 von 1.464 Zeichen-Vierergruppen, der Transformer
36. Eine geteilte Fünfwortfolge über mehrere
Fortsetzungen trat in diesem Vergleich bei keinem
Modell auf.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-1792-seed37-paired-sampling.tsv)

### Übergabe der Large-Fortsetzung bei Update 1.280

Für die größere Projektion mit einem Fenster wechselte
der gepaarte Large-Lauf an einem gespeicherten
Archivpaar zum neueren CUDA-Build. Der wiederhergestellte
NERVA-Kandidat bei Update 1.280 reproduzierte
Modell- und Trainingsarchiv bytegenau. Der
vollständige Validierungsverlust betrug unverändert
6,695821608. Nach dem Wiederladen beider Archive
und dem ausgeführten NERVA-Update 1.281 wurde der
frühere Prozess beendet. Der alte Standort enthält
weiterhin beide Archive. Die Fensterfolge, Lernraten
und das Ziel von Update 2.048 bleiben für die
Fortsetzung gleich.

### Large-Zwischenstand bei 327.680 Trainingsübergängen

Beide Large-Archive von Seed 17 wurden bei Update 1.280
ohne weitere Updates ausgewertet. Das vollständige
NERVA-Validierungsbuch ergab 6,695822 Nats pro Token.

| Modell | Buch 55, 1.024 | Buch 55, 1.280 | Buch 16, 1.024 | Buch 16, 1.280 |
| --- | ---: | ---: | ---: | ---: |
| NERVA Large | 6,791845 | 6,640169 | 6,728199 | 6,601074 |
| Transformer | 6,449754 | 6,241544 | 6,446758 | 6,268553 |
| Bigramm | 6,021248 | 6,021248 | 6,101106 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf beiden
Testbüchern. NERVA blieb hinter dem Transformer und
beide blieben hinter der Bigramm-Referenz. Im Sampling
mit Seed 73 verfehlten beide alle 24 erwarteten
Erstwörter. NERVA wiederholte 30 und der Transformer
21 von 1.464 Zeichen-Vierergruppen. Keines der
beiden Modelle verwendete eine Fünfwortfolge über
mehrere Fortsetzungen hinweg.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1280-seed17-paired-sampling.tsv)

## Wiederholungskosten im gepaarten Medium-Vergleich

Die gespeicherten Medium- und Transformer-Archive von
Trainingsseed 91 bei Update 2.048 wurden mit und ohne
Wiederholungskosten auf denselben 24 unbekannten Prompts
ausgewertet. Verwendet wurden die Sampling-Seeds 73,
149 und 243, Temperatur 0,8 und Top-p 1.
`--compare-repetition-penalty=1.2` verwendet denselben
Faktor und dieselben letzten 24 Tokens in beiden Modellen.
Das Audit hält Faktor und Fenster fest und weist eine
Vermischung verschiedener Sampling-Einstellungen ab.

| Modell und Dekodierung | Exakte Erstwörter | Zeichen-Vierergruppen mit Wiederholungen | Wörter aus dem Trainingslexikon / vollständige Wörter |
| --- | ---: | ---: | ---: |
| NERVA ohne Zusatzkosten | 0 / 72 | 80 / 4.392 | 671 / 759 |
| NERVA mit Faktor 1,2 | 1 / 72 | 65 / 4.392 | 671 / 759 |
| Transformer ohne Zusatzkosten | 3 / 72 | 72 / 4.392 | 682 / 776 |
| Transformer mit Faktor 1,2 | 1 / 72 | 54 / 4.392 | 693 / 771 |

Die Wiederholungszahlen sanken in beiden Modellen.
Im verblindeten Vergleich von acht NERVA-Paaren mit
Sampling-Seed 73 hatte jede Dekodierung einmal höhere
Verständlichkeit. Sechs Paare waren gleichauf. Der
Zusammenhang war bei allen acht Paaren gleich bewertet.
Keine Fortsetzung erhielt in einem Merkmal die
Höchstwertung. Diese modellgestützte Stichprobe zeigt
keinen Qualitätsgewinn durch die Dekodierungsänderung.
Die unveränderte Dekodierung reproduzierte für Seed 73
alle früheren Promptzeilen exakt.

[Ohne Zusatzkosten](text-pilot-gutenberg-expanded-medium-update-2048-decoding-plain.tsv)
[Mit Faktor 1,2](text-pilot-gutenberg-expanded-medium-update-2048-decoding-penalty-12.tsv)
[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-2048-decoding-review-blinded.tsv)

### Kontrolle für die Historie während des Readout-Trainings

Zwei zusätzliche Medium-Arme verarbeiten dieselben
Zielübergänge wie die bisherigen Warm-Präfix-Arme
bei festem Backbone. Der kalte Arm startet am
überwachten Teilfenster mit zurückgesetztem Zustand.
Er verwirft jeweils die 256 früheren Eingaben.
Stichprobenfolge, Nenner des Trainingsverlusts,
Korpus, Updatezahl und Anfangsgewichte bleiben
gleich. Verglichen werden Nullmix und das
Mehrskalen-Readout mit fester langsamer Retention
0,99. Die Nullmix-Kontrolle erfasst den Einfluss
des Präfixes auf den Backbone-Zustand ohne
zusätzlichen Speicher.

Die Auswertung prüft dieselben festen Testziele
mit 16, 256 und 2.048 Historientokens, jeweils mit
aktiviertem und deaktiviertem Readout. Damit ist
der Zustandsunterschied während des Trainings eine
explizite Versuchsvariable.

### Ergebnis der gepaarten Medium-Präfixkontrolle

Alle vier Arme trainierten 128 Updates mit jeweils
512 Zielübergängen pro Update. Die Testtabellen aus
den Läufen umfassen 3.961 Vorhersagen für Buch 55
und 4.096 für Buch 16. Angegeben sind Nats pro Token.

| Trainingspräfix | Readout | Buch 55 | Buch 16 |
| --- | --- | ---: | ---: |
| Warm | Nullmix | 5,676593 | 5,771598 |
| Kalt | Nullmix | 5,676650 | 5,771164 |
| Warm | Mehrskalen, 0,99 | 5,670761 | 5,757575 |
| Kalt | Mehrskalen, 0,99 | 5,671100 | 5,756104 |

Das Mehrskalen-Readout senkte den Verlust in beiden
Büchern auch nach Training mit kaltem Präfix. Das
Trainingspräfix selbst verschob den Verlust in
entgegengesetzte Richtungen. Der Unterschied blieb
in beiden Büchern unter 0,0015 Nats pro Token.

Auf je 64 festen Testzielen pro Buch ergab die
Verlängerung der Historie von 16 auf 2.048 Tokens
beim kalten Mehrskalen-Arm 5,828391 → 5,840976
für Buch 55 und 5,852676 → 5,848024 für Buch 16.
Beim warmen Arm war die Richtung jeweils gleich.
Bei deaktiviertem Readout blieben die protokollierten
Verluste beider Arme über alle drei Historienlängen
konstant. Die Präfixkontrolle stützt damit einen
Readout-Effekt in diesem Lauf. Der Nutzen der längeren
Historie blieb auf diesem Testausschnitt buchabhängig.

### CUDA-Vokabularprojektion für gepackte Greedy-Generierung

Der gepackte FP32-Pfad lädt die Vokabulargewichte
einmal pro Aufruf in die vorhandene CUDA-Projektion.
Kleine Projektionen, kurze Aufrufe und quantisierte
Modelle behalten ihren bisherigen Pfad. Die
Greedy-Auswahl läuft weiter auf dem Host.

Der direkte A/B-Test nutzte denselben Large-Checkpoint
bei Update 1.024, 16 Prompts mit je zwölf Tokens
und je 32 generierte Tokens. Der Gesamtdurchsatz
enthält den Aufbau der Projektion.

| Build | CPU Tokens/s | CUDA Tokens/s | CUDA-Projektionszeit, ms |
| --- | ---: | ---: | ---: |
| Vorher | 203,76 | 205,96 | 791,676 |
| CUDA-Projektion | 209,02 | 289,77 | 36,395 |

Die CPU- und CUDA-Fortsetzungen hatten in beiden
Builds keine Tokenabweichungen. Der CUDA-Durchsatz
stieg in diesem sequenziellen A/B-Test unter
Hintergrundlast um rund 41 %. Die Komponentenzeit
enthält die wiederholten Projektionen mit Transfers
und Greedy-Auswahl. Der einmalige Gewichts-Upload
ist nur in der Gesamtzeit enthalten.

### Large-Generierungsprofil mit vier und acht Spuren

Der A/B-Test am gleichen FP32-Checkpoint wurde mit
vier und acht gleichzeitig verarbeiteten Anfragen
wiederholt. Jede Messung umfasste weiterhin 16 Prompts
und 512 generierte Tokens. Alle Varianten reproduzierten
die Tokenfolgen der seriellen CPU-Referenz exakt.

| Spuren | CPU vorher | CPU im neuen Build | CUDA vorher | CUDA mit Projektion |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 194,90 | 192,45 | 195,50 | 253,73 |
| 8 | 198,74 | 201,02 | 201,14 | 276,88 |

Die Angaben sind Tokens pro Sekunde. Der Gewinn
gegenüber dem bisherigen CUDA-Pfad betrug etwa
30 % bei vier und 38 % bei acht Spuren. Gemessen
wurde sequenziell unter Hintergrundlast.

### Medium-Basisvergleich bei Update 2.816

Am gespeicherten Stand von Seed 91 hatten beide
Modelle 1.441.792 Trainingsübergänge verarbeitet.
Für die Auswertung wurden die gepaarten Archive
geladen und keine weiteren Updates durchgeführt.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,629962 | 5,696512 |
| Transformer | 5,684217 | 5,743562 |
| Bigramm | 6,021248 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf
beiden Testbüchern gegenüber Update 2.048. Der
NERVA-Verlust blieb auf beiden Büchern niedriger.
Dieser Zwischenstand stammt aus einem Seed. Die
24 Sampling-Fortsetzungen wurden erzeugt, aber
für diesen Messpunkt noch nicht blind bewertet.

### Sampling-Qualität von Medium bei Update 2.816

Dieselben 24 unbekannten Prompts wurden mit drei
Sampling-Seeds (73, 107, 131), Temperatur 0,8 und
Top-p 1 geprüft. NERVA traf null der 72 erwarteten
Erstwörter, der Transformer zwei. NERVA wiederholte
62 von 4.392 Zeichen-Vierergruppen, der Transformer
89. Innerhalb eines Seeds teilten bei beiden Modellen
keine zwei Fortsetzungen eine Fünfwortfolge.

Ein Codex-Durchgang bewertete acht Paare mit
verdeckter Modellzuordnung auf der Skala 0 bis 2.
Je zwei Paare pro Buch und Sampling-Seed 107 und 131
wurden mit Startwert 243 ausgewählt und mit
Startwert 41 für die Bewertung gemischt.

| Merkmal | NERVA, Mittelwert | Transformer, Mittelwert | Vorteil NERVA | Vorteil Transformer | Gleichstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verständlichkeit | 0,50 | 0,00 | 4 | 0 | 4 |
| Zusammenhang | 0,00 | 0,00 | 0 | 0 | 8 |

Vier NERVA-Ausgaben enthielten verständliche
Teilpassagen. Keine der 16 bewerteten Fortsetzungen
erhielt einen Punkt für Zusammenhang. Das Ergebnis
beschreibt eine kleine Stichprobe aus einem
Trainingsseed und einer einzelnen Bewertung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-2816-seed91-paired-sampling.tsv)
[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-2816-seed91-blind-review.tsv)

### Zweiter Trainingsseed bei gleichem Medium-Budget

Der gepaarte Seed-37-Lauf setzt die NERVA- und
Transformer-Archive von Update 1.792 bis Update 2.816
fort. Damit lässt sich der jüngste Seed-91-Vergleich
bei 1.441.792 Übergängen pro Modell replizieren.
Trainingskorpus, Reihenfolge der Zusatzdokumente,
Kontextlängen, Lernraten und Vorhersagebudget pro
Update entsprechen dem Seed-91-Lauf.

Beide Archive meldeten die Wiederaufnahme bei
Update 1.792. Der vollständige NERVA-Validierungsverlust
stimmte mit dem ursprünglichen Checkpoint überein
(5,897405676). Der neue Lauf protokollierte Update
1.793 auf CUDA. Die ursprünglichen Archive bleiben
als Wiederaufnahmepunkt im bisherigen Laufverzeichnis.
Der neue Lauf speichert seine Konfiguration,
Zwischenstände und das Journal getrennt unter
`medium-cuda-2816-37.yiuny4bo` im Messverzeichnis.

### CUDA-Greedy-Projektion mit einem Gewichtslayout

Die gepackte FP32-Generierung verwendet die
Vorwärtsprojektion aus NERVA `4d05e47`. Sie hält
nur das für die Vorwärtsrechnung transponierte
Gewichtslayout auf der GPU. Damit entfällt für
diese Inferenzprojektion ein Puffer von vier Bytes
pro Vokabulargewicht und dessen einmaliger Upload.
Die Trainingsprojektion behält beide Layouts.

Im A/B-Test am Large-Checkpoint bei Update 1.024
wurden 16 Anfragen mit vier Spuren und insgesamt
512 generierten Tokens verarbeitet. Der CUDA-
Durchsatz betrug 243,07 Tokens/s mit beiden
Layouts und 238,90 Tokens/s mit einem Layout.
Die Tokenfolgen stimmten in beiden Builds exakt
mit der seriellen CPU-Referenz überein. Dieser
Test zeigt keinen Durchsatzgewinn. Erfasst ist
die Reduktion des Projektionspuffers anhand
der Allokationen im Code, keine Messung des
gesamten GPU-Spitzenspeichers.

### Medium-Basisvergleich bei Update 3.072

Beide Archive von Seed 91 wurden nach 1.572.864
Trainingsübergängen pro Modell ohne weitere
Updates ausgewertet.

| Modell | Buch 55 | Buch 16 |
| --- | ---: | ---: |
| NERVA Medium | 5,592332 | 5,676171 |
| Transformer | 5,648467 | 5,755345 |
| Bigramm | 6,021248 | 6,101106 |

NERVA verbesserte sich in beiden Büchern gegenüber
Update 2.816. Der Transformer verbesserte sich
auf Buch 55 und verlor auf Buch 16 leicht.
Bei Sampling-Seed 73 traf NERVA eines der 24
erwarteten Erstwörter, der Transformer keines.
NERVA wiederholte 40 von 1.464 Zeichen-Vierergruppen,
der Transformer 23. Keine Fünfwortfolge kam in
mehreren Fortsetzungen desselben Modells vor.
Die Zählwerte ersetzen keine Bewertung von
Verständlichkeit und Zusammenhang.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-3072-seed91-paired-sampling.tsv)

### Gepaarte Zwischenauswertung starten

Bei Large-Update 1.536 wurde der erste Auswertungsstart
durch die Zeile `full_validation_update=1536` ausgelöst,
bevor das Transformer-Archiv vorlag. Die Auswertung
brach beim Öffnen ab. Das Trainingspaar lief weiter.
Das folgende Werkzeug prüft den nummerierten
Transformer-Checkpoint-Eintrag und beide Archivpfade
vor dem Start. Es bewahrt bestehende Auswertungslogs
und setzt ein JSON-Argumentarray voraus, wie es bei den
Medium- und Large-Läufen gespeichert ist.

```sh
python3 -B docs/benchmarks/tools/prose_paired_checkpoint.py \
  "$RUN/evaluation-1536.command.json" "$RUN/run.log" \
  "$RUN/evaluation-1536-retry.log" --step 1536 --wait-seconds 600
```

Wenn Vorschau und vollständige Auswertung des ersten
Testbuchs genau dieselben Tokenfenster verwenden,
übernimmt der Trainings-CLI die bereits berechneten
Verluste beider Modelle. Bei anderen Fenstern wird
das vollständige Buch weiterhin separat bewertet.
Beim wiederholten Medium-Audit bei Update 3.072
stimmten beide Vorschauverluste, beide vollständigen
Testbuchzeilen und alle 24 Fortsetzungspaare exakt
mit dem früheren Lauf überein.

### Large-Zwischenstand bei 393.216 Trainingsübergängen

Die gepaarten Large-Archive von Seed 17 bei Update
1.536 wurden auf denselben vollständigen Testbüchern
wie bei Update 1.280 ohne weitere Updates bewertet.

| Modell | Buch 55, 1.280 | Buch 55, 1.536 | Buch 16, 1.280 | Buch 16, 1.536 |
| --- | ---: | ---: | ---: | ---: |
| NERVA Large | 6,640169 | 6,531470 | 6,601074 | 6,484826 |
| Transformer | 6,241544 | 6,166420 | 6,268553 | 6,145131 |
| Bigramm | 6,021248 | 6,021248 | 6,101106 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf
beiden Büchern. Die Reihenfolge blieb erhalten.
Mit Sampling-Seed 73 traf keines der Modelle das
erwartete Erstwort in den 24 Prompts. NERVA
wiederholte 29 von 1.464 Zeichen-Vierergruppen,
der Transformer 15. Eine Fünfwortfolge kam bei
NERVA in zwei Fortsetzungen vor, beim Transformer
keine in mehr als einer. Die Ausgaben dieses
Messpunkts wurden nicht verblindet bewertet.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1536-seed17-paired-sampling.tsv)

### Verblindete Stichprobe für Large bei Update 1.536

Ein Codex-Durchgang bewertete acht Paare aus
Sampling-Seed 73 mit verdeckter Modellzuordnung.
Pro Testbuch wurden vier Prompts mit Startwert 243
gezogen. Die Ausgaben wurden mit Startwert 41 für
die Bewertung gemischt. Alle 16 Fortsetzungen
erhielten auf der Skala von 0 bis 2 jeweils null
Punkte für Verständlichkeit und Zusammenhang.
Die Stichprobe umfasst einen Trainingsseed,
einen Sampling-Seed und eine Bewertung.

[Bewertungsbogen](text-pilot-gutenberg-expanded-large-update-1536-seed17-blind-review.tsv)

### Medium-Replikation bei Update 2.048

Bei 1.048.576 Trainingsübergängen pro Modell
erzielte auch Seed 37 niedrigere Testverluste
als der zugehörige Transformer.

| Trainingsseed | Buch 55, NERVA | Buch 55, Transformer | Buch 16, NERVA | Buch 16, Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 5,727965 | 5,761152 | 5,779830 | 5,848166 |
| 91 | 5,716652 | 5,752199 | 5,798289 | 5,840535 |

Seed 37 bestätigte damit die Richtung auf beiden
Testbüchern bei demselben Budget. Bei Sampling-Seed 73
traf keines der Modelle das erwartete Erstwort in
den 24 Prompts. NERVA wiederholte 31 von 1.464
Zeichen-Vierergruppen, der Transformer 14. Bei
keinem Modell kam dieselbe Fünfwortfolge in mehreren
Fortsetzungen vor.

[Sampling-Fortsetzungen für Seed 37](text-pilot-gutenberg-expanded-medium-update-2048-seed37-paired-sampling.tsv)

Am Trainingsendpunkt schreibt der Trainer den
Transformer unter dem unnummerierten Zielpfad.
Für diesen Fall prüft `--final` den publizierten
Zielpfad und den vollständigen Validierungsstand
des angeforderten Updates. Die gespeicherte
Kommandozeile muss `--paired-evaluation-only`
enthalten. Der Rust-Trainer weist dann ein
Transformer-Archiv mit abweichender Updatezahl
vor jedem Trainingsschritt zurück.

```sh
python3 -B docs/benchmarks/tools/prose_paired_checkpoint.py \
  "$RUN/evaluation-2048.command.json" "$RUN/run.log" \
  "$RUN/evaluation-2048.log" --step 2048 --final --wait-seconds 14400
```

### CUDA-Vokabularprojektion für gepackte Testfenster

Die gepackte Auswertung bündelt überwachte
Zwischenzustände für die Vorwärtsprojektion in
Gruppen von bis zu 32. Die Verlustsummen und Treffer
werden pro Sequenz in derselben Reihenfolge erfasst.
Kleine und quantisierte Vokabularprojektionen
behalten den Hostpfad.

Der A/B-Test am FP32-Large-Checkpoint von Update
1.024 verwendete 16 Fenster mit je 24 Übergängen
und drei Messwiederholungen. Bei 16 Spuren stieg
der CUDA-Durchsatz von 116,96 auf 359,81 bewertete
Tokens/s. Der maximale Verlustabstand zur seriellen
CPU-Referenz blieb in beiden Builds bei
0,000000954 Nats pro Token. Alle Trefferzahlen
stimmten überein. Vier Spuren je Aufruf lagen
in diesem Profil unter der Upload-Schwelle und
blieben bei etwa 117 Tokens/s. Die Messung
verwendete kurze Profilfenster. Sie ist kein
Durchsatzwert für Kontext 256.

### Large-Auswertungsprofil bei Kontext 256

Am gleichen Large-FP32-Checkpoint wurden vier
Fenster mit je 256 Übergängen auf vier Spuren
ausgewertet. Die A/B-Messung umfasst je drei
Wiederholungen nach einem Warmlauf.

| Build | CPU Tokens/s | CUDA Tokens/s | Maximaler CUDA-Verlustabstand zur CPU |
| --- | ---: | ---: | ---: |
| Vor der gebündelten CUDA-Projektion | 115,23 | 116,58 | 0,000000954 |
| Mit gebündelter CUDA-Projektion | 117,38 | 378,99 | 0,000000954 |

Die Trefferzahlen stimmen mit der seriellen CPU
überein. Das Profil misst die Testauswertung des
Backbones einschließlich Vokabularprojektion und
Verlustberechnung, ohne Training oder Decoding.

```sh
train_text --profile-cuda "$MODEL" "$TEST" \
  --context=256 --windows=4 --lanes=4 --trials=3
```

### Vollständige Large-Testbücher mit CUDA

Der reguläre CLI-Aufruf `--evaluate-characters`
bewertete die beiden vollständigen Testbücher
am Large-Archiv von Update 1.536 mit Kontext 256.
Es wurden insgesamt 8.057 Übergänge ausgewertet.

| Backend | Laufzeit inklusive Laden, s | Buch 55, Nats/Token | Buch 16, Nats/Token |
| --- | ---: | ---: | ---: |
| CPU | 68,716 | 6,531470492 | 6,484825999 |
| CUDA | 20,795 | 6,531470568 | 6,484825939 |

Die Token- und Zeichenzähler stimmten exakt überein.
Der größte absolute Unterschied lag bei
0,000000076 Nats pro Token. Die Laufzeiten stammen
aus je einem vollständigen Aufruf unter
Hintergrundlast und umfassen nur das NERVA-Modell.

```sh
train_text --evaluate-characters "$MODEL" \
  --context=256 --cuda-device=0 "$BOOK55" "$BOOK16"
```

### Zweiter Large-Trainingsseed und geplante Endpunktauswertungen

Der gepaarte Large-Lauf mit Seed 37 startet mit
neuen Gewichten und verwendet den gespeicherten
4.096-Token-BPE-Tokenizer des ersten Large-Laufs.
Die initiale Skalierung des Heads verwendet erneut
die Referenzbreite 119. Das Ziel sind 1.024 Updates
mit 256 Übergängen pro Update, also 262.144
Trainingsübergänge je Modell. Korpus, Datensplits,
Kontextlängen, Lernraten und Modellgrößen entsprechen
dem ersten Large-Vergleich. Der Lauf verwendet den
aktuellen CUDA-Build. Er ist eine Replikation über
Trainingsseeds, kein Vergleich identischer Binaries.

Der NERVA-Ausgangscheckpoint erreichte 8,664147351
Nats pro Token auf dem vollständigen Validierungsbuch.
Trainingskonfiguration, Journal und Checkpoints liegen
unter `large-cuda-1024-37.2_leqz42` im Messverzeichnis.
Für Large mit Seed 37 bei Update 1.024 sowie Medium
mit Seed 37 bei 2.816 und Seed 91 bei 4.096 ist die
strikte gepaarte Endpunktauswertung registriert.
Die NERVA-Auswertung verwendet CUDA. Die
Transformer-Referenz läuft auf der CPU.

### Zusätzliche Testabschnitte außerhalb der bisherigen Auszüge

Die bisherigen Tabellen mit vollständiger Auswertung
beziehen sich auf die festen Testdateien mit rund
16.000 Zeichen je Buch. Für eine breitere Prüfung
werden jetzt jeweils die verbleibenden Buchtexte
nach diesen Auszügen bewertet. Die Vorbereitung
nutzt `normalized_body` aus `prepare_gutenberg.py`.
Sie prüft zuerst die exakte Übereinstimmung des
ursprünglichen Ausschnitts und startet den neuen
Abschnitt an der nächsten Wortgrenze.

| Buch | Startposition im normalisierten Buch | Zeichen im neuen Abschnitt |
| --- | ---: | ---: |
| 55 | 67.104 | 137.269 |
| 16 | 78.716 | 172.088 |

Die Testabschnitte bleiben innerhalb derselben
gehaltenen Bücher. Sie messen Generalisierung auf
weiteren Abschnitten dieser Bücher. Verwendet
werden die vorab festgehaltenen Paare Medium
(Seed 91, Update 3.072) und Large (Seed 17,
Update 1.536). Beide Modelle pro Paar verwenden
denselben BPE-Tokenizer und Kontext 256.
`--paired-evaluation-only` erzwingt die gespeicherte
Transformer-Updatezahl. Die Modellgewichte werden
bei der Auswertung nicht verändert.

Die lokalen Dokument-Hashes, Kommandozeilen und
Ausgaben liegen im Messverzeichnis
`paired-heldout-remainder.p7jj5vj_`. Maßgeblich
für den neuen Abschnitt sind die Zeilen
`full_document`, die sämtliche Fenster des
jeweiligen Abschnitts erfassen.

### Geplante Medium-Fortsetzung bei doppeltem Budget

Der gepaarte Seed-91-Lauf setzt nach dem gemeinsamen
Endpunkt bei Update 4.096 aus den beiden unveränderten
Archiven bis Update 8.192 fort. Das erhöht das Budget
von 2.097.152 auf 4.194.304 Trainingsübergänge pro
Modell. Korpus, Tokenizer, Fensterfolge, Architektur,
Batchgröße und Lernraten folgen der aufgezeichneten
Trainingskonfiguration. Der Vergleich verwendet
dieselben Modellgrößen.

Der Startvorgang wartet auf das Ende des laufenden
Prozesses und auf die Publikation beider
4.096er-Archive. Befehle und Ausgaben der
Fortsetzung liegen getrennt im lokalen
Messverzeichnis `medium-cuda-8192-91.r1jo5khh`.
Die gepaarte Endpunktauswertung bei Update 8.192
ist vor dem Start festgelegt.

### Medium auf den zusätzlichen Buchabschnitten

Medium mit Seed 91 bei Update 3.072 bewertete beide
zusätzlichen Abschnitte vollständig. Die folgenden
Verluste gelten für 77.364 bislang separat ausgewertete
Tokenübergänge jenseits der bisherigen Testauszüge.

| Abschnitt | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 5,542032 | 5,623485 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 5,658382 | 5,709188 | 6,082428 |

NERVA erzielte auch in diesen Abschnitten bei
Kontext 256 den niedrigeren Verlust als der
parametergleiche Transformer. Gegenüber dem
kurzen Auszug änderte sich der Abstand von
0,056135 auf 0,081453 Nats pro Token in Buch 55
und von 0,079174 auf 0,050806 in Buch 16.
Diese Resultate betreffen denselben Trainingsseed
und weitere Abschnitte derselben Testbücher.

### Large-Zwischenstand bei 458.752 Trainingsübergängen

Die gepaarten Archive von Seed 17 bei Update
1.792 wurden ohne weiteres Training auf den
festen Testdateien ausgewertet.

| Modell | Buch 55, 1.536 | Buch 55, 1.792 | Buch 16, 1.536 | Buch 16, 1.792 |
| --- | ---: | ---: | ---: | ---: |
| NERVA Large | 6,531470 | 6,470410 | 6,484826 | 6,446120 |
| Transformer | 6,166420 | 6,151365 | 6,145131 | 6,132779 |
| Bigramm | 6,021248 | 6,021248 | 6,101106 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf
beiden Testdateien. NERVA verringerte den Abstand
zum Transformer in beiden Büchern. Die Reihenfolge
blieb erhalten. Bei Sampling-Seed 73 traf keines
der Modelle das erwartete Erstwort in den 24
Prompts. NERVA wiederholte 28 von 1.464 Zeichen-
Vierergruppen, der Transformer 22. Die Ausgaben
wurden für diesen Messpunkt nicht blind bewertet.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1792-seed17-paired-sampling.tsv)

### Large auf den zusätzlichen Buchabschnitten

Large mit Seed 17 bei Update 1.536 bewertete dieselben
77.364 zusätzlichen Tokenübergänge wie der
Medium-Vergleich. Die Loss-Werte gelten für Kontext 256.

| Abschnitt | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 6,489358 | 6,119071 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 6,521330 | 6,140686 | 6,082428 |

Auf beiden längeren Abschnitten lag NERVA bei diesem
Trainingsstand hinter beiden Vergleichsmodellen. Der
Abstand zum Transformer betrug 0,370287 und
0,380645 Nats pro Token. Damit hält die Reihenfolge
der bisherigen Auszüge auch auf den weiteren
Abschnitten derselben Bücher. Diese Auswertung
betrifft einen Trainingsseed und einen festen
Trainingsstand. Sie vergleicht Large mit seiner
parametergleichen Referenz bei identischem Budget.

### Nachmessung der CUDA-Auswertungskosten

Am FP32-Large-Stand von Update 1.536 wurden beide
Testdateien mit Kontext 256 dreimal bewertet.
Ein temporär instrumentierter Build trennte die
Zeit für die CUDA-Projektion einschließlich
Transfers von der anschließenden Host-Berechnung
von Kreuzentropie und Trefferzahlen. Die
Ergebnistabellen stimmten bytegleich mit der
vorherigen CUDA-Auswertung überein.

| Komponente | Median über drei Läufe |
| --- | ---: |
| Gesamtlaufzeit einschließlich Laden | 22,496 s |
| CUDA-Projektion einschließlich Transfers | 0,470 s |
| Kreuzentropie und Trefferberechnung auf dem Host | 0,104 s |

Beide Komponenten zusammen beanspruchten je
nach Lauf zwischen 2,2 % und 2,6 % der Gesamtzeit.
Ein CUDA-Kernel, der nur Verlust und Treffer
zurückgibt, kann höchstens diesen Zeitanteil
einsparen, solange der übrige Pfad gleich bleibt.
Auch die eigentliche Projektion ist in diesem
Zeitanteil enthalten. Der Produktionspfad
überträgt weiterhin die Logits. Die isolierten
Messdateien liegen unter
`large-evaluation-components.RsI7lHyC`.

### Trainingsprofil der gemeinsamen Quellgates

Der A/B-Test für NERVA `ba70498` verwendete das
Large-Trainingsarchiv bei Update 1.536. Pro Build
und Backend wurden drei unabhängige Updates mit
demselben Fenster aus 256 Trainingsübergängen
gemessen. Angegeben ist der Median unter
Hintergrundlast.

| Build | CPU-Sekunden pro Update | CUDA-Sekunden pro Update | CUDA-Ziele/s |
| --- | ---: | ---: | ---: |
| Gateberechnung je Kante | 6,505 | 4,253 | 60,19 |
| Basisgate je Quellneuron | 6,341 | 3,829 | 66,85 |

Die Trainingsverluste beider Builds stimmten
für das jeweilige Backend exakt überein. Ein
separater CLI-Lauf mit der tatsächlichen
Fensterfolge von Update 1.537 erzeugte nach
Wiederaufnahme in beiden Builds byteidentische
Modell- und Trainingsarchive. Die Ergebnisse
liegen lokal unter `large-routing-training.wvt5pnun`.

### Abschluss der Medium-Replikation bei Update 2.816

Der gepaarte Seed-37-Lauf erreichte Update 2.816
mit 1.441.792 Trainingsübergängen pro Modell.
Eine separate Auswertung der Endpunktarchive mit
dem aktuellen CUDA-Build reproduzierte beide
Testbuchverluste exakt auf neun Nachkommastellen.

| Trainingsseed | Buch 55, NERVA | Buch 55, Transformer | Buch 16, NERVA | Buch 16, Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 5,640828 | 5,685777 | 5,681563 | 5,745125 |
| 91 | 5,629962 | 5,684217 | 5,696512 | 5,743562 |

NERVA erzielte bei diesem Budget in beiden Seeds
und auf beiden Testdateien den niedrigeren Verlust.
Bei Sampling-Seed 73 traf in der Seed-37-Replikation
keines der Modelle das erwartete Erstwort.
NERVA wiederholte 23 von 1.464 Zeichen-Vierergruppen,
der Transformer 30. Keine Fünfwortfolge kam bei
einem Modell in mehreren Fortsetzungen vor.

Für die 1.024 zusätzlichen Updates von 1.792
bis 2.816 protokollierte der Trainer 2.875 s
für die NERVA-Updates und 1.430 s für die
Transformer-Updates. NERVA nutzte CUDA, der
Transformer die CPU. Die Zeiten stammen aus dem
gemeinsamen Lauf unter Hintergrundlast, messen
die Update-Abschnitte und sind kein Vergleich
auf einem gemeinsamen Compute-Backend.

[Sampling-Fortsetzungen für Seed 37](text-pilot-gutenberg-expanded-medium-update-2816-seed37-paired-sampling.tsv)

### Medium-Replikation bis zum 4.096er-Endpunkt

Seed 37 setzt beide geprüften Archive von Update
2.816 bis Update 4.096 fort. Der gemeinsame
Endpunkt mit Seed 91 liegt damit bei 2.097.152
Trainingsübergängen pro Modell. Der neue Lauf
verwendet den Build mit gemeinsamen Quellgates
aus NERVA `ba70498`. Architektur, Tokenizer,
Trainingsfensterfolge, Lernraten und Kontext 256
bleiben gleich.

Bei Wiederaufnahme unter dem neuen Build waren
Modell- und Trainingsarchiv bei Update 2.816
byteidentisch mit dem bisherigen Stand. Der
vollständige NERVA-Validierungsverlust blieb
5,751538538 Nats pro Token. Der Transformer
meldete ebenfalls Update 2.816, und der gepaarte
Lauf erreichte das erste zusätzliche Update 2.817.
Kommandozeile, Checkpoints und die registrierte
Endpunktauswertung liegen unter
`medium-cuda-4096-37.o4sral24`.

### Vergleichbares Zeitbudget an gepaarten Checkpoints

Das Trainingslog enthält jetzt `paired_update_budget`
an den festgelegten Validierungs- und Checkpoint-
Intervallen und am Laufende. Die Zeile nennt pro
Modell den Startupdate des Prozesses, die seither
verarbeiteten Zielübergänge und die kumulierte
Zeit der Updates in Millisekunden. Validierung,
Archivierung und Generierung sind in diesen
Updatezeiten nicht enthalten. Bei einer
Fortsetzung beginnt das Zeitkonto am veröffentlichten
Ausgangscheckpoint. So lassen sich die Segmente
zusammenführen, ohne frühere Updates erneut zu zählen.

Ein kleiner gepaarter CLI-Lauf prüfte Start und
Wiederaufnahme mit je 48 Zielen pro Update.
Update 1 meldete den Startwert 0 und je 48 Ziele.
Der aus beiden Archiven wiederaufgenommene Lauf
meldete bei Update 2 den Startwert 1 und ebenfalls
je 48 neue Ziele. Alle 17 Tests des Trainingsbeispiels
bestanden.

### Medium bei Update 4.096

Die beiden Archive aus Seed 91 wurden beim selben Trainingsstand
ausgewertet. NERVA hat 5.001.712 Parameter, der Transformer 5.001.536.
Beide verarbeiteten 2.097.152 vorhergesagte Trainingstokens bei Kontext
256 und gemeinsamem BPE-Vokabular mit 4.096 Einträgen. Der Vergleich
verwendet die bisherigen zurückgehaltenen Buchauszüge.

| Testauszug | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 5,576909 | 5,660079 | 6,021248 |
| Buch 16 | 4.096 | 5,601054 | 5,697082 | 6,101106 |

Der Abstand zugunsten von NERVA betrug 0,083170 und 0,096028 Nats
pro Token. Die Rangfolge aus Update 3.072 blieb auf beiden Auszügen
erhalten. Die Ergebnisse beziehen sich auf Seed 91. Die Auswertung
der disjunkten Buchabschnitte mit denselben Archiven läuft separat.

Bei Sampling-Seed 73 mit Temperatur 0,8 und Top-p 1
trafen beide Modelle null der 24 erwarteten Erstwörter.
NERVA wiederholte 30 von 1.464 Zeichen-Vierergruppen,
der Transformer 34. Bei beiden Modellen teilten keine
zwei Fortsetzungen eine Fünfwortfolge.

Ein Codex-Durchgang bewertete acht Paare mit verdeckter
Modellzuordnung auf der Skala 0 bis 2. Die Auswahl
umfasste vier Paare je Buch und verwendete Startwert 243
für die Auswahl sowie 41 für die Reihenfolge und
Seitenzuordnung. Drei NERVA-Ausgaben enthielten
verständliche Teilpassagen. Die Verständlichkeit lag im
Mittel bei 0,375 für NERVA und 0 für den Transformer.
Alle 16 Fortsetzungen erhielten für Zusammenhang 0.
Die Stichprobe umfasst einen Sampling-Seed und eine Bewertung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-4096-seed91-paired-sampling.tsv)
[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-4096-seed91-blind-review.tsv)

Die Fortsetzung auf 8.192 Updates startete aus den
beiden Archiven von Update 4.096. Das Startprotokoll
bestätigt den Wiederaufnahmepunkt für beide Modelle.

### Large bei Update 2.048

Seed 17 wurde nach 524.288 vorhergesagten Trainingstokens
pro Modell auf beiden zurückgehaltenen Auszügen verglichen.
NERVA hat 20.002.992 Parameter, der Transformer 20.002.816.
Kontextlänge und BPE-Vokabular blieben bei 256 und 4.096.

| Testauszug | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 6,396031 | 6,037811 | 6,021248 |
| Buch 16 | 4.096 | 6,368271 | 6,036633 | 6,101106 |

Beide trainierten Modelle verbesserten sich auf beiden
Auszügen gegenüber Update 1.792. Der Rückstand von NERVA
zum Transformer wuchs dabei von 0,319045 auf 0,358220
Nats pro Token auf Buch 55 und von 0,313341 auf 0,331638
auf Buch 16. NERVA lag auf beiden Auszügen auch hinter
dem Bigramm. Der Vergleich gilt für einen Trainingsseed.

Bei Sampling-Seed 73 mit Temperatur 0,8 und Top-p 1
trafen beide Modelle null der 24 erwarteten Erstwörter.
NERVA wiederholte 17 von 1.464 Zeichen-Vierergruppen,
der Transformer 21. Bei beiden Modellen teilten keine
zwei Fortsetzungen eine Fünfwortfolge.

Ein Codex-Durchgang bewertete dieselben acht Prompts
wie beim Medium-Checkpoint bei Update 4.096 mit
verdeckter Modellzuordnung. Alle 16 Fortsetzungen
erhielten für Verständlichkeit und Zusammenhang 0
auf der Skala von 0 bis 2. Die Stichprobe umfasst
einen Sampling-Seed und eine Bewertung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-2048-seed17-paired-sampling.tsv)
[Bewertungsbogen](text-pilot-gutenberg-expanded-large-update-2048-seed17-blind-review.tsv)

### Medium bei Update 4.096 auf den längeren Testabschnitten

Dieselben gepaarten Seed-91-Archive wurden bei Kontext 256
auf den 77.364 disjunkten Übergängen aus den Buchresten
ausgewertet. Es handelt sich um zusätzliche Abschnitte der
beiden bisherigen Testbücher.

| Abschnitt | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 5,506089 | 5,610014 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 5,611974 | 5,689678 | 6,082428 |

NERVA lag um 0,103926 und 0,077704 Nats pro Token vor dem
Transformer. Beide Modelle verbesserten sich auf beiden
Abschnitten gegenüber Update 3.072. Der Vorsprung stieg
auf Buch 55 von 0,081453 und auf Buch 16 von 0,050806
Nats pro Token. Das Ergebnis gilt für Seed 91.

### Large-Replikation bis Update 512

Die Validierungsvorschau zeigt in beiden Trainingsseeds
denselben frühen Verlauf bei 4.096 BPE-Tokens, Kontext
256 und 256 vorhergesagten Tokens pro Update.

| Trainingsseed | Update | NERVA | Transformer |
| --- | ---: | ---: | ---: |
| 17 | 256 | 7,441280 | 7,338629 |
| 37 | 256 | 7,465513 | 7,372368 |
| 17 | 512 | 7,156503 | 7,006210 |
| 37 | 512 | 7,174223 | 7,013731 |

Beide Modelle verbesserten sich zwischen diesen
Messpunkten. Der Rückstand von NERVA stieg in beiden
Seeds und betrug nach 512 Updates 0,150293 beziehungsweise
0,160492 Nats pro Token. Die Tabelle verwendet ausschließlich
die gepaarte Validierungsvorschau. Der vorab festgelegte
Testendpunkt für Seed 37 bleibt Update 1.024.

### Large bei Update 2.048 auf den längeren Testabschnitten

Die gepaarten Seed-17-Archive wurden bei Kontext 256
auf denselben disjunkten Buchabschnitten wie bei Update 1.536
ausgewertet. Beide Modelle hatten 524.288 Trainingsübergänge
verarbeitet.

| Abschnitt | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 6,328646 | 5,965009 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 6,371499 | 6,010963 | 6,082428 |

NERVA verbesserte sich gegenüber Update 1.536 auf beiden
Abschnitten. Der Rückstand zum Transformer sank auf
0,363637 beziehungsweise 0,360537 Nats pro Token.
Der Transformer lag bei Update 2.048 auf beiden Abschnitten
auch vor dem Bigramm. NERVA lag auf beiden dahinter.
Die Messung betrifft einen Trainingsseed.

### Large-Fortsetzung auf 1.048.576 Trainingsübergänge

Für Seed 17 ist die Fortsetzung von Update 2.048 auf
4.096 vorbereitet. Beide Modelle übernehmen jeweils ihr
Trainingsarchiv bei Update 2.048. Korpus, Vokabular,
Kontext, Modellgrößen, Lernraten und 256 vorhergesagte
Tokens pro Update sind wie im bisherigen gepaarten Lauf
konfiguriert. Damit verdoppelt sich das kumulierte
Trainingsbudget auf 1.048.576 Tokenübergänge pro Modell.

Der Start war zunächst nach Abschluss des zweiten
Large-Seeds vorgesehen. Die verfügbare CPU- und GPU-
Kapazität erlaubte den parallelen Start. Nur der wartende
Launcher wurde ersetzt. Der zweite Seed trainiert weiter.
Für den neuen Endpunkt ist ein gepaarter Test ohne weitere
Trainingsupdates aus den endgültigen Archiven eingerichtet.
Die Transformer-Auswertung verwendet vier CPU-Threads.
Die Argumentlisten liegen im lokalen Messverzeichnis
`large-cuda-4096-17.ag52s7ej`.

### Trainingsreplay mit indexierten Gate-Kanälen

Vier CUDA-Läufe nahmen dasselbe Large-Trainingsarchiv bei
Update 2.048 auf und führten das reguläre Update 2.049 aus.
Zwischen den Builds wurde die Gate-Kantenindizierung aus
NERVA `357df4b` gewechselt.

| Gate-Kanten | Trainingszeit je Wiederholung | Median |
| --- | ---: | ---: |
| Scan je Schritt | 3,897 s und 3,627 s | 3,762 s |
| Vorab indexiert | 3,306 s und 4,228 s | 3,767 s |

Alle vier Modell- und Trainingsarchive waren byteidentisch.
Der Trainingsverlust stimmte ebenfalls überein. Unter
gleichzeitiger Rechnerlast zeigten die zwei Wiederholungen
pro Build keinen messbaren Vorteil im Median. Der bereits
gemessene Auswertungsvorteil lässt sich daraus nicht auf
den Trainingsdurchsatz übertragen. Messverzeichnis
`large-gate-index-training.d4n2m2cn`.

### Parallele CPU-Auswertung der Transformer-Referenz

Der gepaarte Large-Checkpoint bei Update 2.048 wurde mit
beiden bisherigen Testauszügen bei Kontext 256 ausgewertet.
NERVA verwendete in allen vier Läufen CUDA. Nur die Zahl
der CPU-Threads für die Fenster der Transformer-Referenz
wurde gewechselt. Die Messung erfasst die gesamte
Auswertung mit Laden und Validierung. Die Generierung
war für diesen Lauf deaktiviert.

| Threads | Gesamtlaufzeiten | Median |
| --- | ---: | ---: |
| 1 | 186,914 s und 193,196 s | 190,055 s |
| 4 | 73,443 s und 75,373 s | 74,408 s |

Die beiden Testdokumentzeilen und die ausgegebenen
Transformer-Vorschauverluste waren in allen vier Läufen
byteidentisch. Der Median der Gesamtlaufzeit sank um
den Faktor 2,55 unter der aufgezeichneten Hintergrundlast.
Die Messung betrifft die Auswertung. Der Trainingspfad
wird durch die Einstellung nicht parallelisiert.

Für einen gepaarten Lauf aktiviert
`NERVA_TRANSFORMER_EVAL_THREADS=4` die vier Threads.
Standardmäßig läuft die Auswertung seriell.
Argumente, Logs und Zeiten liegen im lokalen Verzeichnis
`transformer-parallel-eval.fz2zwaba`.

### Historienmessung an den späteren Medium- und Large-Checkpoints

Medium Seed 91 bei Update 4.096 und Large Seed 17 bei
Update 2.048 bewerteten jeweils dieselben 64 Ziele pro
Testauszug wie die frühere Größenreihenmessung. Es wurden
keine Gewichte aktualisiert. Die folgenden CPU-Werte gelten
für dieselben Zielpositionen bei allen Historienlängen.

| Checkpoint | Testauszug | 0 Historientokens | 16 Historientokens | 2.048 Historientokens |
| --- | --- | ---: | ---: | ---: |
| Medium 4.096 | Buch 55 | 5,836722076 | 5,799736738 | 5,799736738 |
| Medium 4.096 | Buch 16 | 5,857303083 | 5,786818564 | 5,786818564 |
| Large 2.048 | Buch 55 | 6,393416584 | 6,368926585 | 6,368926585 |
| Large 2.048 | Buch 16 | 6,582703233 | 6,540506482 | 6,540506482 |

Bei 64, 256, 512 und 1.024 Historientokens blieben die
gedruckten Werte ebenfalls gleich wie bei 16. Für Medium
stimmten die Zielzahlen aller CUDA-Messungen exakt mit
CPU überein. Die größte Abweichung im Loss betrug
0,000000358 Nats pro Token. Die CUDA-Wiederholung für
Large läuft separat.

Die kleine Stichprobe wird auf den disjunkten Buchresten
mit acht Zielen je 1.024 Tokens erweitert. Dieser Abstand
bestimmt nur die Zielpositionen. Die zugeführte Historie
wird weiterhin separat variiert. Argumente und Ergebnisse
liegen in `matched-history-checkpoints.37697u7r` und
`heldout-remainder-history._wf5nej0`.

Die CUDA-Wiederholung für Large bewertete dieselben
128 Übergänge wie CPU. Die größte Abweichung betrug
0,000000357 Nats pro Token. Auf CUDA blieben die gedruckten
Ergebnisse ab 16 Historientokens ebenfalls gleich.

Medium bei Update 4.096 wurde anschließend auf insgesamt
584 Zielübergängen aus den disjunkten Buchresten geprüft.
Je acht Ziele wurden im Abstand von 1.024 Tokens entnommen.
Die Übergänge bleiben über die Historienvarianten identisch.

| Abschnitt | Ziele | Historie 0 | Historie 16 | Historie 256 | Historie 2.048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 256 | 5,185823247 | 5,136751354 | 5,136751354 | 5,136751354 |
| Buch 16, nach dem Auszug | 328 | 5,548626033 | 5,488712811 | 5,488712811 | 5,488712811 |

Kurze Historie senkte den Loss auf beiden Abschnitten.
Die Ausweitung von 16 auf 2.048 Historientokens änderte
den ausgegebenen Loss auf neun Nachkommastellen nicht.
Der Befund umfasst die gewählten Zielpositionen und
denselben Medium-Seed. Large wird auf diesen Abschnitten
ebenfalls mit festgehaltenen Zielpositionen ausgewertet.

### Medium-Fortsetzung mit weitergereichtem Zustand

Der Small-Vergleich mit weitergereichtem Zustand wird
am Medium-Checkpoint aus Seed 91 und Update 4.096
wiederholt. Beide Arme verarbeiten dieselben Fenster:
zwei 1.024-Token-Abschnitte pro Update, 128 weitere
Updates und insgesamt 262.144 zusätzliche Zielübergänge
je Arm. Die Auswertung verwendet Kontext 256.

Der erste Arm übernimmt den Zustand über 256-Token-
Abschnittsgrenzen und begrenzt BPTT auf den jeweiligen
Abschnitt. Der Kontrollarm setzt an denselben Grenzen
den Zustand zurück. Initialarchiv, Seed, Fensterziehung,
Korpus und Lernraten sind gleich. Das Startprotokoll des
ersten Arms bestätigt Update 4.096 und CUDA. Der
Kontrollarm startet anschließend mit demselben Build.
Die geplante Historienauswertung bei Update 4.224
prüft dieselben Testpositionen mit 0, 16, 256 und
2.048 Historientokens. Die Befehle und Logs liegen unter
`medium-document-state-4096-to-4224.9mwj_6wo`.

### Large-Historienmessung auf den disjunkten Buchresten

Large bei Update 2.048 bewertete dieselben 584 Zielübergänge
auf CUDA wie Medium. Die Werte verwenden dasselbe
Abtastschema und dieselben Historienlängen.

| Abschnitt | Ziele | Historie 0 | Historie 16 | Historie 256 | Historie 2.048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 256 | 6,030059919 | 5,999060169 | 5,999060169 | 5,999060169 |
| Buch 16, nach dem Auszug | 328 | 6,253860218 | 6,216106729 | 6,216106729 | 6,216106729 |

Der Verlust sank bei beiden Modellen und auf beiden
Abschnitten beim Übergang von leerem Zustand zu 16
Historientokens. Die Verlängerung auf 256 oder 2.048
Tokens änderte die ausgegebenen Werte nicht. Die
Aussage gilt für diese Checkpoints und Zielpositionen.

[Messwerte beider Checkpoints](text-pilot-gutenberg-expanded-extended-history.tsv)

### Kontraktionsschranke der späteren Medium- und Large-Exporte

`continuous_bounds` wurde auf genau die Exporte aus der
erweiterten Historienmessung angewandt. Die Eingabeschranke
aus Embedding-Skalierung und Embedding-Grenze beträgt 0,9.
Beide Exporte verwenden zwei feste interne Schritte pro
Token. Die Aufrundung der Verstärkung wurde vor dem
Potenzieren durchgeführt.

| Export | Obere Verstärkung je internem Schritt | Rest nach 16 gemeinsamen Tokens | Rest nach 64 gemeinsamen Tokens |
| --- | ---: | ---: | ---: |
| Medium, Seed 91, Update 4.096 | 0,893865 | ≤ 2,76 % | ≤ 0,000058 % |
| Large, Seed 17, Update 2.048 | 0,836478 | ≤ 0,331 % | ≤ 0,000000012 % |

Bei gemeinsamer Eingabe und gemeinsamem Rauschen beschränkt
der Wert die Zustandsdifferenz im Backbone in reeller
Arithmetik. Die Schranke des langsamen Zustands ist in
beiden Exporten null. Der Faktor erfasst weder einen
separaten Gedächtnis-Readout noch eine Änderung des
Sprachmodell-Losses. Die beobachtete Loss-Sättigung bleibt
ein experimentelles Ergebnis auf den geprüften Zielpositionen.

[Lean-Satz zum gemeinsamen Eingabesuffix](https://github.com/SirGator/NERVA_Math/blob/main/Token/Stability/Contraction.lean)

### Interaktive Generierung mit CUDA und überprüftem Reset

Die CLI akzeptiert `--cuda-device=0` für `generate`,
`generate-stream` und `generate-session`, wenn sie mit
`checkpoint,cuda` gebaut wurde. Der Standard bleibt CPU.
Eine interaktive Sitzung verwendet dasselbe archivierte
Modell über die Eingabezeilen hinweg. `:reset` setzt den
Sitzungszustand zurück.

```sh
cargo run --release --features checkpoint,cuda -- \
  generate-session model.nt 16 --cuda-device=0 --sample-seed=73
```

Der Medium-Export aus Update 4.096 wurde mit einem
2.400 Zeichen langen Ausschnitt aus Buch 55 und einer
zweiten Eingabe aus Buch 16 geprüft. Jede Eingabe
erzeugte 16 Tokens. Die Eingabefolge wurde nach
`:reset` in demselben Prozess wiederholt. Greedy und
Sampling mit Startwert 73, Temperatur 0,8 und
Wiederholungsfaktor 1,2 lieferten nach dem Reset
jeweils dieselben Fortsetzungen. Die Texte waren
für diesen Versuch auch zwischen CPU und CUDA
identisch. Das Exportarchiv blieb bytegleich.

### Validierungsstand der beiden Medium-Fortsetzungen

Die laufenden gepaarten Fortsetzungen haben weitere
Validierungscheckpoints erreicht. Die Vorschau wurde
jeweils bei identischem Update innerhalb eines Seeds
erhoben.

| Seed | Update | NERVA | Transformer |
| --- | ---: | ---: | ---: |
| 37 | 3.072 | 5,734544 | 5,790641 |
| 37 | 3.328 | 5,750464 | 5,806911 |
| 91 | 4.096 | 5,717732 | 5,760915 |
| 91 | 4.352 | 5,674892 | 5,715947 |
| 91 | 4.608 | 5,670939 | 5,735601 |

Für Seed 91 sank der volle NERVA-Validierungsverlust
von 5,713475205 bei Update 4.096 auf 5,667975029 bei
Update 4.608. Die Vorschau des Transformers lag bei
Update 4.608 über seinem Wert bei 4.352. Bei Seed 37
stieg die Vorschau zwischen Update 3.072 und 3.328
bei beiden Modellen. Die vorab festgelegten gepaarten
Testendpunkte bleiben Update 4.096 für Seed 37 und
Update 8.192 für Seed 91.

### Large-Replikation bei Update 768

Bei 196.608 vorhergesagten Trainingstokens lagen beide
Large-Seeds in der Validierungsvorschau weiterhin hinter
ihrer jeweiligen Transformer-Referenz.

| Seed | NERVA | Transformer | Abstand |
| --- | ---: | ---: | ---: |
| 17 | 6,987115 | 6,829871 | 0,157244 |
| 37 | 6,999388 | 6,745423 | 0,253965 |

Der volle NERVA-Validierungsverlust betrug 6,985736855
für Seed 17 und 7,000743105 für Seed 37. Beide Modelle
verbesserten sich seit Update 512 in beiden Seeds.
Die größere Differenz bei Seed 37 trat in der Vorschau
vor allem durch den niedrigeren Referenzverlust auf.
Verluste auf zurückgehaltenen Texten werden am
festgelegten Testendpunkt bei Update 1.024 verglichen.

Der Arm mit Zustandsweitergabe erreichte Update 4.224
nach 1.197,190 Sekunden gemessener Trainingszeit.
Sein vollständiger Testverlust lag bei 5,478435 auf
Buch 55 und 5,530062 auf Buch 16. Der Reset-Arm
nahm anschließend auf CUDA dasselbe Archiv bei
Update 4.096 auf. Beide Startprotokolle melden
5,717732 in der Validierungsvorschau.

Die Kontraktionsschranke des Backbones beträgt im
fertigen Export mit Zustandsweitergabe aufgerundet
0,894592 pro internem Schritt, gegenüber 0,893865
vor der Fortsetzung. Bei identischen Eingaben und
identischem Rauschen sind das nach 16 gemeinsamen
Tokens höchstens 2,84 % statt 2,76 % der anfänglichen
Zustandsdifferenz in reeller Arithmetik. Die kleine
Änderung der oberen Schranke belegt keinen zusätzlichen
Kontextnutzen. Dafür bleibt die gepaarte Auswertung
nach Abschluss des Reset-Arms maßgeblich.

### Vergleich auf einzelnen Historienfenstern

Mit `--per-boundary` gibt die CUDA-Historienmessung
den Loss und den nullbasierten Index des ersten Zieltokens
für jedes Fenster aus. Damit lassen sich gleiche Zielpositionen
auch einzeln vergleichen. Auf den disjunkten Buchresten
wurden für Medium bei Update 4.096 alle 73 Fenster mit je
acht Zielübergängen geprüft.

| Abschnitt | Fenster | Mit 16 statt 0 Tokens verbessert | Verschlechtert | Zwischen 16 und 2.048 verändert |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 32 | 26 | 6 | 0 |
| Buch 16, nach dem Auszug | 41 | 26 | 15 | 0 |

Die identischen Mittelwerte ab 16 Historientokens kommen
auf diesen Fenstern nicht durch die gegenseitige Aufhebung
verschiedener Fensterverluste zustande. Die ausgegebenen
Loss-Werte jedes einzelnen Fensters stimmen bei 16, 256
und 2.048 Tokens überein. Das Ergebnis gilt für den
Medium-Checkpoint und die acht Zielübergänge pro Fenster.
Die Large-Gegenprobe läuft mit derselben Zielauswahl.

Die Large-Gegenprobe ist abgeschlossen. Sie verwendet dieselben
73 Positionen und je acht Zielübergänge pro Fenster wie Medium.

| Abschnitt | Fenster | Mit 16 statt 0 Tokens verbessert | Verschlechtert | Zwischen 16 und 2.048 verändert |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 32 | 21 | 11 | 0 |
| Buch 16, nach dem Auszug | 41 | 25 | 16 | 0 |

In keinem der 73 Large-Fenster änderte sich der ausgegebene
Loss zwischen 16, 256 und 2.048 Historientokens. Die aus
den Fensterwerten berechneten Mittelwerte beider Modelle
wichen aufgrund der Ausgabe-Rundung um weniger als
0,000000001 Nats pro Token von der direkten Ausgabe ab.

[Fensterwerte mit Zielpositionen](text-pilot-gutenberg-expanded-extended-history-windows.tsv)

### Medium-Fortsetzung mit langsamem Backbone-Zustand

Die eigenständige Trainings-CLI unterstützt
`--slow-state=RETENTION,INPUT_GAIN,COUPLING`. Die Option
setzt den vorhandenen langsamen Zustand der kontinuierlichen
Framework-Dynamik. Graph, geladene Gewichte und
Optimizerzustand werden beim Aktivieren übernommen.
Der Zustand wird mit dem Modell archiviert.

Die Gegenprobe startet bei Medium Seed 91 aus Update
4.096 und verwendet dieselbe Fensterfolge, dasselbe
Trainingsbudget und dieselbe BPTT-Konfiguration wie
der Arm mit Zustandsweitergabe. Sie aktiviert zusätzlich
`--slow-state=0.995,0.005,0.02`. Die Werte sind als
Testkonfiguration gewählt. Die geplante Endpunktauswertung
vergleicht Loss und Historiennutzen auf denselben Zielen
bei Update 4.224. Der Lauf wartet auf das Ende des
Reset-Arms. Befehle und Logs liegen im Verzeichnis
`medium-slow-backbone-4096-to-4224.4bgrq0tm`.

Der CUDA-Probelauf mit langsamem Zustand schrieb nach
einem Update ein Modell- und ein Trainingsarchiv.
`continuous_bounds` ergab für diesen Export eine
obere Verstärkung von 0,998171 pro internem Schritt
und eine Schranke von 1,448107 für den absoluten
langsamen Zustand. Die Werte sind nach oben gerundet.

Bei zwei internen Schritten pro Token bleiben bei
gleicher Eingabe und gleichem Rauschen nach 16 gemeinsamen
Tokens höchstens 94,32 % und nach 256 höchstens 39,20 %
einer anfänglichen Differenz in der Maximalnorm.
Das ist eine obere Schranke in reeller Arithmetik
für Aktivität und langsamen Zustand. Sie belegt
Kontraktion und lässt langsameren Abbau zu als die
Schranke des Ausgangsexports. Ob der langsame Zustand
tatsächlich ältere Information für die Vorhersage
nutzbar macht, prüft die gepaarte Fortsetzung.

#### Gepaarter CUDA-Kurzlauf für den langsamen Zustand

Beide Arme starteten vom gleichen Medium-Trainingscheckpoint
(Seed 91, Update 4096) und verarbeiteten ein identisches Batch mit
512 Vorhersagen. Der Versuchsarm verwendete Retention 0,995, Input-Gain
0,005 und Kopplung 0,02. Die Kontrolle behielt die ursprüngliche Dynamik.
Die GPU-Auswertung verglich je acht identische Fenster pro Buch mit
acht Ziel-Token pro Fenster. Der Anfangszustand wurde pro Fenster
zurückgesetzt, bevor der jeweilige Präfix eingelesen wurde.

| Buch | Arm | Verlust bei 16 Präfix-Token | Verlust bei 2048 Präfix-Token | Differenz | Fenster besser / gleich / schlechter |
| --- | --- | ---: | ---: | ---: | ---: |
| 55 | Kontrolle | 5,770163 | 5,770163 | 0,000000 | 0 / 8 / 0 |
| 55 | Langsamer Zustand | 5,768915 | 5,769769 | +0,000854 | 3 / 0 / 5 |
| 16 | Kontrolle | 5,797921 | 5,797921 | 0,000000 | 0 / 8 / 0 |
| 16 | Langsamer Zustand | 5,801058 | 5,796791 | −0,004267 | 4 / 0 / 4 |

Die vollständigen kurzen Testausschnitte lagen für den langsamen Zustand
um 0,000611 bzw. 0,000714 Nats pro Token über der Kontrolle. Der langsamere
Zustand machte in dieser Stichprobe ältere Präfix-Token im Verlust
messbar, mit gegenläufigem mittlerem Effekt in den beiden Büchern.
Der einzelne Trainingsschritt verwendete Kontext 256. Für Aussagen über
den Nutzen längerer Trainingssequenzen steht der Lauf bis Update 4224 aus.
Die [Fensterwerte](medium-slow-backbone-update-4097-history.csv) enthalten
auch die Auswertungen mit 0 und 256 Präfix-Token. Die Befehlsmanifeste
liegen bei den Rohdaten unter `medium-slow-backbone-4096-to-4224.4bgrq0tm`.

### Gemessene Updatezeiten bei der Medium-Fortsetzung

Seed 91 startete auf beiden Seiten bei Update 4.096. Das gemeinsame
Kontextlimit war 256, mit 512 vorhergesagten Tokens pro Update.
Die Zeitmessung umfasst nur die Updates im laufenden gepaarten
Training. Sie umfasst keine Validierung, Archivierung oder Generierung.

| Checkpoint | Zusätzliche Vorhersagen je Modell | NERVA-Zeit (s) | Transformer-Zeit (s) | NERVA (Vorhersagen/s) | Transformer (Vorhersagen/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4.352 | 131.072 | 691,028 | 358,504 | 189,68 | 365,61 |
| 4.608 | 262.144 | 1.396,431 | 714,171 | 187,72 | 367,06 |
| 4.864 | 393.216 | 2.144,480 | 1.077,642 | 183,36 | 364,89 |

Für die zusätzlichen 768 Updates benötigte NERVA damit rund
das 1,99-Fache der Transformer-Updatezeit in diesem Lauf.
Die Werte gelten für die Ausführung unter der gleichzeitigen
Last der laufenden GPU-Versuche. Für einen Vergleich bei ähnlicher
zusätzlicher Updatezeit liegen NERVA bei 4.352 und der Transformer
bei 4.608 innerhalb von 23,143 Sekunden. Dieser Vergleich beginnt
bei bereits trainierten Checkpoints und misst daher ausschließlich
die Kosten der Fortsetzung. Die Rohwerte stehen als
`paired_update_budget` im Log unter `medium-cuda-8192-91.r1jo5khh`.

### Medium bei Update 4.864

Die archivierten Modelle aus Seed 91 wurden nach je 2.490.368
vorhergesagten Trainingstokens auf denselben Testauszügen wie bei
Update 4.096 verglichen. BPE, Kontextlimit 256 und Modellgrößen
(5.001.712 bzw. 5.001.536 Parameter) entsprachen dem Ausgangslauf.

| Testauszug | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 5,513610 | 5,566213 | 6,021248 |
| Buch 16 | 4.096 | 5,573306 | 5,668710 | 6,101106 |

Beide Modelle verbesserten ihren Verlust gegenüber Update 4.096
auf beiden Auszügen. NERVA lag um 0,052604 bzw. 0,095404 Nats
pro Token vor dem Transformer. Der Abstand verkleinerte sich auf
Buch 55 um 0,030566 Nats pro Token. Auf Buch 16 blieb er fast gleich.

Im Sampling mit Seed 73, Temperatur 0,8 und Top-p 1 trafen beide
Modelle null der 24 erwarteten Erstwörter. Von je 1.464
Zeichen-Vierergruppen waren 49 bei NERVA und 50 beim Transformer
Wiederholungen. Bei beiden Modellen teilten keine zwei Fortsetzungen
eine Fünfwortfolge. Diese Kennzahlen erlauben keine Aussage zur
Kohärenz. Das Laufprotokoll und das Befehlsmanifest liegen unter
`medium-cuda-8192-91.r1jo5khh`.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-4864-seed91-paired-sampling.tsv)

Der Bewertungsbogen enthielt erneut vier Paare je Buch
(Auswahl-Seed 243, Zuordnungs-Seed 41). Der Codex-Durchgang
verwendete dieselbe Skala von 0 bis 2. Je eine Ausgabe pro
Modell erhielt für einen verständlichen Teilabschnitt einen
Punkt. Das ergibt je 0,125 Punkte im Mittel, bei sechs
Gleichständen und je einem höheren Wert pro Modell.
Alle 16 Fortsetzungen erhielten für Zusammenhang 0.
Die Stichprobe umfasst einen Sampling-Seed und eine Bewertung.

[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-4864-seed91-blind-review.tsv)

### Medium bei vergleichbarer zusätzlicher Updatezeit

Vom gemeinsamen Startpunkt bei Update 4.096 wurden die Archive
an den oben bestimmten Zeitpunkten auf denselben Auszügen
ausgewertet. NERVA verarbeitete in 691,028 Sekunden 131.072
zusätzliche Vorhersagen. Der Transformer verarbeitete in
714,171 Sekunden 262.144. Das Zeitbudget des Transformers war
in diesem Vergleich rund 3,35 Prozent größer.

| Testauszug | Übergänge | NERVA bei 4.352 | Transformer bei 4.608 | Differenz zugunsten von NERVA |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 5,565412 | 5,632967 | 0,067555 |
| Buch 16 | 4.096 | 5,582009 | 5,693410 | 0,111401 |

Der Vorsprung bestand bei dieser Seed-91-Fortsetzung auch bei
ähnlicher gemessener Updatezeit. Am gemeinsamen Checkpoint 4.608
lag NERVA bei 5,554524 bzw. 5,577661. Der Transformer verbesserte
sich von 4.352 bis 4.608 auf Buch 55 und verschlechterte sich auf
Buch 16. Der Zeitvergleich umfasst die Fortsetzung ab 4.096 und
beide kurzen Testauszüge. Die Quellen sind `evaluation-4352.log`
und `evaluation-4608.log` unter `medium-cuda-8192-91.r1jo5khh`.

### Medium bei Update 4.224 mit Zustandsweitergabe und Reset

Beide CUDA-Arme verarbeiteten dieselben 262.144 zusätzlichen
Ziele ab Update 4.096 von Seed 91. Die Trainingsbefehle
unterschieden sich nur im Ausgabeziel und in der Behandlung
der Grenzen bei 256 Tokens. Der Reset-Arm setzte den Zustand
an diesen Grenzen zurück. Der andere reichte ihn weiter und
begrenzte die Gradientenausbreitung auf denselben Abschnitt.

| Nats pro Token | Weitergabe | Reset |
| --- | ---: | ---: |
| Validierungsvorschau | 5,641421 | 5,641389 |
| Buch 55, 3.961 Ziele | 5,478435044 | 5,478415538 |
| Buch 16, 4.096 Ziele | 5,530062288 | 5,529898316 |

Die CUDA-Präfixauswertung verwendete je Buch 64 Zielübergänge
an acht gemeinsamen Abschnittsgrenzen. Innerhalb jedes Arms
war der aggregierte Verlust mit 16, 256 und 2.048 Präfix-Tokens
bis zur ausgegebenen Genauigkeit identisch. Der Anstieg von
16 auf 2.048 Präfix-Tokens brachte damit in dieser Stichprobe
keinen messbaren Vorteil. Die Backbones beider Exporte haben
bei identischen Eingaben und identischem Rauschen ähnlich
große Kontraktionsschranken pro internem Schritt
(0,894591052 für Weitergabe und 0,894562890 für Reset).

Die Befehle und Rohdaten liegen als `carry-history.tsv` und
`reset-history.tsv` bei den Archiven im Messverzeichnis
`medium-document-state-4096-to-4224.9mwj_6wo`.

### Large nach 262.144 Trainingsübergängen in zwei Seeds

Seed 37 hat Update 1.024 mit 20.002.992 NERVA- und
20.002.816 Transformer-Parametern abgeschlossen. Die Tabelle
verwendet das erweiterte Korpus, Kontext 256 und dieselben
beiden Testauszüge wie der Größenvergleich mit Seed 17.
Der vollständige BPE-Tokenizer in beiden NERVA-Endarchiven
wurde verglichen und ist identisch (4.096 Einträge).

| Seed | Buch 55 NERVA | Buch 55 Transformer | Buch 16 NERVA | Buch 16 Transformer |
| --- | ---: | ---: | ---: | ---: |
| 17 | 6,791845 | 6,449754 | 6,728199 | 6,446758 |
| 37 | 6,775488 | 6,460800 | 6,713596 | 6,430872 |

Die Bigramm-Referenz erreichte 6,021248 bzw. 6,101106
Nats pro Token. Die Rangfolge blieb auf beiden Auszügen in
beiden Seeds gleich. Der NERVA-Rückstand zum Transformer war
bei Seed 37 mit 0,314688 und 0,282724 Nats pro Token kleiner
bzw. fast gleich groß. Die Fortsetzung von Seed 17 bei höherem
Budget und die Auswertung auf den längeren Testabschnitten
laufen separat. Für Seed 37 sind die Werte im abgeschlossenen
Trainingslog unter `large-cuda-1024-37.2_leqz42/run.log`
aufgeführt. Die erneute Auswertung aus beiden Archiven schreibt
`evaluation-1024.log` im selben Verzeichnis.

### Medium-Durchsatz am trainierten 5-Millionen-Modell

Der aktuelle gepackte CUDA-Trainingspfad wurde am Medium-Archiv aus
Update 4.096, Seed 91, mit dem CPU-Pfad verglichen. Jeder Versuch
lud dasselbe Archiv und trainierte genau ein Update mit den ersten
disjunkten 257-Token-Fenstern aus Buch 11. Die Messung schließt
das Laden aus. Je Batchgröße wurden drei CPU-/CUDA-Paare in
wechselnder Reihenfolge gemessen.

| Sequenzen | CPU, mediane Vorhersagen/s | CUDA, mediane Vorhersagen/s |
| ---: | ---: | ---: |
| 2 | 238,50 | 157,20 |
| 4 | 451,85 | 167,38 |
| 8 | 767,59 | 173,06 |

Die Verluste stimmten innerhalb jedes Paars bis zur ausgegebenen
Genauigkeit überein. Bei acht Sequenzen war der CPU-Durchsatz
unter der gemessenen Hintergrundlast rund 4,44-mal so hoch.
Die Messung verwendet die jeweilige Batchgröße auch als
CPU-Arbeiterzahl. Sie vergleicht Trainingspfade auf diesem Host.

Eine separate Stichprobe während der parallelen Versuche ergab in
41 GPU-Abfragen im Abstand von 500 ms eine mittlere Auslastung
von 5 % und einen Median von 3 %. Diese Werte sind geräteweit.
Der gepackte Iterationspfad aggregiert Kanten und sammelt
Trainingsdaten auf dem Host. Der CUDA-Übergang lädt pro internem
Schritt vorbereitete Zeilen hoch und liest die nächsten Zustände
zurück. Die Gerätelast allein quantifiziert die jeweilige Dauer
dieser Anteile nicht.

Die Rohdaten stehen unter `gpu-concurrency.Ie8Ckh` in
`medium-training.tsv`, `gpu.csv` und `processes.txt`.

Die erneute Auswertung aus beiden Large-Archiven von Seed 37
reproduzierte die Testverluste des Trainingslogs bis zur
ausgegebenen Genauigkeit. Im Sampling mit Seed 73, Temperatur
0,8 und Top-p 1 traf keines der Modelle das erwartete Erstwort
auf den 24 Prompts. NERVA wiederholte 35 der 1.464 Zeichen-
Vierergruppen, der Transformer 30. Keine Fünfwortfolge kam
modellintern in zwei verschiedenen Fortsetzungen vor.

Der Codex-Bewertungsdurchgang verwendete acht Paare mit verdeckter
Zuordnung, je vier pro Buch (Auswahl-Seed 243, Zuordnungs-Seed 41).
Ein Transformer-Text enthielt einen verständlichen Teilsatz.
Die mittlere Verständlichkeit auf der Skala 0 bis 2 lag bei
0,125 für den Transformer und 0 für NERVA. Alle 16 Texte
erhielten für Zusammenhang 0. Die Stichprobe umfasst einen
Sampling-Seed und eine Bewertung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-1024-seed37-paired-sampling.tsv) ·
[Bewertungsbogen](text-pilot-gutenberg-expanded-large-update-1024-seed37-blind-review.tsv)

### Large mit Seed 37 auf den zusätzlichen Testabschnitten

Die Archive bei Update 1.024 wurden auf den zurückgehaltenen
Texten hinter den kurzen Testauszügen ausgewertet. Das sind
die gleichen Abschnitte und Zielpositionen wie in der
Messung mit Seed 17 bei Update 2.048.

| Abschnitt | Ziele | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 6,720523 | 6,379699 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 6,749150 | 6,430483 | 6,082428 |

NERVA lag um 0,340824 und 0,318666 Nats pro Token hinter dem
Transformer. Beide trainierten Modelle lagen auf beiden
Abschnitten hinter dem Bigramm. Damit blieb die Reihenfolge
aus den kurzen Testauszügen für diesen Seed auch auf den
77.364 zusätzlichen Zielen erhalten. Befehl und Ergebnis
liegen unter `large-remainder-1024-seed37`. Der Vergleich
mit Seed 17 bei identischem Updatebudget ist eingereiht.

### Large-Durchsatz am trainierten 20-Millionen-Modell

Dieselbe gepaarte CPU-/CUDA-Methode wurde auf das Large-Archiv
aus Seed 37 bei Update 1.024 angewandt, mit drei Messpaaren pro
Batchgröße und je 256 Zielübergängen pro Sequenz aus Buch 11.

| Sequenzen | CPU, mediane Vorhersagen/s | CUDA, mediane Vorhersagen/s |
| ---: | ---: | ---: |
| 1 | 34,05 | 60,34 |
| 2 | 59,28 | 64,33 |
| 4 | 98,73 | 72,25 |

CUDA war mit einer Sequenz 1,77-mal so schnell wie der CPU-Pfad
und hatte mit zwei Sequenzen einen kleinen Vorsprung. Bei vier
Sequenzen erreichte die CPU in dieser Stichprobe den höheren
Durchsatz. Die größte absolute Differenz zwischen gepaarten
Trainingsverlusten betrug 0,000000477 Nats pro Token. Die
Messung erfasst ein einzelnes Update je Archivwiederaufnahme
unter der laufenden Hintergrundlast. Die Rohwerte stehen in
`gpu-concurrency.Ie8Ckh/large-training.tsv`.

### Zeitanteil der kontinuierlichen CUDA-Übergänge bei Medium

Ein separater Release-Build instrumentierte die kontinuierliche
Zellberechnung im CUDA-Backend. Die Messung erfasste je Update
512 Aufrufe, zwei interne Schritte pro Tokenposition. Gemessen
wurden das Vorbereiten der CUDA-Puffer, die Übertragung samt
Kernel und Synchronisation sowie das Aufbereiten des Ergebnisses.
Die CPU-Kantenaggregation vor dem Backend-Aufruf und die
CUDA-Operationen des Token-Heads sind darin nicht enthalten.

| Sequenzen | Medianer Anteil an der gesamten Updatezeit | Bereich über drei Updates |
| ---: | ---: | ---: |
| 2 | 3,30 % | 2,57–3,48 % |
| 8 | 1,97 % | 1,56–2,96 % |

Der instrumentierte Build verwendete dieselben Modellarchive
und Fenster wie der obige Medium-Durchsatztest. Alle sechs
CUDA-Verluste waren bis zur ausgegebenen Genauigkeit identisch
zum uninstrumentierten Build. Die gemessene Zeit der
Zellübergänge erklärt nur einen kleinen Teil der Updatezeit
unter der laufenden Last. Der nächste Profiling-Durchgang
misst deshalb die gesamte Backbone-Vorwärtsrechnung, die
CUDA-Projektion und die rekurrente Rückwärtsrechnung getrennt.
Die Messdateien liegen unter `gpu-concurrency.Ie8Ckh` als
`instrumented-medium.tsv` und `instrumented-medium-components.log`.

### Medium bei Update 4.096 in zwei Trainingsseeds

Seed 37 hat die gepaarte Fortsetzung ab Update 2.816
abgeschlossen. Bei Update 4.096 hatten beide Architekturen
je 2.097.152 Trainingstokens vorhergesagt. Die Modellgrößen,
das 4.096-Token-BPE-Vokabular und der Kontext von 256 Tokens
entsprechen dem Vergleich mit Seed 91.

| Seed | Buch 55 NERVA | Buch 55 Transformer | Buch 16 NERVA | Buch 16 Transformer |
| --- | ---: | ---: | ---: | ---: |
| 37 | 5,566293 | 5,670173 | 5,600060 | 5,705893 |
| 91 | 5,576909 | 5,660079 | 5,601054 | 5,697082 |

In Seed 37 betrug der Vorsprung 0,103881 bzw. 0,105833 Nats
pro Token. Beide Modelle lagen in beiden Seeds unter dem
Bigramm-Verlust von 6,021248 bzw. 6,101106. Die Messung
erfasst 3.961 bzw. 4.096 Übergänge auf den kurzen Testauszügen.
Die Verluste für Seed 37 stammen aus dem veröffentlichten
Endpunkt unter `medium-cuda-4096-37.o4sral24/run.log`.

### Medium-Trainingsversuch mit CUDA-Head

Der gepackte CUDA-Trainingspfad wählte für den Medium-Checkpoint
bei Update 4.096 den CPU-Head. Ein separater Messbuild ließ
denselben CUDA-Head-Pfad zu, der bei größeren Matrizen verwendet
wird. Dazu wurde in der Messvariante nur die Mindestgröße der
Head-Matrix entfernt. Beide Builds verwendeten dieselben
Archive und Fenster, mit je drei Messpaaren pro Batchgröße.

| Sequenzen | CUDA mit CPU-Head, mediane Vorhersagen/s | CUDA mit CUDA-Head, mediane Vorhersagen/s |
| ---: | ---: | ---: |
| 2 | 115,25 | 245,60 |
| 8 | 154,75 | 383,40 |

Die Verluste waren für alle Paare bis zur ausgegebenen
Genauigkeit identisch. Die Varianten liefen nacheinander unter
Hintergrundlast. Auch die separat gemessenen CPU-Mediane
variierten zwischen den Läufen (232,18 gegenüber 177,25 bei
zwei und 743,34 gegenüber 847,10 bei acht Sequenzen).
Die Ergebnisse belegen den höheren beobachteten CUDA-Durchsatz
dieser Messvariante. Daraus folgt noch keine allgemeine
Größenschwelle. Die Rohwerte sind `wave-medium.tsv` und
`wave-medium-cuda-head.tsv` unter `gpu-concurrency.Ie8Ckh`.
Ein gepaarter Lauf prüft vier aufeinanderfolgende Updates.

### Large auf den zusätzlichen Testabschnitten in zwei Seeds

Die gepaarten Large-Archive von Seed 17 bei Update 1.024
wurden auf denselben 33.961 und 43.403 Zielübergängen wie
Seed 37 bei Update 1.024 ausgewertet.

| Seed | Buch 55 NERVA | Buch 55 Transformer | Buch 16 NERVA | Buch 16 Transformer |
| --- | ---: | ---: | ---: | ---: |
| 17 | 6,724429 | 6,399455 | 6,761205 | 6,428577 |
| 37 | 6,720523 | 6,379699 | 6,749150 | 6,430483 |

Die Rangfolge reproduzierte sich auf beiden Abschnitten.
Der Bigramm-Verlust lag bei 5,991682 und 6,082428. Die
Ergebnisse für Seed 17 liegen unter
`large-remainder-1024-seed17/evaluation.log`.

### Vier aufeinanderfolgende Medium-Updates mit CUDA-Head

Die beiden Messbuilds setzten dasselbe Trainingsarchiv aus
Seed 91, Update 4.096, bis Update 4.100 fort. Beide sahen
2.048 zusätzliche Übergänge in identischer Reihenfolge.
Die Trainingszeit betrug 12,296 Sekunden mit CPU-Head und
7,069 Sekunden mit CUDA-Head. Die beiden Testverluste lagen
für beide Varianten bei 5,589588574 und 5,611489952.
Der binäre Vergleich bestätigte identische Modell- und
Trainingsarchive, einschließlich des Optimiererzustands.
Es handelt sich um einen gepaarten Lauf unter Hintergrundlast.
Die Befehle und Archive liegen in
`gpu-concurrency.Ie8Ckh/medium-cuda-head-replay-4100`.

Commit `42b75ee` senkt die Mindestgröße auf 2.400.000
Head-Koeffizienten (Medium hat 2.469.888). Die Mindestzahl
von 128 Vorhersagen je gepacktem Aufruf bleibt bestehen.
Die getestete Fortsetzung von Seed 37 bis Update 8.192
verwendet den Build dieses Commits. Sie setzt beide
Archive bei Update 4.096 fort und protokolliert die
gepaarten Zwischenstände jeweils nach 256 Updates.
Befehle und Endpunktauswertung liegen unter
`medium-cuda-8192-37-gpu-head.lvubz_2s`.

### Rekurrente Rückwärtsrechnung mit CUDA-Head

Der instrumentierte Medium-Messbuild erfasste drei CUDA-Updates
pro Batchgröße. Bezugsgröße ist die Laufzeit der gepackten
Berechnung einschließlich Aufbau und Auslesen der Projektion,
vor der anschließenden Zusammenführung und dem Optimizer-Schritt.

| Sequenzen | Backbone vorwärts | CUDA-Head-Aufrufe | Rekurrente Rückwärtsrechnung |
| ---: | ---: | ---: | ---: |
| 2 | 23,5 % | 9,5 % | 63,1 % |
| 8 | 20,0 % | 6,8 % | 69,8 % |

Die Tabelle zeigt je Messpunkt den Median seines Anteils an der
Laufzeit. Daher müssen sich die Spalten nicht auf eine gemeinsame
Summe ergänzen. Die rekurrente Rückwärtsrechnung war bei beiden
Batchgrößen der größte der gemessenen Abschnitte. Sie läuft
sequenziell innerhalb einer Sequenz. Die getrennten Tapes am Ende
eines gepackten Aufrufs lassen sich auf CPU-Arbeiter verteilen,
während die Gradientenreduktion in Sequenzreihenfolge bleibt.
Der Vergleich eines solchen Builds mit dem seriellen Pfad läuft
unter `medium-parallel-backward.KRkxSy`. Die Profiling-Rohdaten
liegen in `gpu-concurrency.Ie8Ckh/wave-medium-cuda-head.log`.

### Parallele Rückwärtsrechnung für unabhängige Sequenzen

Der erste Vergleich mit paralleler Rückwärtsrechnung an den
Sequenzenden verwendete Medium, Seed 91, Update 4.096 und dieselben
257-Token-Fenster aus Buch 11. Beide Builds verwendeten den
CUDA-Head. Die Tabelle verwendet je drei vollständige BPTT-Updates.

| Sequenzen | CUDA seriell, mediane Vorhersagen/s | CUDA parallel, mediane Vorhersagen/s |
| ---: | ---: | ---: |
| 2 | 320,26 | 373,60 |
| 8 | 422,51 | 774,64 |

In allen Messpaaren stimmten die Trainingsverluste bis zur
ausgegebenen Genauigkeit überein. Die Messreihen liefen
nacheinander unter Hintergrundlast. Der separate CPU-Pfad
erreichte bei acht Sequenzen 907,92 bzw. 867,99 Vorhersagen
pro Sekunde. Die Versuche messen den Durchsatz für jeweils
ein Update nach dem erneuten Laden des Archivs.

Commit `c51313d` verwendet bis zu vier CPU-Arbeiter für die
restlichen Tapes und reduziert die Gradienten weiterhin in
Sequenzreihenfolge. Der Durchsatzvergleich liegt unter
`medium-parallel-backward.KRkxSy`. Ein Folgeversuch unter
`medium-parallel-bptt-windows.s5a_d8yx` misst zusätzlich die
Parallelisierung an den inneren 256-Token-Grenzen für
1.024-Token-Trainingssequenzen.

### Archivvergleich über vier Medium-Updates mit parallelem BPTT

Die Builds trainierten ab demselben Medium-Archiv (Seed 91,
Update 4.096) jeweils vier Updates. Innerhalb jedes Paars waren
Fenster, Lernraten und CUDA-Head identisch.

| Konfiguration | Zusätzliche Ziele | Seriell (s) | Parallel (s) |
| --- | ---: | ---: | ---: |
| Volles BPTT, Kontext 256 | 2.048 | 6,528 | 5,514 |
| BPTT-Fenster 256, Kontext 1.024 | 8.192 | 19,621 | 16,213 |

Die binären Modell- und Trainingsarchive einschließlich
Optimiererzustand waren innerhalb beider Paare identisch.
Beim abgeschnittenen BPTT sank die gemessene Trainingszeit
in dieser Wiederholung um 17,4 Prozent. Die Reihen liefen
nacheinander unter Hintergrundlast. Die Konfiguration mit
1.024 Tokens verwendet die Fensterparallelisierung von
Commit `45106ea`. Rohdaten und Befehle liegen in
`medium-parallel-backward.KRkxSy/full-bptt` sowie
`medium-parallel-bptt-windows.s5a_d8yx`.

### Medium bei Update 5.120

Die gepaarten Archive von Seed 91 wurden nach je 2.621.440
Trainingsübergängen auf denselben Testauszügen geprüft.
Vokabular und Kontext blieben bei 4.096 bzw. 256 Tokens.

| Testauszug | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 5,515462 | 5,582178 | 6,021248 |
| Buch 16 | 4.096 | 5,559470 | 5,659258 | 6,101106 |

Der NERVA-Vorsprung lag bei 0,066716 und 0,099787 Nats pro
Token. Gegenüber Update 4.864 stieg der Verlust auf Buch 55
für beide Modelle leicht an und sank auf Buch 16.

Bei Sampling-Seed 73 (Temperatur 0,8, Top-p 1) traf keines
der Modelle das erwartete Erstwort in den 24 Prompts.
NERVA wiederholte 24 von 1.464 Zeichen-Vierergruppen,
der Transformer 33. Bei beiden Modellen teilten keine
zwei Fortsetzungen eine Fünfwortfolge. Der Codex-Durchgang
über acht Paare mit verdeckter Modellzuordnung fand je
einen verständlichen Teilabschnitt pro Modell, entsprechend
0,125 Punkten im Mittel. Alle 16 Fortsetzungen erhielten
für Zusammenhang 0. Die Stichprobe umfasst einen Sampling-Seed
und eine Bewertung (Auswahl-Seed 243, Zuordnungs-Seed 41).

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-5120-seed91-paired-sampling.tsv) ·
[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-5120-seed91-blind-review.tsv)

### Trainierter langsamer Speicher bei Update 4.224

Die Variante mit langsamem Zustand setzte dieselbe Medium-Version
aus Seed 91 und Update 4.096 über dieselben 262.144 Zielübergänge
fort wie der Arm mit Zustandsweitergabe. Beide nutzten Kontext
1.024 mit BPTT-Fenstern von 256 Tokens. Der langsame Zustand
verwendete Retention 0,995, Input-Gain 0,005 und Kopplung 0,02.
Auf den vollständigen kurzen Testauszügen lag er bei 5,479050292
und 5,531180233. Das waren 0,000615 und 0,001118 Nats pro
Token mehr als bei Zustandsweitergabe ohne langsamen Zustand.

Bei den acht ausgewählten Abschnittsgrenzen pro Buch und je acht
Zielübergängen pro Grenze ergaben sich folgende CUDA-Werte.

| Buch | Arm | Präfix 0 | Präfix 16 | Präfix 256 | Präfix 2.048 |
| --- | --- | ---: | ---: | ---: | ---: |
| 55 | Weitergabe | 5,697405 | 5,657129 | 5,657129 | 5,657129 |
| 55 | Langsamer Zustand | 5,694843 | 5,652405 | 5,655466 | 5,656159 |
| 16 | Weitergabe | 5,792884 | 5,722541 | 5,722541 | 5,722541 |
| 16 | Langsamer Zustand | 5,797887 | 5,726271 | 5,721885 | 5,721504 |

Der Übergang von 16 auf 2.048 Präfix-Tokens erhöhte den
Verlust beim langsamen Zustand auf Buch 55 um 0,003754
und senkte ihn auf Buch 16 um 0,004767 Nats pro Token.
Die Vorzeichen aus dem Kurzlauf blieben damit erhalten.
Für den fertigen Export beträgt die gewichtete
Kontraktionsschranke 0,999797152 pro internem Schritt,
aufgerundet. Bei identischen Eingaben und identischem Rauschen
ergibt das mit zwei Schritten pro Token nach 256 gemeinsamen
Tokens eine obere Schranke von rund 90,13 Prozent der
anfänglichen Zustandsdifferenz in reeller Arithmetik.
Das ist eine Schranke für die Dynamik. Der Nutzen der älteren
Tokens für die Vorhersage blieb in der Stichprobe vom Buch
abhängig.

Die Rohdaten stehen unter
`medium-slow-backbone-4096-to-4224.4bgrq0tm/history.tsv`.
Die Auswertung auf den längeren, disjunkten Buchabschnitten
läuft an 73 gemeinsamen Grenzen und vergleicht den langsamen
Zustand mit Zustandsweitergabe und Reset getrennt je Fenster.

### Langpräfixe auf den disjunkten Abschnitten bei Update 4.224

Die CUDA-Auswertung verglich alle drei Archive desselben
Medium-Trainingsseeds an 73 identischen Abschnittsgrenzen.
Es wurden 584 Zielübergänge mit 0, 16, 256 und 2.048
Präfix-Tokens ausgewertet. Das Auswertungsskript prüft, dass
Dokument, Startposition, Zielanzahl und Präfixlänge
übereinstimmen, und weist fehlende Fenster zurück.

| Abschnitt | Variante | Verlust bei 2.048 | Änderung ab 16 | Fenster besser / gleich / schlechter |
| --- | --- | ---: | ---: | ---: |
| Buch 55 | Langsamer Zustand | 5,047346 | −0,005605 | 19 / 0 / 13 |
| Buch 55 | Weitergabe | 5,048939 | 0,000000 | 0 / 32 / 0 |
| Buch 55 | Reset | 5,048514 | 0,000000 | 0 / 32 / 0 |
| Buch 16 | Langsamer Zustand | 5,350535 | −0,004346 | 23 / 0 / 18 |
| Buch 16 | Weitergabe | 5,351911 | 0,000000 | 0 / 41 / 0 |
| Buch 16 | Reset | 5,352085 | 0,000000 | 0 / 41 / 0 |

Der langsame Zustand nutzte den längeren Präfix im Mittel auf
beiden zusätzlichen Abschnitten. Der mittlere Vorsprung vor
dem jeweils besten Kontrollarm bei 2.048 Präfix-Tokens betrug
0,001168 und 0,001376 Nats pro Token. Auf 31 der 73 Fenster
erhöhte der längere Präfix den Verlust der langsamen Variante.
Die Messung betrifft einzelne Zielpositionen aus zwei Büchern
und einen Trainingsseed. Ob der Effekt bei einer neuen
Initialisierung erhalten bleibt, prüft dieselbe Fortsetzung
aus Seed 37. Ihr Kontrollarm hat Update 4.097 erreicht.

Die TSV-Dateien und die Auswertung `extended-comparison.json`
liegen unter `medium-slow-backbone-4096-to-4224.4bgrq0tm`.
Der Folgelauf liegt unter
`medium-slow-state-seed37-4096-to-4224.yoq89ce7`.

### Erstes reguläres Medium-Trainingssegment mit CUDA-Head

Die Fortsetzung von Seed 37 erreichte Update 4.352 mit dem
CUDA-Head-Build `42b75ee`. Beide Archive starteten bei 4.096
und verarbeiteten je 131.072 zusätzliche Vorhersagen. Die
protokollierten Updatezeiten umfassen keine Validierung,
Archivierung oder Generierung.

| Lauf | NERVA Vorhersagen/s | Transformer Vorhersagen/s | NERVA-/Transformer-Updatezeit |
| --- | ---: | ---: | ---: |
| Seed 37, CUDA-Head | 345,53 | 359,86 | 1,041 |
| Seed 91, CPU-Head | 189,68 | 365,61 | 1,928 |

Beim CUDA-Head-Lauf betrugen die Updatezeiten 379,333 Sekunden
für NERVA und 364,233 für die Referenz. Die zwei Zeilen
stammen aus regulären Fortsetzungen mit unterschiedlichen
Seeds und Hintergrundlasten. Die kausale Prüfung des
Head-Wechsels ist der kontrollierte Vier-Update-Vergleich
mit denselben Archiven. Der erste reguläre Zwischenstand
aus Seed 37 erreichte 5,659953556 Nats pro Token in der vollen
NERVA-Validierung. Die gepaarte Testauswertung läuft aus
beiden veröffentlichten Archiven unter
`medium-cuda-8192-37-gpu-head.lvubz_2s`.

### Medium nach dem regulären CUDA-Head-Segment

Der gepaarte Seed-37-Checkpoint bei Update 4.352 lag nach je
2.228.224 vorhergesagten Trainingstokens auf beiden Auszügen
vor der Transformer-Referenz.

| Testauszug | Übergänge | NERVA | Transformer |
| --- | ---: | ---: | ---: |
| Buch 55 | 3.961 | 5,573005 | 5,653337 |
| Buch 16 | 4.096 | 5,579548 | 5,684761 |

Der Vorsprung betrug 0,080332 und 0,105214 Nats pro Token.
Bei Sampling-Seed 73 traf keines der Modelle das erwartete
Erstwort in den 24 Prompts. NERVA wiederholte 15 von 1.464
Zeichen-Vierergruppen, der Transformer 27.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-4352-seed37-paired-sampling.tsv)

### Drei Sampling-Seeds für Medium bei Update 5.120

Die Medium- und Transformer-Archive von Trainingsseed 91
wurden auf den 24 festen Prompts mit den Sampling-Seeds
73, 149 und 223 ausgewertet. Für alle Ausgaben galten
Temperatur 0,8 und Top-p 1. Unter 72 Fortsetzungen pro
Modell traf NERVA null erwartete Erstwörter, der Transformer
eines. NERVA wiederholte 75 von 4.392 Zeichen-Vierergruppen,
der Transformer 115. Innerhalb jedes Sampling-Seeds
kam in keinem Modell eine gemeinsame Fünfwortfolge zwischen
verschiedenen Fortsetzungen vor. Die Codex-Stichprobe zur
Verständlichkeit und zum Zusammenhang betraf weiterhin
Seed 73. Die Wiederholungszahlen bewerten keinen Zusammenhang.

[Alle 144 Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-5120-seed91-three-sampling-seeds.tsv)

### Large bei Update 2.560

Seed 17 verarbeitete auf beiden Seiten je 655.360
Trainingsübergänge. Seit dem gepaarten Startpunkt bei
Update 2.048 kamen 131.072 Übergänge hinzu. Beide Modelle
wurden auf denselben kurzen Testauszügen ausgewertet.

| Testauszug | Übergänge | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55 | 3.961 | 6,264717 | 5,973655 | 6,021248 |
| Buch 16 | 4.096 | 6,268986 | 6,015143 | 6,101106 |

NERVA verbesserte seinen Testverlust gegenüber Update 2.048
um 0,131314 und 0,099286 Nats pro Token. Der Rückstand zum
Transformer sank von 0,358220 auf 0,291062 in Buch 55 und
von 0,331639 auf 0,253843 in Buch 16. Der Transformer
unterschritt den Bigramm-Verlust erstmals in dieser
Fortsetzung auf beiden kurzen Auszügen. Die beiden
Trainingspfade benötigten für das zusätzliche Budget
2.080,997 bzw. 1.982,431 Sekunden reine Updatezeit.

Die Rohdaten stehen in `evaluation-2560.log` und `run.log`
unter `large-cuda-4096-17.ag52s7ej`. Das Training wird
gepaart bis Update 4.096 fortgesetzt.

### Decoding-Vergleich am Medium-Checkpoint 5.120

Die NERVA- und Transformer-Archive von Trainingsseed 91
blieben während der Auswertung byteidentisch. Beide Modelle
erhielten dieselben 24 Prompts. Die Sampling-Varianten
verwendeten Seed 73. Gegenüber der Kontrolle wurde entweder
die Temperatur von 0,8 auf 0,6 gesenkt oder Top-p von 1 auf
0,9. Greedy verwendete keine Zufallsauswahl.

| Decoding | NERVA Erstwörter / 24 | Transformer Erstwörter / 24 | Vierergruppen-Wiederholungen NERVA / Transformer |
| --- | ---: | ---: | ---: |
| Sampling, Temperatur 0,8, Top-p 1 | 0 | 0 | 24 / 33 |
| Sampling, Temperatur 0,6, Top-p 1 | 0 | 1 | 24 / 35 |
| Sampling, Temperatur 0,8, Top-p 0,9 | 1 | 0 | 22 / 34 |
| Greedy | 0 | 0 | 101 / 413 |

Pro Zelle wurden 1.464 Zeichen-Vierergruppen betrachtet.
Beim Greedy-Decoding wiederholte NERVA dieselbe Fünfwortfolge
in 14 von 24 Fortsetzungen, der Transformer seine häufigste
Folge in fünf. Bei den Sampling-Varianten teilten innerhalb
eines Modells keine zwei Ausgaben eine Fünfwortfolge.

Ein Codex-Durchgang bewertete dieselben vier Prompts (zwei
pro Buch) für jede Einstellung in gemischter Reihenfolge
mit verdeckter Modellzuordnung. Eine NERVA-Ausgabe mit
Standardsampling enthielt einen verständlichen Teilabschnitt.
Ein NERVA-Greedy-Text knüpfte mit einem verständlichen
Teilsatz an und verlor anschließend den Zusammenhang. Die
anderen 30 Texte erhielten in beiden Merkmalen null Punkte.
Keine Fortsetzung hielt einen zusammenhängenden Text aufrecht.
Die Auswahl- und Zuordnungs-Seeds waren 243 und 41.

[Alle 192 Fortsetzungen](text-pilot-gutenberg-expanded-medium-update-5120-decoding.tsv) ·
[Bewertungsbogen](text-pilot-gutenberg-expanded-medium-update-5120-decoding-review.tsv)

Am Large-Checkpoint 2.560 traf bei Sampling-Seed 73
(Temperatur 0,8, Top-p 1) keines der Modelle das erwartete
Erstwort in den 24 Prompts. NERVA wiederholte 33, der
Transformer 35 von 1.464 Zeichen-Vierergruppen. Je Modell
kam keine Fünfwortfolge in mehreren Fortsetzungen vor.

Der Codex-Durchgang mit verdeckter Modellzuordnung bewertete
vier Paare je Buch (Auswahl-Seed 243, Zuordnungs-Seed 41).
Ein Transformer-Text enthielt einen verständlichen
Teilabschnitt. Die mittlere Verständlichkeit auf der Skala
0 bis 2 lag bei 0,125 für den Transformer und 0 für NERVA.
Alle 16 Fortsetzungen erhielten für Zusammenhang 0. Die
Stichprobe umfasst einen Sampling-Seed und eine Bewertung.

[Sampling-Fortsetzungen](text-pilot-gutenberg-expanded-large-update-2560-seed17-paired-sampling.tsv) ·
[Bewertungsbogen](text-pilot-gutenberg-expanded-large-update-2560-seed17-blind-review.tsv)

### Größeres Trainingsbudget für Medium

Für Seed 91 ist eine gepaarte Fortsetzung von Update 8.192
bis 16.384 eingereiht. Sie erhöht das Budget von 4.194.304
auf 8.388.608 vorhergesagte Trainingstokens je Modell.
Die Fenster werden weiterhin aus demselben Korpus gezogen.
Das Budget drückt die Zahl der Trainingsziele aus und ist
kein Maß für die Zahl einzigartiger beobachteter Tokens.

Der Lauf übernimmt beide finalen Trainingsarchive erst nach
verifiziertem Abschluss des Vorgängers. Er verwendet den
geprüften Build mit GPU-Head und paralleler BPTT-Rückrechnung.
Kontext, Batchgröße, Lernraten und Referenz bleiben wie im
bisherigen Medium-Lauf. Das Befehlsmanifest, der gepinnte
Build mit Prüfsumme und die Endpunktauswertung liegen unter
`medium-cuda-16384-91.7hgvhig_`. Die Ergebnisse dieses Budgets
stehen aus.

### Größeres Trainingsbudget für Large

Für Seed 17 ist die gepaarte Fortsetzung von Update 4.096
bis 8.192 eingereiht. Sie erhöht das Budget von 1.048.576
auf 2.097.152 vorhergesagte Trainingstokens je Modell.
Das entspricht dem Tokenbudget des Medium-Vergleichs bei
Update 4.096. Batchgröße und Zahl der Updates bleiben
größenspezifisch.

Der Lauf übernimmt ausschließlich die verifizierten
Endarchive des direkten Vorgängers. Der festgehaltene
CUDA-Build, die Prüfsumme, das Trainingsmanifest und der
Befehl für die Endpunktauswertung liegen unter
`large-cuda-8192-17.4a79jaiw`.

### Langsamer Medium-Speicher bei Update 4.224 mit Seed 37

Die Wiederholung aus Seed 37 schloss das Training ab.
Zustandsweitergabe und langsamer Zustand starteten vom
gleichen Checkpoint bei Update 4.096 und trainierten je
262.144 Zielübergänge in denselben 1.024-Token-Fenstern
mit BPTT-Fenster 256.

| Testauszug | Weitergabe | Langsamer Zustand |
| --- | ---: | ---: |
| Buch 55 | 5,484129168 | 5,484663432 |
| Buch 16 | 5,527426422 | 5,528590798 |

Der zusätzliche Verlust der langsamen Variante betrug auf
den kurzen Testauszügen 0,000534 und 0,001164 Nats pro
Token. Damit blieb die Richtung der Änderung aus Seed 91
auf beiden kurzen Auszügen erhalten. Der gepaarte Vergleich
identischer Zielpositionen mit längeren Präfixen läuft unter
`medium-slow-state-seed37-4096-to-4224.yoq89ce7`.

### Medium bei Update 5.632 auf längeren Testabschnitten

Die gepaarten Archive von Seed 91 wurden nach je 2.883.584
Trainingsübergängen auf den 77.364 zusätzlichen Testübergängen
bewertet. Dieselben Abschnitte dienten beim Vergleich bei
Update 4.096 als Testdaten. Die gezeigten Verluste sind Nats
pro Token.

| Abschnitt | Ziele | NERVA 4.096 | Transformer 4.096 | NERVA 5.632 | Transformer 5.632 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 5,506089 | 5,610014 | 5,431055 | 5,556063 |
| Buch 16, nach dem Auszug | 43.403 | 5,611974 | 5,689678 | 5,538687 | 5,633677 |

Beide Modelle verbesserten ihren Verlust auf beiden
Abschnitten. Der NERVA-Vorsprung stieg von 0,103926 auf
0,125008 und von 0,077704 auf 0,094991 Nats pro Token.
Die Bigramm-Referenz lag bei 5,991682 und 6,082428. Dieser
Vergleich betrifft denselben Trainingsseed, dieselben
Testbücher und ein gleiches Budget an Trainingsübergängen.
Das Befehlsmanifest und die Rohwerte liegen unter
`medium-remainder-5632.ayggjqq3`.

### Replikation des Langpräfix-Effekts mit Seed 37

Alle vier Historienlängen verwendeten dieselben 73 Fenster
wie die Auswertung mit Seed 91. Die Zielpositionen und
Tokenanzahlen wurden fensterweise abgeglichen. Die folgende
Änderung ist der Verlust mit 2.048 Präfix-Tokens abzüglich
des Verlusts mit 16 Präfix-Tokens.

| Seed | Abschnitt | Langsamer Zustand | Weitergabe | Fenster mit kleinerem / größerem Verlust beim langsamen Zustand |
| --- | --- | ---: | ---: | ---: |
| 37 | Buch 55 | −0,005829 | 0,000000 | 21 / 11 |
| 37 | Buch 16 | −0,004053 | 0,000000 | 23 / 18 |
| 91 | Buch 55 | −0,005605 | 0,000000 | 19 / 13 |
| 91 | Buch 16 | −0,004346 | 0,000000 | 23 / 18 |

Bei 2.048 Präfix-Tokens lag der langsame Zustand in Seed 37
um 0,001860 und 0,001029 Nats pro Token vor der Weitergabe
ohne langsamen Zustand. Der Effekt ist damit für zwei Seeds
auf derselben Stichprobe belegt. Die Analyse betrifft
die Vorhersageverluste an ausgewählten Textpositionen.
Der getrennte Tauschversuch mit gleich langen Präfixen und
identischem jüngstem Kontext prüft, ob der passende ältere
Text den beobachteten Vorteil erklärt.

In Seed 37 lagen die berechneten Kontraktionsschranken pro
internem Schritt bei 0,999866078 für den langsamen Zustand
und 0,894724649 für die Weitergabe ohne langsamen Zustand,
jeweils aufgerundet. Sie setzen gleiche Eingaben und gleiches
Rauschen während der gemeinsamen Fortsetzung voraus.
Rohdaten und `extended-comparison.json` liegen unter
`medium-slow-state-seed37-4096-to-4224.yoq89ce7`.

### Passender und vertauschter Langpräfix bei identischer Länge

Bei den vier Medium-Exporten aus Update 4.224 wurden dieselben
73 Fenster mit je 2.048 Präfix-Tokens erneut ausgewertet. Für
jedes Ziel blieb der jüngste Eingabeabschnitt von 16 Tokens
unverändert. Der ältere Inhalt stammte im Tauscharm aus einem
nicht überlappenden Fenster desselben Buchabschnitts. Die
Zielpositionen und die Anzahl der Vorhersagen waren identisch.

| Seed | Abschnitt | Langsamer Zustand, Tausch minus Original | Weitergabe, Tausch minus Original | Fenster schlechter / gleich / besser im langsamen Tauscharm |
| --- | --- | ---: | ---: | ---: |
| 37 | Buch 55 | +0,000737 | 0,000000 | 20 / 0 / 12 |
| 37 | Buch 16 | +0,000684 | 0,000000 | 26 / 0 / 15 |
| 91 | Buch 55 | +0,000720 | 0,000000 | 19 / 0 / 13 |
| 91 | Buch 16 | +0,000974 | 0,000000 | 25 / 0 / 16 |

Der passende ältere Text war mit langsamem Zustand in beiden
Seeds und auf beiden Buchabschnitten im Mittel leicht besser.
Der Tausch erhöhte den Verlust in 90 von 146
Seed-Fenster-Paaren. Beim normalen Zustand waren alle
Fensterverluste bis zur ausgegebenen Genauigkeit identisch.
Auch der vertauschte Langpräfix senkte im langsamen Arm
gegenüber der vorigen 16-Token-Auswertung den mittleren
Verlust auf allen vier Seed-Buch-Kombinationen. Der
Inhaltstausch erklärt damit nur einen Teil des Effekts
längerer Präfixe in dieser Stichprobe.

Die unverändert übernommenen Originalwerte und die Tauschwerte
sind in der [Fenstertabelle](medium-update-4224-true-swapped-prefixes.csv)
abgelegt. Die vier Befehlsmanifeste liegen unter
`medium-swapped-long-prefix.cawr505o`.

### Langsamer Modellzustand in getrennten Generierungssitzungen

Die beiden Medium-Exporte mit langsamem Zustand aus Update 4.224
wurden über `generate-session` mit je zwei aufeinanderfolgenden
Promptteilen pro Sitzung geprüft. Nach `:reset` stimmte die zweite
Sitzung mit einem frischen Prozess überein. Ein erneuter Reset und
dieselben Promptteile reproduzierten die erste Sitzung. Das galt
für die Trainingsseeds 37 und 91 sowohl bei Greedy-Decoding als
auch bei Sampling mit festem Seed. Die Ausgaben auf CPU und CUDA
waren in diesen Läufen identisch. Die SHA-256-Fingerabdrücke der
Modellarchive waren vor und nach den Sitzungen gleich.
Die Befehle und Ausgaben liegen unter
`medium-slow-session-replay.wr3_qp1w`.

### Transformer-Referenz mit SwiGLU und AdamW-Zeitplan

Der bisherige Referenzcode verwendet einen einzelnen Transformer-Block
mit RMSNorm, RoPE auf Queries und Keys, kausaler Self-Attention und
zwei Residualpfaden. Seine Feedforward-Schicht nutzt ReLU. AdamW lief
mit einer konstanten Lernrate und Weight Decay 0. Die bisherigen
Vergleiche beziehen sich auf diese experimentelle Referenz.

`--transformer-feed-forward=swiglu` aktiviert zwei Eingangsmatrizen
und eine Ausgangsmatrix in der Feedforward-Schicht. Der Trainer zählt
alle drei Matrizen bei der Parameteranpassung. Die übrigen Teile der
Referenz bleiben pro Vergleichsarm identisch. Bei Small mit
4.096 BPE-Tokens hat NERVA 994.464 Parameter und die neue Referenz
994.488. Es bleibt ein einzelner Block mit einer Attention-Berechnung
und fester RMSNorm-Skala. Die Referenz trainiert weiterhin auf dem
gleichen Korpus und ohne Instruction-Tuning.

Mit `--transformer-schedule=64,4096` steigt die AdamW-Rate während
64 Updates linear auf die mit `--transformer-lr` gesetzte Spitzenrate.
Bis Update 4.096 sinkt sie entlang eines Kosinus auf zehn Prozent der
Spitzenrate. Danach bleibt sie auf diesem Niveau.
`--transformer-weight-decay` konfiguriert den vorhandenen AdamW.
Die neuen Archivvarianten speichern Feedforward-Typ und Zeitplan.
Der Loader prüft außerdem Lernrate und Weight Decay des Optimierers.
Ein vorhandenes ReLU-Archiv der Version 1 wurde über die normale
Generierungsfunktion geladen. Für SwiGLU stimmen analytische
Gradienten mit finiten Differenzen überein. Tests prüfen auch die
exakte Wiederaufnahme von Gewichten und AdamW-Zustand.

Die Small-Kalibrierung vergleicht Spitzenraten 0,0003, 0,0012 und
0,003 nach je 128 Updates mit Seed 17 und Weight Decay 0,1. Die
Auswahl verwendet ausschließlich den Validierungsverlust. Auch
die zusätzliche Diagnosedatei stammt aus dem Validierungstext.
Danach starten für die Seeds 17 und 37 jeweils neue gepaarte
Läufe bis Update 4.096 mit identischen Trainingsfenstern,
Tokenizer und Testdaten. Die Artefakte liegen unter
`small-modern-transformer.0ww0nj4t`. Die Konfiguration und Ergebnisse
für 5, 20 und 100 Millionen Parameter stehen aus.

#### Validierungsauswahl für die Small-Referenz

| Spitzenrate | Validierungsverlust nach 128 Updates |
| ---: | ---: |
| 0,0003 | 7,622283 |
| 0,0012 | 7,551634 |
| 0,0030 | 7,510594 |

Die niedrigste gemessene Validierung erreichte 0,003, die
Obergrenze des getesteten Rasters. Das ist eine Auswahl aus
drei Kandidaten bei kleinem Budget und kein Beleg für ein
globales Optimum. Der gepaarte Seed-17-Lauf mit dieser Rate
ist gestartet. Der Supervisor startet den unabhängigen
Seed-37-Lauf nach Abschluss desselben Budgets. Beide
Trainingsläufe beginnen mit neu initialisierten Gewichten.
`validation-selection.json` protokolliert die Auswahl.

#### CUDA-Projektionen für die Transformer-Referenz

`--transformer-cuda-device=0` nutzt die dichten FP32-Projektionen
und ihre Gradienten aus `nerva::compute::cuda::CudaLinear`. Das Flag
setzt einen Build mit `cuda` und eine cuBLAS-Laufzeit voraus und lässt
sich mit `--cuda-device=0` für NERVA kombinieren. Die Projektionen
für Attention, Feedforward und Ausgabekopf laufen auf der GPU.
Attention, Normalisierung, Softmax und AdamW laufen auf der CPU.
Die CPU ist die Voreinstellung. Die Wahl des Backends erfolgt beim
Start und lässt sich mit denselben Checkpoint-Formaten nutzen. Die
Gleitkomma-Reduktionen auf CPU und CUDA können voneinander abweichen.

Der GPU-Integrationstest vergleicht bei einer SwiGLU-Referenz die
Verluste, alle Parametergradienten aus zwei Sequenzen, ein AdamW-Update
und die greedy generierten Token-IDs mit der CPU-Referenz. Der
Framework-Test prüft zusätzlich eine rechteckige Projektion und
das Aufsummieren auf einen vorhandenen Gewichtsgradienten.

#### Parameterabgleich der größeren Referenzen

Der Trainer verwendet für die Anpassung die Anzahl der
Synapsen-, Embedding- und Kopfkoeffizienten. NERVA hat zusätzlich
zwei gemeinsame Zellkoeffizienten.
Der Grad beträgt 24, die Schichtzahl vier und die interne Tiefe zwei.

| Stufe | NERVA-Neuronen | NERVA-Koeffizienten | Transformer-Parameter | Modellbreite | SwiGLU-Breite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 476 | 994.464 | 994.488 | 104 | 305 |
| Medium | 2.410 | 5.001.712 | 5.001.148 | 388 | 1.045 |
| Large | 9.650 | 20.002.992 | 20.004.370 | 994 | 2.651 |
| 100-Mio.-Entwurf | 48.258 | 99.998.768 | 99.994.968 | 2.564 | 6.850 |

Für die ersten drei Stufen stammen die Werte aus Trainerläufen.
Für den 100-Mio.-Entwurf wurde die Parameteranpassung vor der
Modellallokation berechnet. Die NERVA-Konfiguration erreicht bis
zu 2.316.384 Kantenbesuche pro Token. Der später unten beschriebene
Resume-Test prüft Trainingsspeicher und Zeitbedarf einzelner Updates.

#### Small-Vergleich mit der SwiGLU-Referenz

Seed 17 erreichte bei Update 1.536 je 786.432 vorhergesagte
Trainingstokens mit Kontext 256. Die Validierungsverluste in
Nats pro Token lagen bei 5,965177 für NERVA und 6,033841 für
die Referenz.

Im weiteren Verlauf drehte sich die Rangfolge im selben
Validierungssatz. Nach je 1.572.864 Trainingsübergängen bei
Update 3.072 erreichte NERVA 5,800773 und die Referenz 5,755136
Nats pro Token. Damit hängt der beobachtete Vorsprung in diesem
Seed vom Trainingsbudget ab. Die gepaarten Endarchive werden
auf denselben disjunkten Buchabschnitten mit 77.364 zusätzlichen
Testübergängen ausgewertet. Für Small, Medium und Large verwendet
die eingereihte Auswertung je beide Seeds am festen Endpunkt
bei Update 4.096. Sie nimmt keine Trainingsupdates vor.
Die Auswertungsmanifeste liegen unter
`modern-reference-heldout-kx95xy6j`.

##### Small-Endpunkt mit Seed 17

Beide Modelle erreichten Update 4.096 mit je 2.097.152
Trainingsübergängen. Der Validierungsverlust lag bei 5,799283
für NERVA und 5,694105 für die SwiGLU-Referenz. Die Auswertung
lud beide Endarchive, führte null Trainingsupdates aus und
prüfte alle Zielübergänge der beiden längeren Buchabschnitte.

| Testabschnitt | Ziele | NERVA | SwiGLU-Referenz | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 5,578898 | 5,507878 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 5,711735 | 5,578771 | 6,082428 |

Die Referenz erreichte auf beiden Abschnitten den niedrigeren
Verlust. Beim Sampling mit Seed 73 trafen beide Modelle auf
keinem der 24 Prompts das im Buch folgende Erstwort. In den
ersten 64 Zeichen je Fortsetzung wiederholte NERVA 28 von
1.464 Zeichen-Vierergruppen, die Referenz 38. Innerhalb des
jeweiligen Modells trat keine Fünfwortfolge in mehreren
Fortsetzungen auf. Rohwerte und Samples liegen in `small-seed17.verified.json`
und `paired-4096-seed17-sampled.tsv` bei den jeweiligen Läufen.

##### Small-Endpunkt mit Seed 37

Der zweite Trainingsseed erreichte dasselbe Budget von 4.096 Updates
und 2.097.152 Zielübergängen pro Modell. Die Validierungsverluste
lagen bei 5,808892 für NERVA und 5,690946 für die SwiGLU-Referenz.
Beide Endarchive wurden auf denselben separaten Buchabschnitten
mit null Trainingsupdates ausgewertet.

| Testabschnitt | Ziele | NERVA | SwiGLU-Referenz | Bigramm |
| --- | ---: | ---: | ---: | ---: |
| Buch 55, nach dem Auszug | 33.961 | 5,598437 | 5,515254 | 5,991682 |
| Buch 16, nach dem Auszug | 43.403 | 5,708187 | 5,584815 | 6,082428 |

Die SwiGLU-Referenz erreichte in beiden Trainingsseeds auf
beiden Testabschnitten den niedrigeren Verlust. Beim Sampling
mit Seed 73 trafen beide Modelle auch hier auf 0 von 24 Prompts
das folgende Wort im Buch. Die ersten 64 Zeichen je Fortsetzung
enthielten 36 wiederholte Zeichen-Vierergruppen für NERVA und
17 für den Transformer unter jeweils 1.464 Gruppen. Bei
Trainingsseed 17 fiel dieses Wiederholungsmaß umgekehrt aus.
Rohwerte und Samples liegen in `small-seed37.verified.json`
und `paired-4096-seed37-sampled.tsv`.

#### Laufzeitmessung der CUDA-Projektionen

Der Vergleich verwendet je 32 Transformer-Updates ab identischen
Gewichten und Trainingsfenstern mit BPE 4.096, Kontext 256 und Seed 17.
Die Läufe auf dem Host mit einer RTX 3060 verwenden jeweils
SwiGLU, dieselbe AdamW-Konfiguration und eine zusätzliche Diagnose
aus dem Validierungstext. Die Zeiten umfassen die Modellupdates
einschließlich Gradienten, Transfers und Optimierer.
Datenaufbereitung, Validierung und Export liegen außerhalb dieser
Zeitmessung. Pro Backend und Größe wurde ein Lauf unter laufender
Hintergrundlast gemessen.

| Transformer | Trainingstokens | CPU | CUDA-Projektionen | Beschleunigung | Validierung CPU / CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Medium | 16.384 | 44,874 s | 4,908 s | 9,14× | 7,739311 / 7,739311 |
| Large | 8.192 | 115,586 s | 12,429 s | 9,30× | 7,846543 / 7,846548 |

Bei Large beträgt die Abweichung im Validierungsverlust
0,000005 Nats pro Token. Die Trainingsbefehle und Logs liegen unter
`modern-reference-cuda-e2fo_6k1`. Die Medium-Kalibrierung schließt
sich an die Laufzeitmessung an. Anschließend sieht der hinterlegte
Plan zwei gepaarte 4.096-Update-Läufe mit Seeds 17 und 37 vor.
Die vier Kandidaten für die Spitzenrate sind 0,0003, 0,0012,
0,003 und 0,006. Die Auswahl erfolgt nach 128 Updates anhand des
Validierungsverlusts. Die getrennten Testtexte kommen in den
gepaarten Läufen zum Einsatz. Befehle und Plan liegen unter
`medium-modern-transformer-cuda-l8ajdtyv`.

#### Validierungsauswahl für die Medium-Referenz

| Spitzenrate | Validierungsverlust nach 128 Updates |
| ---: | ---: |
| 0,0003 | 7,581146 |
| 0,0012 | 7,522884 |
| 0,0030 | 7,701449 |
| 0,0060 | 27,763155 |

Die Auswahl verwendet für Medium die Spitzenrate 0,0012. Die
höchste getestete Rate führte zu einem deutlich höheren Verlust.
Der gepaarte Seed-17-Lauf ist mit 512 Zielübergängen pro Update
auf CUDA gestartet. Seed 37 folgt mit derselben Konfiguration.
Der 20-Mio.-Lauf kalibriert die Spitzenrate eigenständig mit
0,0003, 0,0006, 0,0012 und 0,0030. Für die geplanten Large-Paare
gelten ebenfalls Kontext 256, 512 Zielübergänge pro Update und
4.096 Updates pro Seed. Die Befehlsmanifeste für Large liegen
unter `large-modern-transformer-cuda-2l1mh8sh`.

#### Validierungsauswahl für die Large-Referenz

| Spitzenrate | Validierungsverlust nach 128 Updates |
| ---: | ---: |
| 0,0003 | 7,561094 |
| 0,0006 | 7,460331 |
| 0,0012 | 7,778157 |
| 0,0030 | 72,251939 |

Für die Large-Paarung wurde 0,0006 gewählt. Die getrennten
Testabschnitte bleiben den gepaarten Endauswertungen vorbehalten.

#### Segmentweise Neuberechnung für große Vergleichsläufe

`--replay-segment=N` verwendet beim Training die vorhandene
Checkpointed-BPTT-Implementierung. Der Trainer speichert
Wiederaufsetzpunkte in der Vorwärtsrechnung und zeichnet
für die Rückwärtsrechnung nur das jeweils benötigte Segment
erneut auf. Aktivitäts- und Slow-State-Gradienten fließen
über die Segmentgrenzen. Kontext, Trainingsfenster, Zielanzahl
und der Transformer-Arm entsprechen dem regulären Vergleich.
Der Modus arbeitet die NERVA-Sequenzen im Batch nacheinander ab.

Ein CPU-/CUDA-Vergleich über je vier gepaarte Updates mit
64 Kontexttokens, zwei Sequenzen und Segmentlänge elf ergab
gleiche Validierungs- und Testverluste auf sechs Nachkommastellen.
Die Transformer-Archive waren je Backend bytegleich. Bei NERVA
unterschieden sich die exportierten Logits für einen gemeinsamen
Prompt um höchstens 0,000000358 und die gespeicherten
Kantenamplituden um höchstens 0,000000013. Die Artefakte liegen
unter `paired-full-replay-dmekrkng`.

Für den 100-Mio.-Entwurf benötigen die Felder für Gate und
Signalabgabe pro Kante beim gleichzeitigen Aufzeichnen zweier
256-Token-Sequenzen rechnerisch rund 9,5 GB. Mit Segmentlänge
zwölf beanspruchen dieselben beiden Felder rund 222 MB für
das gerade neu berechnete Segment einer Sequenz. Hinzu kommen
unter anderem Zellzustände, Gradienten und Optimizer. Der
erste CUDA-Funktionstest mit Segmentlänge zwölf verwendet
je 512 Zielübergänge und zwei kurze Diagnoseabschnitte aus dem
Validierungstext. Der Lauf unter
`modern-reference-100m-preflight-0fi6cbsi` bestätigte
99.998.768 NERVA-Koeffizienten und 99.994.968 Referenzparameter.

| Kennzahl | NERVA | SwiGLU-Referenz |
| --- | ---: | ---: |
| Trainingsziele | 512 | 512 |
| Zeit für das Update | 98,828 s | 2,644 s |
| Validierungsverlust zu Beginn | 30,854821 | 8,325198 |
| Validierungsverlust nach dem Update | 30,490354 | 8,325010 |

Der Trainer belegte maximal 7,56 GiB residenten Hostspeicher.
Er schrieb beide Trainingsarchive sowie den NERVA-Export und
prüfte den Verlust nach erneutem Laden des Inferenzexports.
Die Updatezeit zeigt den Laufzeitunterschied bei der
segmentweisen Neuberechnung. Der hohe NERVA-Startverlust
motiviert die eingereihte Kontrolle mit der bestehenden
Option `--head-init-reference-width=119`. Die Kontrolle
verwendet denselben Seed und dieselben Fenster. Die langen
Qualitätsvergleiche bei 100 Mio. Parametern stehen aus.

Mit dieser breitenabhängigen Initialisierung sank der
NERVA-Validierungsverlust vor dem Training auf 8,707820
und nach dem ersten Update auf 8,682544. Die Referenz
erreichte unverändert 8,325010 nach dem Update. Beide Arme
sahen je 512 Trainingsziele. Der Vergleich variiert nur die
Initialisierung des NERVA-Ausgabekopfs und zeigt ihre Wirkung
auf den Startverlust.

Die Fortsetzung lud beide 100-Mio.-Trainingsarchive bei
Update eins und reproduzierte die beiden Validierungsverluste.
Update zwei verarbeitete auf beiden Seiten weitere 512 Ziele.
Der NERVA-Validierungsverlust danach lag bei 8,655304 und der
der Referenz bei 8,324606. Der Trainer schrieb und prüfte den
neuen Inferenzexport. Das NERVA-Update dauerte 99,367 Sekunden,
das Referenzupdate 2,553 Sekunden. Die gezeigten Verluste aus
zwei Updates beschreiben den Start des Trainings.

Die 20-Mio.-Paarung mit Spitzenlernrate 0,0006 hat mit Seed 17
begonnen. Die getrennte Endauswertung bleibt für beide Seeds
bei 4.096 Updates festgelegt.

#### Zeitanteile bei segmentweiser Neuberechnung

Ein instrumentierter Large-Lauf ab dem Trainingsarchiv von
Seed 17 bei Update 2.560 verarbeitete zwei Fenster mit je 256
Zielübergängen aus Buch 11. Die NERVA-Zellübergänge liefen
auf CUDA. Die Segmentlänge betrug zwölf. Das vollständige
Update dauerte 19,038 Sekunden. Davon entfielen 10,555 Sekunden
auf Projektion und Gradienten des Ausgabekopfs in den beiden
Vorwärtsdurchgängen und 4,462 Sekunden auf den rekurrenten
Backward. Das sind rund 55 und 23 Prozent der Updatezeit.
Der Ausgabekopf läuft in diesem Replay-Pfad auf der CPU.
Der gemessene Zeitanteil begründet die Übertragung des
bereits im gepackten Trainingspfad genutzten CUDA-Ausgabekopfs
auf das Segmenttraining. Diese Messung umfasst ein Update.
Quelle und Rohwerte liegen unter
`nerva-replay-profile.GFcT6y3p/replay_cuda_profile.log`.

#### CUDA-Ausgabekopf beim exakten Segmenttraining

Der Replay-Pfad verwendet für geeignete dichte Ausgabeköpfe
dieselbe CUDA-Projektion wie das gepackte Training. Er lädt die
Gewichte einmal pro Batch. Die erste Vorwärtsrechnung sammelt
die Gewichtsgradienten auf der GPU in Tokenreihenfolge. Beim
Replay liefert die Projektion die Gradienten für die Eingabe
des Ausgabekopfs. Der rekurrente Backward reicht die Gradienten
weiterhin über die Segmentgrenzen weiter. Der CPU-Optimizer
übernimmt die aufsummierten Gewichtsgradienten einmal je Batch.
Der CUDA-Pfad greift ab 2.400.000 Kopfkoeffizienten und 128
Zielübergängen pro Batch beim linearen Readout.

Die folgenden Mediane stammen aus je zwei Läufen in wechselnder
Reihenfolge. Beide Varianten verwenden CUDA für die Zellübergänge
und trainieren ab demselben Archiv auf denselben zwei Fenstern
mit je 256 Zielübergängen und Segmentlänge zwölf.

| Modell | Update mit CPU-Kopf | Update mit CUDA-Kopf | Beschleunigung |
| --- | ---: | ---: | ---: |
| Medium, Seed 91 bei Update 5.632 | 4,778 s | 2,425 s | 1,97× |
| Large, Seed 17 bei Update 2.560 | 18,774 s | 8,639 s | 2,17× |

Die Modell- und Trainingsarchive waren in allen vier Paaren
bytegleich. Die Befehle und Rohdaten liegen unter
`replay-cuda-head-pair-_tdct44s`. Ein GPU-Regressionstest prüft
zusätzlich zwei Sequenzen mit unterschiedlich langen Restsegmenten.

#### Gemeinsame Routing-Ableitungen im rekurrenten Backward

Der Framework-Kernel berechnet beim Soft- und Sparse-Routing dieselbe
logistische Ableitung einmal je Quellneuron, wenn der Graph mehr Kanten
als Neuronen enthält. Die aufgezeichneten Gates bestimmen weiterhin
die beteiligten Kanten. Für Gate-Kanäle verwendet die Rückwärtsrechnung
die bereits indexierten Kanten in Synapsenreihenfolge.
[Framework-Commit](https://github.com/SirGator/NERVA/commit/8f968ff)

Beide Varianten trainierten mit CUDA-Ausgabekopf, zwei Fenstern zu je
256 Zielübergängen und Segmentlänge zwölf. Je Modell fanden zwei
Vergleiche ab demselben Archiv in wechselnder Reihenfolge statt.

| Ausgangsarchiv | Ableitung je Kante | Gemeinsame Ableitung je Quelle | Beschleunigung |
| --- | ---: | ---: | ---: |
| Medium, Seed 91 bei Update 5.632 | 2,537 s | 2,025 s | 1,25× |
| Large, Seed 17 bei Update 2.560 | 8,967 s | 6,704 s | 1,34× |

Die Tabelle zeigt mediane Updatezeiten. Modellarchive, Trainingsarchive
und gemeldete Verluste stimmten in allen vier Paaren überein. In einem
separat instrumentierten Large-Update entfielen 2,576 der 6,847 Sekunden
auf den rekurrenten Backward, 1,654 auf die segmentweise Rekonstruktion
einschließlich Ausgabekopf und 1,196 auf den ersten Vorwärtsdurchgang.
Die Rohdaten stehen unter `routing-backward-pair-nou13omd`. Das Profil
liegt darin unter `profile-xIKbnv/replay_cuda_profile.log`. Die
Laufzeitwerte stammen aus zwei Wiederholungen je Konfiguration, das
Profil aus einem Update. Die Messung betrifft das NERVA-Training.

#### CUDA-Ausgabekopf beim 100-Mio.-Checkpoint

Ein gepaarter CUDA-Lauf setzte beide Archive nach Update eins
der breitenabhängig initialisierten Variante fort. Beide
NERVA-Pfade verarbeiteten dieselben 512 Zielübergänge mit
Segmentlänge zwölf. Die Updatezeit sank von 99,367 auf
40,379 Sekunden, entsprechend Faktor 2,46. Die beiden
NERVA-Archive und das Referenzarchiv waren bytegleich.
Der Prozess erreichte mit CUDA-Ausgabekopf rund 8,24 GiB
residenten Hostspeicher. Die Messung umfasst ein Update.
Die Rohdaten liegen in `100m-resumed-2.result.json` im
Verzeichnis `replay-cuda-head-pair-_tdct44s`.

#### Wiederverwendete Ausgabegradienten beim Segment-Replay

Beim ersten Vorwärtsdurchgang entstehen die bereits für die
Gewichtsgradienten benötigten Ausgabegradienten. Der lineare
Readout speichert sie zusammen mit den normalisierten Merkmalen
für bis zu 32 MiB Nutzdaten je Sequenz im Hostspeicher. Stimmen
die normalisierten Merkmale beim Replay bitweise überein, verwendet
die Rückwärtsprojektion den gespeicherten Ausgabegradienten. Bei
Abweichungen und außerhalb des Caches berechnet der bisherige Pfad
die Vorhersage erneut. Die rekurrente Neuberechnung und der
Gradientenfluss über Segmentgrenzen bleiben erhalten.

Die A/B-Paare verwenden den Medium-Checkpoint nach Update 5.632
mit Seed 91 und den Large-Checkpoint nach Update 2.560 mit Seed 17.
Beide Varianten trainieren mit CUDA auf zwei 256-Token-Fenstern aus
Buch 11 und 12er-Replaysegmenten. Für jedes Modell wurden zwei
Paarungen in wechselnder Reihenfolge gemessen. Die Zahl der Ziele,
der gemeldete Verlust sowie die Modell- und Trainingsarchive waren
in allen Paaren gleich. Eine separate instrumentierte Ausführung
zählte je Modell 512 wiederverwendete Ausgabegradienten und null
erneute Vorhersageprojektionen im Replay. Ihre Archive stimmten
ebenfalls byteweise überein.

| Modell | Median ohne Cache | Median mit Cache | Paare ohne / mit Cache |
| --- | ---: | ---: | --- |
| Medium | 1,690 s | 1,647 s | 1,554 / 1,713 s · 1,825 / 1,580 s |
| Large | 6,781 s | 6,618 s | 6,107 / 6,004 s · 7,454 / 7,231 s |

Eine zuerst getestete Variante berechnete die Eingabegradienten
bereits im ersten Durchlauf. Sie war in beiden Medium-Paarungen
schneller und in beiden Large-Paarungen langsamer. Der ausgelieferte
Cache vermeidet diese vorgezogene Projektion und spart erneute
Vorhersagen. Die RTX 3060 war bei beiden Versuchsreihen durch
parallele Läufe belegt. Aus den je zwei Paarungen lässt sich die
isolierte Beschleunigung daher nicht zuverlässig bestimmen.
[Laufzeiten, Verluste und Archivfingerabdrücke beider Entwürfe](replay-head-cache.csv)

```sh
cargo build --offline --locked --release --features cuda,checkpoint --example train_text
target/release/examples/train_text --profile-cuda-replay \
  "$CHECKPOINT" "$CORPUS/pg11.txt" "$OUTPUT" 12 256 400 710
```

`OUTPUT` ist ein neues Verzeichnis. Die Vergleichsbinaries,
Aufrufparameter und Archive liegen lokal unter
`replay-delta-cache-*` und für den Vorentwurf unter
`replay-head-cache-*`.

#### Gebündelte CUDA-Rückwärtsprojektion im Segment-Replay

Die Eingabegradienten des Ausgabekopfs werden im Replay je Segment
in Gruppen von höchstens 32 Zeilen auf die GPU übertragen und
gemeinsam rückwärtsprojiziert. Im CUDA-Backend lässt sich deren
Batchkapazität getrennt von den dauerhaften Gewichtsgradienten
festlegen. Serielles Replay verwendet weiterhin einen einzigen
Gewichtsgradientenpuffer und sammelt ihn in Tokenreihenfolge.
Nach der CUDA-Projektion werden die Zeilen der richtigen Position
zugeordnet, bevor das rekurrente BPTT sie rückwärts verwendet.
[Gemeinsame CUDA-Projektion](https://github.com/SirGator/NERVA/commit/0080300)

Die zwei gepaarten Wiederholungen pro Modell verwenden dieselben
Medium- und Large-Checkpoints und Fenster wie der vorherige
Replay-Benchmark. Ein instrumentierter Lauf bestätigte bei beiden
Modellen **44 CUDA-Starts für 512 Eingabegradienten**. Die bisherige
tokeneinzelne Projektion brauchte dafür 512 Starts. Die gemessenen
Gruppengrößen waren zwölf und vier beim Restsegment. In allen
Paarungen stimmten Verlust und beide Archive byteweise überein.
Der gezielte CUDA-Regressionstest prüft zusätzlich ein 43er-Segment,
das die Gruppengrenze von 32 überschreitet.

| Modell | Median einzeln | Median gebündelt | Paare einzeln / gebündelt |
| --- | ---: | ---: | --- |
| Medium | 1,913 s | 1,685 s | 1,641 / 1,632 s · 2,185 / 1,739 s |
| Large | 5,765 s | 5,886 s | 5,735 / 5,732 s · 5,794 / 6,040 s |

Die CUDA-Starts sind eine direkte Zählung. Auf der parallel
genutzten RTX 3060 schwankte die Updatezeit. Aus den vier Paarungen
folgt keine verlässliche End-to-End-Beschleunigung für Large oder XL.
Die Reproduktion verwendet `--profile-cuda-replay` mit `12 256 400 710`
wie oben. Binaries, Aufrufparameter und Zähler liegen im lokalen
Ordner `replay-projection-batches-*`.
[Messwerte und Archivfingerabdrücke](replay-projection-batches.csv)

#### Gebündelter CUDA-Ausgabekopf beim ersten Replay-Durchlauf

Das Cargo-Feature `cuda-replay-forward-batches` bündelt im ersten
Vorwärtsdurchlauf des Segment-Replays die Vorhersageprojektion und
die Gewichtsgradienten des linearen Ausgabekopfs. Jede Gruppe
enthält höchstens 32 Zeilen. Der CUDA-Kernel verwendet einen
Gewichtsgradientenpuffer und rundet jeden Multiplikations- und
Additionsschritt in derselben Tokenreihenfolge wie zuvor.
[Gemeinsamer CUDA-Kernel und Regressionstest](https://github.com/SirGator/NERVA/commit/fa92c4c)

Je zwei A/B-Paare in wechselnder Reihenfolge setzen bei Medium
und Large dieselben Checkpoints wie der vorige Benchmark fort.
Bei XL startet das 99.998.768-Parameter-Modell vom Checkpoint
`modern-reference-100m-preflight-0fi6cbsi/scaled-head-artifacts/training.nt`.
Jedes Update verwendet dieselben 512 Zielübergänge in zwei
256-Token-Fenstern und 12er-Segmenten. In allen Paaren sind der
gemeldete Verlust sowie die Modell- und Trainingsarchive identisch.
Die instrumentierte Medium-Messung zählt 42 Gruppen mit zwölf und
zwei mit vier Zeilen. Das ergibt je 44 Starts für die Vorhersage
und den Gewichtsgradienten. Der Einzelpfad benötigt je 512 Starts.

| Modell | Median einzeln | Median gebündelt | Paare einzeln / gebündelt |
| --- | ---: | ---: | --- |
| Medium | 1,566 s | 1,366 s | 1,391 / 1,422 s · 1,740 / 1,310 s |
| Large | 5,506 s | 5,752 s | 5,492 / 5,944 s · 5,520 / 5,560 s |
| XL | 28,504 s | 26,070 s | 29,194 / 26,695 s · 27,815 / 25,445 s |

Bei XL stieg der beobachtete Durchsatz von 18,0 auf 19,6 Ziele
pro Sekunde. Der abgefragte Hostspeicher-Höchststand lag in allen
vier XL-Läufen bei rund 5,91 GiB. Die Messung erfasst je ein
Update auf der parallel genutzten RTX 3060. Der XL-Durchsatz
bleibt eine Kurzzeitmessung. Wegen der unterschiedlichen
Laufzeiteffekte je Modell bleibt die Bündelung optional.
[Updatezeiten, Prozessspeicher und Archivfingerabdrücke](replay-forward-batches.csv)

```sh
cargo build --offline --locked --release --features checkpoint,cuda-replay-forward-batches --example train_text
target/release/examples/train_text --profile-cuda-replay \
  "$CHECKPOINT" "$CORPUS/pg11.txt" "$OUTPUT" 12 256 400 710
```

Für den Einzelpfad verwende die Cargo-Features `checkpoint,cuda`.
Wähle für jeden Lauf ein neues Ausgabeverzeichnis. Aufrufparameter,
Binaries, Gruppenmessung und Archive liegen lokal unter
`replay-forward-batches-8rRtvoKP`.

#### Lernratenauswahl und Trainingsstart bei 100 Mio.

Die vier Kalibrierungsläufe mit Seed 17 begannen beim selben
Validierungsverlust von 8,324478 Nats pro Token. Jeder Lauf
erhielt 128 Updates. Die Spitzenrate wurde anhand des
Validierungstexts gewählt.

| Spitzenlernrate | Validierungsverlust nach 128 Updates |
| ---: | ---: |
| 0,000075 | 7,575449 |
| 0,00015 | 7,513846 |
| 0,0003 | 7,486768 |
| 0,0006 | 9,827286 |

Die Paarung mit Seed 17 hat mit der Spitzenlernrate 0,0003
begonnen. Seed 37 ist eingereiht. Update 1.024 ist der erste
gemeinsame Endpunkt. Die Kalibrierung und die Trainingsläufe
liegen unter `modern-reference-100m-cuda-sbp44bi8`.
Das größere Vergleichsziel bleibt Update 4.096. Jedes Update
umfasst 512 Zielübergänge. NERVA verwendet die breitenabhängige
Kopfinitialisierung mit Referenzbreite 119 und exakte
Neuberechnung in Segmenten von zwölf Positionen.

#### Automatisierter A/B-Vergleich für CUDA-Replay

Der Runner wechselt die Ausführungsreihenfolge zwischen den Paaren.
Er protokolliert Aufrufe und SHA-256-Fingerabdrücke der Eingaben,
prüft das Zieltokenbudget und vergleicht den Verlust sowie beide
Ausgabearchive. Eine Abweichung beendet den Vergleich mit Fehlerstatus.
Die Ausgabe enthält die Updatezeiten und den Median je Binary.
Bei gleichzeitiger GPU-Nutzung können die Zeiten stärker schwanken.

```sh
python3 docs/benchmarks/tools/replay_pair.py \
  "$BASELINE_BINARY" "$CANDIDATE_BINARY" "$CHECKPOINT" \
  "$CORPUS/pg11.txt" "$NEW_OUTPUT" 400 710
```

Der automatische Wiederholungslauf verwendete die archivierten
Binaries und dieselben Checkpoints, Fenster und Segmente wie der
vorige Vergleich. In allen vier Paaren waren der Verlust und beide
Archive gleich.

| Modell | Updatezeiten Basis / gebündelt | Median Basis / gebündelt |
| --- | --- | --- |
| Medium | 4,598 / 3,359 s · 5,856 / 4,158 s | 5,227 / 3,758 s |
| XL | 28,074 / 27,075 s · 28,921 / 27,075 s | 28,498 / 27,075 s |

Die beiden Seed-37-Trainings liefen parallel auf derselben Maschine.
Bei XL sank die beobachtete Updatezeit um 5,0 %. Die Messung
vergleicht einzelne Updates unter gemeinsamer GPU-Last. Die lokalen
Berichte liegen in `replay-autopair-1797973290` und
`replay-autopair-xl-1797973323`.

### Abgeschlossene Large-Paarungen mit modernem Transformer

Die Seed-17- und Seed-37-Paarungen auf der RTX 3060 haben die
Archiv- und Budgetprüfung bestanden. Beide Modelle verarbeiteten je
Seed 2.097.152 Zieltokens bei 4.096 Updates und Kontext 256.
Die Zeiten sind kumulierte Trainingszeiten aus dem Programm und
schließen die Auswertung aus.

| Seed | Validierung NERVA / Transformer | Test NERVA / Transformer | Trainingstokens/s NERVA / Transformer |
| ---: | ---: | ---: | ---: |
| 17 | 6,149117 / 5,642525 | 6,032582 / 5,492625 | 97,4 / 649,3 |
| 37 | 6,155835 / 5,642993 | 6,032659 / 5,490903 | 108,4 / 705,8 |

Der Transformer erreichte in beiden Paarungen rund 0,54 Nats pro
Token niedrigeren Testverlust und etwa 6,5- bis 6,7-fachen
Trainingstoken-Durchsatz. Die Aussage gilt für die getesteten
Konfigurationen bei gleichem Zieltokenbudget. Die Messung unter
paralleler GPU-Nutzung ersetzt keinen isolierten Laufzeitvergleich.
Die Befehlsmanifeste, Logs und Auditberichte liegen im
Messordner `large-modern-transformer-cuda-2l1mh8sh`.

#### Ressourcenstichprobe während des 100-Mio.-Laufs mit Seed 37

Der laufende NERVA-Prozess wurde zwischen den protokollierten
Updates 608 und 616 zwanzigmal im Abstand von etwa einer Sekunde
abgefragt. Im Median beanspruchte er 99,82 % eines CPU-Kerns und
5,86 GiB residenten Hostspeicher. Die beobachtete Spitze lag bei
7,70 GiB. Seine gemeldete CUDA-Speicherbelegung blieb bei 788 MiB.
Auf dem gesamten Gerät waren 5.160 von 12.288 MiB belegt.
Die geräteweite GPU-Auslastung betrug im Median 0 % und erreichte
in der Stichprobe höchstens 45 %. Diese Abfragen erfassen kurze
CUDA-Phasen nur stichprobenartig. Sie sind keine Kernel-Zeitmessung
und erlauben keine Zuordnung der geräteweiten Auslastung zum
einzelnen Prozess. Die geringe Belegung durch den NERVA-Prozess
spricht gegen fehlenden VRAM als Erklärung für die beobachtete
Updatezeit in diesem Abschnitt. Der Anteil einzelner Hostphasen
muss über ein phasenbezogenes Profil bestimmt werden.
[Messwerte](xl-seed37-live-resource-sample.tsv)

```sh
python3 docs/benchmarks/tools/cuda_process_probe.py \
  "$PID" "$NEW_SAMPLE_TSV" --gpu 0 --samples 20
```

#### Phasenprofil eines 100-Mio.-Replay-Updates

Ein instrumentierter Lauf setzt den Seed-37-Checkpoint
von Update 512 auf zwei 256-Token-Fenstern aus PG11
fort. CUDA nutzt 12er-Replaysegmente und gebündelte
Ausgabeprojektion. Das Update erzielte einen Verlust
von 6,699350357 Nats pro Token.

| Phase | Host-Wandzeit |
| --- | ---: |
| Vorbereitung und Pufferanlage | 0,010 s |
| Akkumulation einschließlich Vorwärtsrechnung, Replay, Rückwärtsrechnung und CUDA-Transfers | 18,602 s |
| Gradientenskalierung und Update-Vorbereitung | 0,090 s |
| Anwenden des Optimiererschritts | 2,364 s |
| Gesamt | 21,066 s |

Rund 88 % der Wandzeit fallen in die Akkumulation.
Die grobe Messung trennt darin CPU-Arbeit, CUDA-Arbeit
und Synchronisation noch nicht auf. Der Pilot lief
parallel. Das Profil stammt aus dem lokalen
Entwicklungsstand mit weiteren uncommitteten Änderungen
und erfasst ein einzelnes Update.

```sh
cargo build --offline --locked --release \
  --features checkpoint,cuda-replay-forward-batches --example train_text
target/release/examples/train_text --profile-cuda-replay \
  "$CHECKPOINT_512" "$CORPUS/pg11.txt" "$NEW_OUTPUT" 12 256 400 710
```

Eine Wiederholung mit zusätzlichen Zeitmarken zerlegt die
19,649 Sekunden Akkumulation in folgende Teile.

| Teil der Akkumulation | Host-Wandzeit |
| --- | ---: |
| Erster Vorwärtsdurchlauf einschließlich Ausgabekopf | 3,518 s |
| Replay einschließlich Rekonstruktion des Tapes und Projektion der Eingabegradienten | 5,782 s |
| Rekurrente Rückwärtsrechnung | 9,889 s |
| Übrige Akkumulation | 0,460 s |

Die rekurrente Rückwärtsrechnung war mit rund 44 % der
gesamten 22,342 Sekunden die größte Einzelphase.
Der Verlust blieb bei 6,699350357 Nats pro Token.
Trainings- und Inferenzexport sind bytegleich mit dem
vorherigen Profil. Derselbe Checkpoint und dieselben
Trainingsfenster wurden verwendet. Auch diese Messung
stammt aus einem Update im lokalen Entwicklungsstand
bei parallel laufendem Pilot.

#### Rückwärtsrechnung bei festen Routing-Parametern

Ist das Training der Routing-Parameter deaktiviert,
braucht die Rückwärtsrechnung keine Gradienten für
deren gemeinsame Skalare zu sammeln. Der Framework-Kernel
differenziert weiterhin den Signalweg durch die
aufgezeichneten Gates. Die Gradienten für Gewichte,
Aktivität und langsame Zustände bleiben erhalten.
Ein Regressionstest bestätigt die exakte Übereinstimmung
dieser Gradienten mit dem vollständigen Pfad.
[Framework-Änderung](https://github.com/SirGator/NERVA/commit/d233a61)

Die Wiederholung desselben 512-Token-Updates auf dem
100-Mio.-Checkpoint verkürzte die gemessene rekurrente
Rückwärtsphase von 9,889 auf 8,091 s. Die Updatezeit
sank von 22,342 auf 19,787 s. Der Verlust blieb
6,699350357 Nats pro Token. Trainings- und
Inferenzexport waren bytegleich. Die Zeiten stammen
aus je einem Update im lokalen Entwicklungsstand bei
parallel laufendem Pilot. Sie sind keine isolierte
Schätzung der Beschleunigung.

#### Rückwärtstransport für quellabhängiges Routing

Der Framework-Kernel verwendet bei Soft- und Sparse-Routing
ohne Gate-Kanäle direkt die vorberechnete Ableitung pro
Quelle. In dieser Konfiguration sind alle Zielkontrollen
eins und es gibt keinen adaptiven Zielterm. Die Summen
werden weiterhin in derselben Kanten- und Termreihenfolge
gebildet. Der allgemeine Pfad bleibt für andere
Routing-Konfigurationen verfügbar.

Der gleiche Large-XL-Checkpoint und dieselben 512
Zieltokens wurden mit der Variante für feste
Routing-Parameter vor und nach dieser Änderung
ausgewertet. Die Rückwärtsphase dauerte 8,091 s
beziehungsweise 5,711 s. Die Gesamtzeit lag bei
19,787 s beziehungsweise 16,652 s. Der Verlust und
beide Archive stimmten exakt überein. Das sind
Einzelläufe im lokalen Entwicklungsstand bei
parallel laufendem Pilot und weiteren Profilen.

Drei weitere A/B-Paare mit wechselnder Reihenfolge
bestätigen die Änderung für feste Routing-Parameter.
Der Median der Gesamtzeit sank von 19,631 auf 18,748 s.
Der Median der rekurrenten Rückwärtsphase sank von
8,868 auf 7,345 s. In allen Paaren waren Verlust und
Archivfingerabdrücke identisch. Der 100-Mio.-Pilot
lief weiter und weitere Profile überlappten teilweise.
Der Replay-Runner speichert jetzt auch die verfügbaren
Phasenzeiten und prüft, dass sie in ihre jeweiligen
Gesamtintervalle passen.
[Messbericht](xl-fixed-routing-pairs.json)

Drei weitere A/B-Paare für den quellabhängigen
Rückwärtstransport ergaben eine mediane Gesamtzeit von
18,332 s vor und 16,708 s nach der Änderung. Die mediane
Rückwärtsphase sank von 7,292 auf 5,623 s. Verlust und
Archive waren in allen Paaren exakt gleich. Der
100-Mio.-Pilot und einzelne andere Profile liefen
parallel.
[Messbericht](xl-source-routing-pairs.json)

Der Replay-Runner kann mehrere Updates pro Arm messen
und unterschiedliche Replay-Segmentlängen vergleichen.
Bei mehreren Updates prüft er zusätzlich den Verlust
und das Zieltokenbudget jedes einzelnen Updates.
Die Fenster werden für diese technische Probe bei
jedem Update wiederverwendet.

```sh
python3 docs/benchmarks/tools/replay_pair.py \
  "$TRAIN_TEXT" "$TRAIN_TEXT" "$CHECKPOINT_512" "$CORPUS/pg11.txt" "$NEW_OUTPUT" \
  --rounds 1 --segment 12 --candidate-segment 24 --updates 2 400 710
```

Der erste Zwei-Update-Vergleich am Seed-37-Checkpoint
lieferte bei Segmentlängen 12 und 24 dieselben
Einzelverluste von 6,699350357 und 6,404612541 Nats
pro Token und bytegleiche Endarchive. Die Gesamtzeit
für 1.024 Zieltokens lag bei 33,804 s mit Segmentlänge
12 und bei 31,914 s mit Segmentlänge 24. Das ist
ein Paar mit wiederverwendeten Fenstern.

Der Replay-Runner erfasst auf Linux zusätzlich den
maximalen residenten Hostspeicher jedes gemessenen
Prozesses über `wait4`. Der Wert enthält Laden und
Exportieren des Archivs sowie die Update-Schleife.
Er ist daher eine Gesamtprozessmessung. Eine
Wiederholung mit drei abwechselnden Paaren prüft den
Zeit- und Speichertrade-off zwischen beiden Längen.

#### Freie Generierung aus einem gepaarten Zwischenstand

Der Runner für Zwischenstände lädt die NERVA- und
Transformer-Archive desselben gespeicherten Updates.
Er übernimmt die hinterlegten Vergleichsprompts aus
dem Trainingskommando, entfernt die Optionen für
Neuinitialisierung, Training und Checkpoint-Ausgabe
und prüft die vollständige Ausgabe aller Promptpaare.
Dadurch kann die freie Generierung eines Zwischenstands
während des weiteren Trainings geprüft werden.

```sh
python3 docs/benchmarks/tools/paired_snapshot_generation.py \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" --update 512 --sample-seed 149
```

Die drei wiederholten Zwei-Update-Paare lieferten
identische Verluste je Update und bytegleiche Endarchive.
Im Median dauerte das Updatepaar mit 12er-Segmenten
32,110 s und mit 24er-Segmenten 32,491 s. Der maximale
Host-RAM-Verbrauch des gesamten Prozesses lag in beiden
Fällen bei rund 5,91 GiB. Damit bestätigte sich der
Zeitvorteil der 24er-Segmente aus dem ersten Paar in
diesen Wiederholungen nicht. Die Gesamtprozessmessung
isoliert den Speicheranteil des Tapes nicht.
[Messbericht](xl-replay-segment-rss-pairs.json)

#### Freie Generierung bei 262.144 Trainingszieltokens

Die beiden rund 100-Mio.-Modelle von Seed 37 wurden
bei Update 512 mit denselben 24 Prompts verglichen.
Der Sampling-Seed war 149, die Temperatur 0,8 und
Top-p 1. Je Modell wurden die ersten 64 generierten
Zeichen pro Fortsetzung ausgewertet. NERVA hatte
42 wiederholte Zeichen-4-Gramme von 1.464, der
Transformer 32 von 1.464.

Eine verblindete Stichprobe aus sechs Paaren ergab
je zwei relative Lesbarkeitsvorteile für beide Modelle
und zwei Gleichstände. Beide Varianten erhielten
in allen Fällen null Punkte für einen erkennbaren
inhaltlichen Zusammenhang über mehrere Teilsätze.
Die Sichtung stammt von einem einzelnen KI-Bewerter.
Sie belegt für diesen Zwischenstand keine belastbare
Rangfolge der Sprachqualität.
[Fortsetzungen](xl-seed37-update512-generation.tsv) ·
[Verblindete Bewertungen](xl-seed37-update512-blind-pilot.tsv)

#### Kontext-Ablation gegen den gepaarten Transformer

Die Snapshot-Auswertung unterstützt auch einen
Präfixtausch. Sie bewertet pro Fenster höchstens 16
Zieltokens mit 64 oder 240 Tokens Vorgeschichte,
wobei die letzten 16 Eingabetokens in beiden Varianten
identisch bleiben. NERVA und der Transformer erhalten
dieselben Fenster. Der Report prüft übereinstimmende
Zielpositionen über die Kontextlängen und gibt die
Verlustdifferenz zwischen echtem und vertauschtem
Präfix je Modell und Dokument aus.

```sh
python3 docs/benchmarks/tools/paired_snapshot_generation.py \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" --update 512 --context-swaps
python3 docs/benchmarks/tools/paired_context_report.py "$NEW_OUTPUT/context.log"
```

Der gespeicherte Trainingsbefehl muss für diese Option
auf einen Build mit `--paired-boundary-swaps` zeigen.

Bei Seed 37 und Update 512 änderte der Präfixtausch
den NERVA-Verlust in keiner der 30 gepaarten
Zielpositionen pro Länge bei der ausgegebenen
Präzision. Beim Transformer war der tatsächliche
Präfix auf beiden Büchern günstiger. Bei 240 Tokens
betrug der Vorteil 0,040841 Nats pro Token auf PG16
und 0,028769 auf PG55. Pro Buch und Modell wurden
240 Zielübergänge in 15 Fenstern geprüft.
Die Werte betreffen einen Zwischenstand und zwei Bücher.
[Messwerte](xl-paired-context-seed37-update512.tsv)

Für die weiteren Kontextvergleiche berechnet der
einschichtige Referenztransformer die Abfragen und
Ausgabelogits nur an den bewerteten Positionen.
Alle Schlüssel und Werte des kausalen Präfixes bleiben
verfügbar. CPU-Tests prüfen die exakte Übereinstimmung
mit der vollständigen Sequenzauswertung. Der
CUDA-Test prüft den Verlust bis auf 0,00001 Nats
pro Token. Der Snapshot-Runner akzeptiert für neue
Auswertungsfunktionen eine separate Binärdatei per
`--binary`.

Der gleiche Test bei Seed 17 und Update 512 reproduzierte
die Nullmarge von NERVA bei beiden Historienlängen
und Büchern. Die Transformer-Marge für den tatsächlichen
240-Token-Präfix war bei diesem Seed auf beiden Büchern
negativ (PG16 −0,017805, PG55 −0,015250 Nats pro Token).
Damit zeigt der Test eine Präfixsensitivität der Referenz,
deren Nutzen in diesen Zwischenständen vom Seed abhängt.
[Messwerte](xl-paired-context-seed17-update512.tsv)

### Medium mit verlängertem Trainingspräfix

Zwei bestehende Medium-Backbones (Seeds 37 und 91) blieben
eingefroren. Beide Arme trainierten denselben Normalized-Delta-Readout
vor dem Schreiben mit festem Retentionsfaktor 0,995, Schlüsselblock 64
und 3.072 bewerteten Trainingstokens über 32 Updates pro Seed.
Der warme Arm verarbeitet 256 zusätzliche Trainingspräfixtokens
pro gezogenem Fenster vor den 48 überwachten Positionen.
Der kalte Arm überspringt dieses Präfix bei denselben gezogenen Fenstern.
Beide Arme verwenden die gleiche Auswertung.

Auf PG16 stieg der Verlust durch das warme Training bei beiden Seeds
um 0,000048 bis 0,000652 Nats pro Token. Auf PG55 sank er um
0,000629 bis 0,001075. Auch auf der Validierung war die Richtung
uneinheitlich. Die Verluste allein belegen keine Nutzung des älteren
Präfixes. Die separate Auswertung mit Präfixtausch verglich
je zwölf identische Zielfenster pro Buch, Seed und Historienlänge
mit 16 gemeinsamen jüngsten Tokens. Warmes Training verschob
die Marge zugunsten des echten Präfixes höchstens um 0,000217
Nats pro Token. Die Richtung hing von Buch und Seed ab.
Die Margen bei 256 und 1.024 Tokens waren nahezu identisch.
Damit ist ein robuster Nutzen der längeren Trainingspräfixe
für diesen eingefrorenen Backbone und diese Readout-Konfiguration
weiterhin offen.
[Präfixtausch](medium-long-prefix-swaps.tsv)
[Messwerte](medium-long-prefix-training.tsv)

Das Auswertungsskript prüft die gespeicherten Befehle,
die Modellabmessungen und die Zieltokenzahlen vor der Ausgabe.

```sh
python3 docs/benchmarks/tools/prefix_training_report.py \
  "$RUN/cold" "$RUN/warm" 37-normalized-delta 91-normalized-delta
```

Beide Arme und beide Berichte lassen sich gemeinsam starten.
Der Runner legt ein neues Ausgabeverzeichnis an und schreibt den
Kontextbericht nach erfolgreicher Prüfung beider Arme und ihrer
Zielpositionen. Die ursprünglichen Checkpoints bleiben als Eingaben
referenziert.

```sh
python3 docs/benchmarks/tools/prefix_training_pair.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  --model "37=$SEED37_CHECKPOINT" --model "91=$SEED91_CHECKPOINT" \
  --prefix-tokens 1024 --fixed-retention 0.9995
```

Dieser Folgeversuch testet, ob warmes Training gegenüber seinem
kalten Kontrollarm bei längeren Präfixen und höherer Retention
mehr nutzbaren Kontext erschließt. Gegenüber dem früheren Versuch
ändern sich zwei Faktoren. Ein Unterschied zwischen den Versuchen
lässt sich deshalb keiner der beiden Änderungen einzeln zuschreiben.

Der Bericht enthält außerdem den Vergleich bei deaktiviertem
Gedächtnis. `--freeze-backbone` fixiert Einbettungen und
neuronalen Graphen. Der Ausgabe-Head wird weiterhin trainiert,
sodass sich auch die Verluste ohne Gedächtnis zwischen den Armen
ändern können. Bei 1.024 Historientokens war die Marge ohne
Gedächtnis in allen vier Seed-Buch-Paaren null. Der Bericht zeigt
die Änderung des Gedächtniseffekts jeweils relativ zur Ablation
mit demselben Ausgabe-Head. Bei 256 Trainingspräfixtokens
stieg die gemessene Trainingszeit der warmen Variante von rund
10 auf rund 14 Sekunden pro Seed.

Beim Training mit fixierter Retention und eingefrorenem Graphen
schreibt das assoziative Gedächtnis das unbewertete Präfix
weiterhin vollständig. Es überspringt dort den ungenutzten
Lesezugriff auf die Gedächtnismatrix. Bei 1.024 Präfixtokens
und 48 bewerteten Positionen reduziert das die gespeicherten
Gedächtnisausgaben pro Fenster von 1.072 auf 48. Der Vergleich
mit der vollständigen Aufzeichnung prüft identischen Verlust
und dieselben Ausgabeparameter für beide Leseordnungen.

Mit 1.024 Trainingspräfixtokens und Retention 0,9995
sank der Testverlust durch warmes Training auf beiden Büchern
bei beiden Seeds um 0,000033 bis 0,000758 Nats pro Token.
Der Validierungsverlust stieg bei beiden Seeds um 0,000546
bis 0,000625. Die warme Variante benötigte in diesem Lauf
25,90 bis 27,56 Sekunden reine Trainingszeit. Die kalte
Variante benötigte jeweils rund 8,97 Sekunden. Die Laufzeiten
wurden bei parallel laufendem XL-Training erhoben.
Beim Präfixtausch änderte das warme Training die Marge nach
1.024 Historientokens um −0,000054 bis +0,000131 Nats pro
Token. Beide Seeds hatten auf PG16 eine geringfügig kleinere
und auf PG55 eine geringfügig größere Marge. PG55 blieb beim
Seed 91 in beiden Armen negativ. Die Margen bei 256 und
1.024 Historientokens waren nahezu gleich. Damit liefert
dieser Versuch keinen robusten Nachweis, dass das längere
Trainingspräfix ältere Informationen besser nutzbar macht.
[Trainingswerte](medium-long-prefix-retention9995-training.tsv) ·
[Präfixtausch](medium-long-prefix-retention9995-swaps.tsv)

Im technischen A/B-Kurztest mit Medium, Seed 37 und 1.024
Präfixtokens waren das Exportarchiv und alle Verlustzeilen
nach vier Updates bytegleich. Die reine Trainingszeit betrug
3,240 Sekunden im Ausgangspfad und 3,216 Sekunden ohne
Präfixabfragen. Der einzelne Durchlauf bei parallelem
XL-Training reicht für eine belastbare Durchsatzaussage
nicht aus. Die Zahl gespeicherter Gedächtnisausgaben ergibt
sich direkt aus den beiden Ausführungspfaden.

Im Langkontext-A/B-Lauf der skalaren Token-Abrufprobe
stimmten alle 135 Ergebniszeilen bis auf die Laufzeitfelder
exakt überein. Je Arm wurden drei Seeds mit denselben
Abrufen bis 1.024 Fülltokens geprüft. Die End-to-End-Zeit
lag bei 111,62 Sekunden im Ausgangspfad und bei 107,32
Sekunden mit übersprungenen Präfixprojektionen. Die
CPU-Zeit sank von 111,19 auf 106,31 Sekunden. Beide Zeiten
enthalten das erneute Training. Der einzelne sequenzielle
Durchlauf lief neben weiteren aktiven Experimenten.
[Messwerte](learned-address-prefix-timing.tsv)

Der Snapshot-Runner akzeptiert jetzt `--wait TRAININGSLOG PID`.
Bei einem Zwischenstand wartet er auf den gepaarten
Validierungseintrag. Beim letzten Update wartet er auf den
gespeicherten finalen Transformer-Checkpoint und verwendet
dessen Basisdatei. Dadurch kann die Präfixtauschmessung
bereits vor Erreichen des gewünschten Updates gestartet werden.

Am letzten Checkpoint von Seed 17 (Update 1.024) blieb der
NERVA-Verlust bei jedem der 60 gepaarten Fenstervergleiche
über beide Bücher und Historienlängen gleich, bis zur
ausgegebenen Genauigkeit. Nullmargen entstanden hier
durch gleiche Fensterwerte. Die moderne Referenz reagierte
in allen geprüften Fenstern. Bei 240 Historientokens war
der echte Präfix im Mittel um 0,015047 Nats pro Token auf
PG16 und um 0,023301 auf PG55 günstiger. Auf PG55 gewann
der echte Präfix in sieben von 15 Fenstern. Die Größe
der einzelnen Effekte erklärt dort die positive Marge.
Das Ergebnis betrifft feste Fenster mit 16 gemeinsamen
jüngsten Tokens und denselben Textsplit.
[Messwerte](xl-paired-context-seed17-update1024.tsv)

Der Snapshot-Runner schreibt jetzt zusätzlich
`context-windows.tsv`. Er weist je Modell und Historie
positive, negative und unveränderte Fenster aus sowie
die größte absolute Fensterdifferenz. Damit bleibt
sichtbar, ob sich Effekte verschiedener Vorzeichen im
Mittel aufheben.

### Freie XL-Generierung und kontrollierter Buchkontext

Die finalen Archive von Seed 17 erzeugten für dieselben
24 Buchprompts je eine Fortsetzung mit Sampling-Seed 149.
Beide Modelle trafen null der exakten nächsten Buchwörter.
NERVA erzeugte 37 wiederholte Zeichen-Viererfolgen und der
Transformer 28 bei jeweils 1.464 bewerteten Viererfolgen.
In einer verblindeten KI-Pilotbewertung von sechs Paaren
war die Referenz viermal relativ lesbarer. Zwei Paare
waren gleichauf. Beide Modelle erhielten in allen sechs
Paaren null Punkte für Kohärenz. Der einzelne Sampling-Seed
und das kleine Bewertungsset begrenzen die Aussagekraft.
[Fortsetzungen](xl-seed17-update1024-generation.tsv) ·
[Bewertungsbogen](xl-seed17-update1024-blind-pilot.tsv)

Der zusätzliche Needle-Versuch bettet eine kurze Festlegung
eines Geheimworts in unveränderte Tokens aus den Testbüchern
ein und fragt es nach einem gemeinsamen Textsuffix ab.
Jeder Fall verwendet zwei unterschiedliche Einzeltokens,
die weder in den Fülltokens noch in der Frage vorkommen.
Beide Kandidaten werden sowohl beim ersten als auch beim
zweiten gespeicherten Wort bewertet. Ein erfolgreicher
Paarabruf erfordert, dass die Präferenz bei derselben Frage
mit dem gespeicherten Wort wechselt. Beide Kontextlängen
verwenden dieselben Kandidaten und dasselbe Ende des
Fülltexts. Der kontrollierte Versuch dient der Prüfung eines
gezielt abrufbaren Details im Buchkontext.

```sh
python3 docs/benchmarks/tools/paired_snapshot_generation.py "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" --update 1024 --needle-recall
```

Der Geheimworttest für die finalen XL-Archive von Seed 17
ergab bei beiden Modellen **null erfolgreiche Wechsel**
in je zwölf Gegenproben pro Distanz. Bei 32 und 242
Fülltokens wählten beide Modelle je sechs von zwölf
Einzelalternativen pro Buch korrekt. Diese Zahl entstand
dadurch, dass sie jeweils dieselbe Alternative bevorzugten,
unabhängig vom gespeicherten Wort. Die positiven
Präfixtauschmargen der Transformer-Referenz belegen für
diese Aufgabe somit keinen gezielten Abruf.
[Messwerte](xl-paired-needle-seed17-update1024.tsv)

Bei Update 768 von Seed 37 blieb NERVAs Verlust beim
Präfixtausch erneut in allen 60 Fenstern gleich. Für die
Referenz war der echte 240-Token-Präfix auf PG16 um
0,009668 Nats pro Token günstiger und auf PG55 um
0,001132 ungünstiger. Beide Modelle wurden auf denselben
Fenstern und mit 16 gemeinsamen jüngsten Tokens bewertet.
[Messwerte](xl-paired-context-seed37-update768.tsv)

Für die Medium-Folgeprobe unterstützt der Snapshot-Runner
mit `--nerva-archive` einen gespeicherten assoziativen
Readout. Der Referenztransformer, die Vergleichspositionen
und die Tokenisierung bleiben gleich. Der assoziative
Arm verwendet den bereits trainierten Medium-Readout mit
Retention 0,9995 und langem Trainingspräfix. Der zugehörige
Ausgabe-Head wurde bei dessen Fit mittrainiert.

Der Medium-Vergleich umfasst zusätzlich eine Ablation
aus demselben Fit-Archiv mit `--ablate-archive`. Beide
Arme verwenden denselben trainierten Ausgabe-Head.
Die Ablation deaktiviert den assoziativen Readout.
Damit lässt sich dessen aktueller Beitrag vom Effekt
des zuvor mittrainierten Ausgabe-Heads unterscheiden.

Im Medium-Vergleich bei 32 und 242 Fülltokens gelang
weder mit dem ursprünglichen Backbone noch mit dem
mittrainierten Ausgabe-Head und deaktiviertem Speicher
ein korrekter Präferenzwechsel. Mit aktivem Speicher
blieb die Zahl korrekter Wechsel ebenfalls null. Der
Speicher veränderte die mittlere Marge bei 32 Fülltokens
auf beiden Büchern geringfügig um rund 0,0014 Nats.
Bei 242 Fülltokens blieb der Effekt nahe null.
Alle 96 Fälle und die Transformer-Werte waren zwischen
den drei Armen identisch zugeordnet.
[Gepaarte Medium-Auswertung](medium-paired-needle-seed37-update4096.tsv)

Die Probe enthält nun zusätzlich einen Nahvergleich
ohne Fülltokens. Das Medium-Ausgangsmodell und die
Transformer-Referenz erzielten auch dort jeweils null
korrekte Präferenzwechsel. Die Daten erlauben deshalb
für diese Modelle keine eindeutige Zuschreibung der
Fehler zu langen Kontexten. Der Vergleich mit aktivem
und deaktiviertem Medium-Speicher bei null Fülltokens
verwendet denselben Ausgabe-Head.

```sh
python3 docs/benchmarks/tools/paired_needle_report.py backbone/needle.log \
  --compare-readout memory-ablated=memory-ablated/needle.log \
  --compare-readout memory=memory/needle.log
```

Der vollständige Nahvergleich bestätigte null korrekte
Präferenzwechsel in allen drei Medium-Armen. Mit aktivem
Speicher lag die Marge direkt nach der Festlegung bei
0,002886 Nats auf PG16 und 0,002735 auf PG55. Bei demselben
Ausgabe-Head ohne Gedächtnis war die Marge bis auf
Rundungsabweichungen null. Der Speicher erzeugt hier
eine kleine messbare Reaktion, die keine der
Kandidatenentscheidungen umkehrt.
[Auswertung mit Nahkontrolle](medium-paired-needle-near-seed37-update4096.tsv)

Die Kalibrierung trainiert den Geheimwortabruf explizit
auf drei anderen Büchern und einem vom Test getrennten
Wortpool. Der Backbone-Arm und der assoziative Arm starten
am selben Medium-Trainingscheckpoint. Je Update enthalten
vier Gegenproben beide korrekten Zielwörter. Bewertet wird
nur das abgerufene Wort. Die Distanz wechselt zwischen
null und 32 Fülltokens, die jeweils 32 Updates ergeben
256 bewertete Zielübergänge pro Arm. Der assoziative Arm
verwendet NormalizedDelta mit Lesen vor Schreiben,
BlockMean-Schlüssel und feste Retention 0,995.
Der Transformer bleibt eine unkalibrierte Referenz für
die Auswertung, während der kontrollierte Trainingsvergleich
die beiden NERVA-Arme betrifft.

```sh
cargo build --offline --locked --release --example train_text --features checkpoint,cuda
python3 docs/benchmarks/tools/paired_needle_calibration.py \
  target/release/examples/train_text "$NERVA_TRAINING_CHECKPOINT" \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" \
  "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" --snapshot-update 4096
```

Die erste Kalibrierung erreichte mit beiden NERVA-Armen
weiterhin null erfolgreiche Präferenzwechsel auf den
unbekannten Testwörtern. Beim assoziativen Arm stieg die
mittlere Marge im Nahvergleich auf 0,074884 Nats auf
PG16 und 0,050454 auf PG55. Nach 32 Fülltokens war die
Marge auf beiden Büchern leicht negativ. Nach 242
Fülltokens lag sie nahe null. Die Vorhersagen des
gepaarten, unkalibrierten Transformers waren in beiden
Auswertungen identisch. Der Trainingsverlust sank,
doch die gemessene Reaktion im Nahvergleich reichte
noch für keine beidseitig richtige Entscheidung.
[Gepaarte Kalibrierung](medium-paired-needle-calibrated-seed37.tsv)

Der nächste Arm startet mit derselben BlockMean-Geometrie.
Er trainiert die Projektionen für Schreibschlüssel und
Abfragen getrennt mit SGD und Lernrate 0,3. Zieltokenbudget,
Trainingsfenster, Retention und Lesereihenfolge bleiben
gleich. Der Kalibrierungsrunner nimmt den zusätzlichen
Arm mit `--addressed` auf.

Die getrennt trainierten Adressprojektionen erreichten
ebenfalls null korrekte Präferenzwechsel. Bei 242
Fülltokens waren die mittleren Margen auf beiden Büchern
leicht negativ (PG16 −0,001112, PG55 −0,000796 Nats).
Die ursprünglichen drei Trainingsarme sind im selben
Bericht mit identischen Fällen und Referenzwerten enthalten.

Die Ein-Schreib-Kontrolle aktiviert im vorhandenen
assoziativen Archiv nur die Schreibvorgänge für die
beiden möglichen Geheimworttokens. Jeder Kontext enthält
genau einen dieser Tokens. Alle Fülltokens, die Frage
und der Satzrahmen laufen weiterhin durch den Backbone.
Sie ändern die assoziative Matrix und ihre Retention
in dieser Auswertung nicht. Der Eingriff verwendet
die bereits trainierten Projektionen und den gleichen
Ausgabe-Head. Er misst, ob die gespeicherte Information
abrufbar bleibt, wenn spätere Writes und deren
Retentionsschritte unterdrückt werden.

```sh
python3 docs/benchmarks/tools/paired_snapshot_generation.py "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" \
  --update 4096 --needle-recall --nerva-archive "$CALIBRATED_MEMORY_ARCHIVE" --single-write
```

Die Ein-Schreib-Kontrolle hält die Nahmarge des
BlockMean-Readouts auch nach 242 Fülltokens bei rund
0,073 Nats auf PG16 und 0,071 auf PG55. Die Margen
ändern sich über die drei Distanzen um weniger als
0,000001 Nats. Trotzdem wechselt das Modell in keinem
Fall korrekt zwischen beiden Zielwörtern. Die getrennt
trainierten Projektionen zeigen ebenfalls eine
nahezu distanzunabhängige Reaktion, dort jedoch mit
negativer Marge. Das Ausschalten späterer Writes
erhält den gemessenen Einfluss des gespeicherten Worts.
Die Übersetzung dieses Einflusses in die richtige
Ausgabeentscheidung bleibt offen.
[Ein-Schreib-Kontrolle](medium-paired-needle-single-write-seed37.tsv)

Der Folgelauf trainiert Schlüssel- und Abfrageprojektionen
mit nur einem erlaubten Schreibvorgang pro Fenster. Der
Schreibort ist die vorgegebene Position des zu speichernden
Worts. Die positionale Maske gilt für alle Beispiele eines
Batches. Unterdrückte Schreibpositionen berechnen ihre
neuronalen Zustände und Abfragen weiterhin. Der Fit
verwendet denselben Checkpoint und dieselben 256
Zielübergänge wie der unmaskierte Arm. Bei Auswertung
wird wieder nur das gespeicherte Wort zum Schreiben
zugelassen. Der Runner nimmt diesen versuchsweise
vorgegebenen Schreibort mit `--masked-addressed` auf.

Mit der Ein-Schreib-Maske schon während der Kalibrierung
erreichte Seed 37 bei beiden Testbüchern jeweils einen
korrekten Präferenzwechsel von sechs und damit insgesamt
zwei von zwölf. Die Zahl blieb von null bis 242 Fülltokens
gleich. Der identische Ausgabe-Head ohne Gedächtnis
erreichte keinen Wechsel. Der Effekt ist damit unter
kontrolliertem Schreiben messbar, aber bei der Mehrheit
der unbekannten Wortpaare bleibt die richtige Entscheidung
aus. Die zweite Seed-Replikation verwendet dasselbe Budget
und dieselbe Maske.
[Messwerte](medium-paired-needle-mask-trained-seed37.tsv)

Der Residualbericht zieht für jeden Kandidaten den Verlust
desselben Archivs mit deaktiviertem Speicher ab, bevor er
die Kandidaten vergleicht. Dadurch lässt sich prüfen, ob
sich allein der Beitrag des Readouts in die richtige
Richtung ändert. Differenzen bis 0,00001 Nats gelten in
diesem Bericht als Gleichstand. Beim maskiert trainierten
Archiv erreichte auch der Residualbericht zwei von zwölf
korrekten Präferenzwechseln. Beim nachträglich maskierten
BlockMean-Archiv blieb die Zahl null. Die unveränderte
Vorliebe des Ausgabe-Heads erklärt den Befund damit
nicht allein.
[Maskiertes Training](medium-paired-needle-mask-trained-residual-seed37.tsv) ·
[Nachträgliche Maske](medium-paired-needle-single-write-residual-seed37.tsv)

Die Seed-91-Replikation erreichte mit positionell maskiertem
Training drei von zwölf korrekten Präferenzwechseln.
Die Trefferzahl blieb von null bis 242 Fülltokens gleich.
Die Ablation desselben Archivs erreichte null von zwölf.
Auch der Residualbericht ergibt drei korrekte Wechsel,
verteilt über beide Testbücher. Zusammen mit Seed 37
ergibt das bei 242 Fülltokens fünf von 24 Wechseln mit
aktivem Speicher und null von 24 ohne Speicher.
[Seed 91](medium-paired-needle-mask-trained-seed91.tsv) ·
[Residualvergleich](medium-paired-needle-mask-trained-residual-seed91.tsv)

Der nächste Arm erweitert nur den Wortpool der
positionsmaskierten Kalibrierung. Er verwendet
gewöhnliche Wörter aus den Trainingsbüchern, die der
Tokenizer jeweils als ein einzelnes Token kodiert.
Alle vorgegebenen Testwörter sind ausgeschlossen.
Der Pool enthält in diesem Lauf 681 Wörter. Von den
256 bewerteten Trainingsübergängen betreffen 217
verschiedene Zielwörter. Füllfenster, Schreibpositionen,
Startcheckpoint und Zahl der Updates bleiben gleich.
Der Runner nimmt den Arm mit `--diverse` auf.

Der größere Wortpool ließ bei Seed 37 die Zahl korrekter
Präferenzwechsel unverändert bei zwei von zwölf. Die
mittlere Marge nach 242 Fülltokens sank von 0,056871 auf
0,013186 Nats auf PG16 und von 0,171992 auf 0,013234 auf
PG55. Mit dem festen Budget ist eine größere Wortvielfalt
damit für diesen Lauf kein Vorteil. Der Versuch verändert
die Menge verschiedener Wörter und damit auch die Zahl
der Wiederholungen pro Wort. Eine längere Kalibrierung
mit dem größeren Wortpool wurde hier nicht geprüft.
[Gepaarte Auswertung](medium-paired-needle-mask-diverse-seed37.tsv)

Die gepaarten XL-Läufe verarbeiten in jedem vollständigen
256-Update-Intervall je 131.072 Zieltokens pro Modell.
Seed 37 erreichte im Intervall bis Update 768
21,27 Ziele pro Sekunde für NERVA und 282,40 für die
Transformer-Referenz. Bei Seed 17 waren es im gleichen
Intervall 18,39 und 244,64. Das sind Trainingszeiten der
beiden ausgeführten Pfade. Auswertung und Dateiausgabe
sind in diesen Durchsätzen nicht enthalten. Die
Validierung liegt bei beiden Seeds ab Update 768 zugunsten
der Referenz. Die Zahlen trennen den derzeitigen
technischen Durchsatzabstand vom separat gemessenen
Kontextverhalten.
[Trainingsintervalle](xl-paired-training-intervals.tsv)

Die automatische Wartefunktion prüft die Prozessidentität
des Trainingsjobs. Ein beendeter Prozess oder eine
wiederverwendete Prozessnummer beendet die Wartephase,
falls der geforderte Snapshot noch fehlt.

Die längere Medium-Kalibrierung verwendet 128 Updates und
1.024 Zieltokens je Arm. Sie vergleicht den kompakten und
den größeren Wortpool bei identischem Budget und prüft
beide Archive zusätzlich ohne assoziativen Readout.
Damit lässt sich der Einfluss des Speichers weiterhin
vom mittrainierten Ausgabe-Head unterscheiden.

```sh
python3 docs/benchmarks/tools/paired_needle_calibration.py \
  target/release/examples/train_text "$NERVA_TRAINING_CHECKPOINT" \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" \
  "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" \
  --snapshot-update 4096 --updates 128 --only-masked --ablate-mask
```

Mit dem größeren Pool erreichte Seed 37 bei 242 Fülltokens
drei von zwölf korrekten Präferenzwechseln. Beim kompakten
Pool und bei beiden Ablationen waren es null von zwölf.
Der breitere Lauf verwendete 525 verschiedene Zielwörter
aus 681 möglichen. Beim kleineren Budget von 256 Zieltokens
hatten beide Pools zwei korrekte Wechsel erreicht. Mehr
Kalibrierung verbesserte in diesem Seed den breiten Arm von
zwei auf drei und verschlechterte den kompakten von zwei
auf null. Die Befunde gelten für Auswertung mit vorgegebenem
Schreibort und zwei Testbüchern.
[Auswertung mit 1.024 Zieltokens](medium-paired-needle-mask-budget128-seed37.tsv)

Die Auswertung derselben Archive mit `--all-writes` lässt
auch die Fülltokens in den assoziativen Speicher schreiben.
Beide Wortpools erreichten dabei null von zwölf korrekten
Präferenzwechseln bei 0, 32 und 242 Fülltokens. Beim breiten
Pool fiel die über beide Testbücher gemittelte Marge nach
242 Fülltokens von 0,203075 Nats mit Schreibmaske auf
−0,000029 Nats ohne Maske. Der beobachtete Vorteil hängt
in diesem Versuch vom vorgegebenen Schreibort ab. Der
Runner kann jetzt beide Auswertungen am selben trainierten
Archiv durchführen.
[Vergleich mit und ohne Schreibmaske](medium-paired-needle-mask-transfer-seed37.tsv)

## Wiederverwendete Transportpuffer im kontinuierlichen XL-Backward

Zwei gepaarte CUDA-Replay-Versuche starteten am XL-Checkpoint
von Seed 37 bei Update 768. Jeder Arm verarbeitete ein Update
mit 512 Zielübergängen und Segmentlänge 12. Die Reihenfolge
war Basisvariante vor Änderung im ersten Paar und umgekehrt
im zweiten. Beide Builds verwendeten dieselben lokalen
Framework- und Token-Änderungen für die Struktur-API. Der
einzige Unterschied zwischen den Builds war die Pufferänderung
in Framework-Commit `ece3060`.

| Paar | Update Basis (s) | Update Änderung (s) | Replay-Backward Basis (s) | Replay-Backward Änderung (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16,391 | 16,303 | 5,505 | 5,494 |
| 2 | 16,239 | 16,444 | 5,505 | 5,506 |

Trainingsverlust, Modellarchiv und Trainingsarchiv stimmen
in beiden Paaren überein. Die Host-RSS-Spitze blieb in allen
Läufen bei rund 6,35 GB. Die geringere Zahl temporärer
Allokationen zeigt in dieser Stichprobe keinen reproduzierbaren
Vorteil bei Laufzeit oder Speicherspitze.
[Messprotokoll mit Eingabe- und Archivprüfsummen](xl-replay-reused-transport.json)

## Abruf nach Training mit allen Schreibpositionen

Die Kontrollhypothese ist, dass das Modell mit zusätzlichen
Schreibvorgängen besser umgehen kann, wenn diese bereits beim
Training auftreten. Der Runner trainiert deshalb zwei Varianten
mit demselben breiten Wortpool, denselben Beispielen, derselben
Adressinitialisierung und demselben Zielbudget. Ein Arm schreibt
beim Training nur an der vorgegebenen Wortposition, der andere
an allen Positionen. Beide Archive werden mit allen erlaubten
Schreibpositionen und mit deaktiviertem Speicher ausgewertet.
Das maskiert trainierte Archiv wird zusätzlich mit der
vorgegebenen Schreibposition ausgewertet. Das Kriterium ist ein
korrekter Präferenzwechsel bei vertauschtem gespeichertem Wort
und sonst gleichem Kontext.

```sh
python3 docs/benchmarks/tools/paired_needle_calibration.py \
  target/release/examples/train_text "$NERVA_TRAINING_CHECKPOINT" \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" \
  "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" \
  --snapshot-update 4096 --updates 128 --unmasked-diverse --ablate-mask
```

Die Ablationsdifferenz verfeinert den Befund für den breiten
Pool. Bei 242 Fülltokens kippt der Speicherbeitrag für sich
genommen in keinem der zwölf Paare in beide Zielrichtungen.
Das gilt auch mit der vorgegebenen Schreibposition, bei der
das vollständige Modell drei korrekte Wechsel erreicht.
Die Ablation zeigt, dass der Speicher für diese Wechsel
gebraucht wird. Die isolierte Differenz zeigt zugleich, dass
der Beitrag des Speichers allein bei diesem Entscheidungskriterium
keinen der drei Wechsel liefert. Künftige Kalibrierungsläufe
schreiben diesen Vergleich automatisch nach `memory-residual.tsv`.
[Auswertung der Ablationsdifferenzen](medium-paired-needle-mask-transfer-residual-seed37.tsv)

Der maskiert trainierte breite Arm repliziert das Verhalten
bei Seed 91. Nach 242 Fülltokens erreicht er mit vorgegebenem
Schreibort fünf von zwölf korrekten Wechseln. Alle
Schreibpositionen zugelassen oder den Speicher deaktiviert
ergibt jeweils null von zwölf. Seed 37 erreichte in denselben
drei Bedingungen drei, null und null. Im Residualvergleich
mit vorgegebenem Schreibort erreicht Seed 91 fünf von zwölf
Wechseln, Seed 37 null von zwölf. Der isolierte Beitrag des
Speichers variiert damit zwischen den Seeds, während der
Verlust der Abruffähigkeit beim Wegfall der Maske in beiden
Läufen auftritt. Das sind die Ergebnisse der maskiert
trainierten Arme. Die ohne Maske trainierten Arme gehören
zur anschließenden Auswertung.
[Seed 91](medium-paired-needle-mask-transfer-seed91.tsv) ·
[Ablationsdifferenzen](medium-paired-needle-mask-transfer-residual-seed91.tsv)

## Routing-Parametergradienten im XL-Replay

Der Folgeversuch vergleicht Framework-Commit `825fba2` mit
`ece3060` auf demselben Seed-37-Checkpoint bei Update 768.
Beide Builds enthalten dieselben lokalen Änderungen an der
Struktur-API. Jedes Update verarbeitet 512 Zielübergänge.
Die Änderung vermeidet in der Berechnung trainierbarer
Routing-Gradienten Arbeit für statische Gates sowie einen
Einservektor für Graphen ohne Gate-Kanäle.

| Paar | Update Basis (s) | Update Änderung (s) | Replay-Backward Basis (s) | Replay-Backward Änderung (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 17,326 | 18,232 | 5,657 | 6,155 |
| 2 | 18,107 | 17,880 | 6,012 | 5,897 |

Die Archive und Verluste stimmen zwischen den Varianten
in beiden Paaren überein. Laufzeit und Host-Speicherspitze
zeigen in diesem XL-Versuch keine reproduzierbare Verbesserung.
[Messwerte und Prüfsummen](xl-replay-routing-gradient.json)

Bei der Entwicklung neuer Gedächtnisvarianten kann der
Kalibrierungsrunner mit `--validation-only` das
Validierungsbuch statt der Testbücher bewerten. Der Modus
wird in `inputs.json` erfasst. Der Runner speichert vor
dem Training eine Kopie des Binaries pro Lauf, damit ein
späterer Build die anschließenden Auswertungen nicht ändert.

## Direktes Training mit allen Schreibpositionen

Das Training mit allen Schreibpositionen erreichte nach
242 Fülltokens bei beiden Seeds null von zwölf Abrufwechseln.
Ohne Fülltokens erreichte jeder Seed einen von zwölf
Wechseln. Bei 32 Fülltokens blieb Seed 37 bei einem Wechsel
und Seed 91 fiel auf null. Beide Ablationen blieben bei
null. Je Arm wurden 1.024 Zielübergänge und 525 verschiedene
Zielwörter aus demselben Pool mit 681 Wörtern verarbeitet.
Die Auswertungen liefen teilweise mit einem neu gebauten
Binary, dessen zusätzlicher Validierungsmodus bei diesen
Testfällen deaktiviert war.
[Seed 37](medium-paired-needle-unmasked-fit-seed37.tsv) ·
[Seed 91](medium-paired-needle-unmasked-fit-seed91.tsv)

Der nächste Validierungsversuch vergleicht ein festes
Schreibgate mit einem trainierbaren Gate. Beide starten mit
demselben Gate-Wert von 0,5 und erlauben Schreibvorgänge
an jeder Position. Im trainierbaren Arm fließt der Gradient
des Abrufverlusts über die vorhandene adressierte
Gedächtniskomponente auch in das Gate. Damit prüft der
Versuch, ob die Eingabe das Schreiben sinnvoll steuern
kann. Die Vergleichsgruppe hält das Gate bei 0,5, bei
gleichem Wortpool, Zielbudget und Adressinitialisierung.

```sh
python3 docs/benchmarks/tools/paired_needle_calibration.py \
  target/release/examples/train_text "$NERVA_TRAINING_CHECKPOINT" \
  "$PAIRED_TRAINING_COMMAND_JSON" "$NEW_OUTPUT" \
  "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" \
  --snapshot-update 4096 --updates 128 --write-gate --ablate-mask --validation-only
```

Die Gate-Auswertung schreibt zusätzlich `write-gates.tsv`,
wenn ein Archiv ein aktives Schreibgate enthält und die
Positionen nicht manuell maskiert werden. Für jede der
beiden Varianten eines Satzes enthält die Tabelle die
Stärke am zu speichernden Wort und die Summe der Stärken
über die Fülltokens. Das Verhältnis hilft bei der Diagnose,
ob das Gate den Schreibort selektiv bevorzugt. Die Summe
misst Gate-Stärken, keine tatsächliche Änderung der
Speichermatrix, die auch von Adressen und Werten abhängt.

Die automatisch erzeugte `write-gate-summary.tsv` mittelt je
Buch und Distanz getrennt über Zielwörter und Füllpositionen.
Ein Gate, das alle Schreibvorgänge gleichermaßen dämpft,
kann dadurch von einem Gate unterschieden werden, das
dem Zielwort im Mittel eine höhere Stärke gibt. Bei null
Fülltokens ist die Vergleichsspalte mit `NA` markiert. Das feste Gate
ergab in der Kontrollmessung bei 32 und 242 Fülltokens
jeweils 0,5 für beide Mittelwerte.

Bei Seed 37 bevorzugt das trainierbare Gate auf dem
Validierungsbuch das Zielwort. Über zwölf Prompts mit
242 Fülltokens liegt die mittlere Stärke am Zielwort bei
0,963 und je Füllposition bei 0,250. Beim festen Gate
sind es jeweils 0,500. Die aufsummierte Stärke über die
242 Füllpositionen sinkt von 121 auf rund 60,4 pro Prompt.

| Fülltokens | Festes Gate | Trainierbares Gate |
| ---: | ---: | ---: |
| 0 | 1 von 6 | 2 von 6 |
| 32 | 0 von 6 | 1 von 6 |
| 242 | 0 von 6 | 0 von 6 |

Die Tabelle zählt Abrufwechsel in beiden Zielrichtungen.
Die Ablationsdifferenz ergibt für das trainierbare Gate
einen Wechsel bei null Fülltokens und null bei 32 sowie
242. Der Versuch zeigt selektive Schreibstärken, aber
nach 242 Fülltokens keinen erfolgreichen Abruf. Die
Replikation auf Seed 91 verwendet dasselbe Budget und
dasselbe Validierungsbuch.
[Abruf](medium-paired-needle-write-gate-seed37.tsv) ·
[Ablationsdifferenz](medium-paired-needle-write-gate-residual-seed37.tsv) ·
[Schreibstärken](medium-paired-needle-write-gate-strength-seed37.tsv)

Der Vergleich mit `--long-filler 242` trainiert beide Gates
abwechselnd ohne Fülltokens und mit 242. Die Auswertung
bleibt bei 0, 32 und 242 Fülltokens auf dem
Validierungsbuch. Das Zielbudget bleibt bei 1.024
Übergängen je Arm. Wegen der längeren Trainingsfenster
steigt die Zahl der verarbeiteten Eingaben. Die längeren
Passagen können außerdem andere Kandidaten ausschließen.
Der Vergleich von festem und trainierbarem Gate bei
242 Trainingsfülltokens ist gepaart. Vergleiche mit dem
früheren 32-Token-Lauf prüfen den geänderten Trainingsplan
einschließlich dieses höheren Rechenbudgets.

Der Runner protokolliert je Arm Eingabe- und Zieltokens
sowie die verstrichene Zeit des Fit-Prozesses in
`training-budget.tsv`. Er prüft identische Eingabebudgets
der Vergleichsarme, wenn das gewählte Binary Eingaben
ausweist. Der Zwei-Update-Test des neuen Binaries ergab
112 beziehungsweise 2.048 Eingaben für acht Ziele je
Update. Daraus ergeben sich für 128 Updates mit
wechselnden Distanzen 138.240 Eingaben pro Arm bei
0/242 und rechnerisch 30.720 bei 0/32. Beide Pläne
haben 1.024 Ziele. Das Verhältnis von 4,5 gilt für
Eingabetokens. Rechenoperationen und Laufzeit hängen
zusätzlich vom ausgeführten Pfad ab.

Für die im Versuch verwendete Regel `NormalizedDelta`
mit Divisor `max(1, ‖key‖²)` begrenzt der Lean-Satz
`gatedAssociationNormalizedDeltaRead_fold_difference_sq_le_gate_sum`
den quadrierten Abfrageunterschied zweier Gedächtniszustände
bei identischen weiteren Schreibvorgängen und derselben Abfrage.
Der Faktor gegenüber der anfänglichen quadrierten
Zustandsdifferenz und der quadrierten Abfragenorm ist
höchstens `exp(-2 * (1 - retention) * sum(gates))`.
Bei Retention 0,995 liefert die gemessene Gate-Folge des
festen Arms über 242 Füllpositionen einen Faktor von
0,298. Die Folgen des trainierbaren Arms ergeben Faktoren
zwischen 0,518 und 0,580. Die Faktoren illustrieren die
Schranke unter der Annahme identischer Schreibfolgen. Beim
Wechsel des Zielworts können sich die späteren
Backbone-Zustände, Schlüssel, Werte und Gates unterscheiden.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/0d0929b/Token/Memory/DeltaRead.lean)

Seed 91 bestätigt die selektive Gewichtung nach Training
mit 0 und 32 Fülltokens. Das trainierbare Gate erreicht
nach 242 Fülltokens im Mittel 0,925 am Zielwort und
0,353 je Füllposition. Beim festen Gate bleiben beide
Werte bei 0,500. Die Abrufwerte jeder Variante stimmen
zwischen ursprünglichem Lauf und zusätzlicher Gate-Diagnose
überein.

| Fülltokens | Festes Gate, korrekte Wechsel | Trainierbares Gate, korrekte Wechsel |
| ---: | ---: | ---: |
| 0 | 1 von 6 | 1 von 6 |
| 32 | 0 von 6 | 0 von 6 |
| 242 | 0 von 6 | 0 von 6 |

Der kurze Vorteil aus Seed 37 repliziert sich im
vollständigen Modell nicht. Bei null Fülltokens enthält
die Ablationsdifferenz von Seed 91 drei korrekte Wechsel
mit trainierbarem Gate und einen mit festem Gate. Bei
32 und 242 Fülltokens ergibt die Ablationsdifferenz
für beide Gates null Wechsel. Die Selektivität ist in
beiden Seeds messbar. Ein stabiler Abrufvorteil bleibt
bei diesem Trainingsplan offen.
[Abruf](medium-paired-needle-write-gate-seed91.tsv) ·
[Ablationsdifferenz](medium-paired-needle-write-gate-residual-seed91.tsv) ·
[Schreibstärken](medium-paired-needle-write-gate-strength-seed91.tsv)

## Ressourcenmessung im späteren XL-Trainingsabschnitt

Nach der protokollierten Meldung für Update 856 wurde
derselbe Seed-37-Prozess 25-mal im Abstand von etwa
einer Sekunde abgefragt. Während der Stichprobe erschien
keine weitere Acht-Update-Meldung. Der Prozess nutzte
im Median 99,88 % eines CPU-Kerns und 5,87 GiB residenten
Hostspeicher. Die beobachtete Hostspitze lag bei 7,71 GiB.
Der CUDA-Speicher des Prozesses lag durchgehend bei
788 MiB. Auf dem gesamten Gerät waren bis zu 5.163 von
12.288 MiB belegt. Die geräteweite GPU-Auslastung lag
im Median bei 2 % und erreichte in der Stichprobe 45 %.

Die Stichprobe wiederholt damit das Ressourcenmuster
des Abschnitts um Update 608. Die geräteweite Auslastung
kann keinem einzelnen Prozess zugeordnet werden. Die
Werte beschreiben die gemessenen Intervalle und geben
keine Obergrenze für den gesamten Lauf.
[25 Abfragen nach Update 856](xl-seed37-live-resource-sample-update856.tsv)

## Zählung aktiver Kanten im XL-Replay

Framework-Commit `85a5ff2` verlegte die Zählung aktiver
Signalkanten in die aufgezeichnete Aggregation. Für den
Vergleich mit `825fba2` nutzten beide Builds denselben
lokalen Struktur-API-Stand, den Seed-37-Checkpoint bei
Update 768 und je 512 Zielübergänge pro Update.

| Paar | Getrennte Zählung (s) | Zählung in der Aggregation (s) |
| --- | ---: | ---: |
| 1 | 16,528 | 17,185 |
| 2 | 16,339 | 17,597 |

Verlust und beide Archive stimmten in jedem Paar überein.
Die Zählung in der Aggregation war in beiden Paaren
langsamer. Framework-Commit `ec7cdec` stellt die
getrennte Zählung wieder her. Eine unabhängige Änderung
lässt beim kontinuierlichen Rückwärtslauf die dafür
ungenutzten per Kante aufgezeichneten Signalbeiträge weg.
Ihre Wirkung auf Replay-Zeit und Speicherbedarf wird
separat gemessen.
[XL-Vergleich der Kantenzählung](xl-replay-edge-count.json)

## Kontinuierliches XL-Replay ohne aufgezeichnete Signalabgaben

Framework `32e5bd4` und Token `931c5f1` lassen im
kontinuierlichen Checkpoint-Replay die per Kante
aufgezeichnete Signalabgabe weg. Die Vorwärtsrechnung
aggregiert die Beiträge weiterhin. Beide Builds im
Vergleich verwendeten denselben lokalen Stand der
Struktur-API und die Kantenzählung von `85a5ff2`.
Jeder Arm setzte denselben Seed-37-Checkpoint bei
Update 768 um 512 Zielübergänge mit Segmentlänge 12 fort.

| Paar | Update Basis (s) | Update kompakt (s) | Replay-Vorwärts Basis (s) | Replay-Vorwärts kompakt (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 17,313 | 16,917 | 5,889 | 5,356 |
| 2 | 18,363 | 16,483 | 6,251 | 5,218 |

Verlust und Checkpoints stimmen in beiden Paaren überein.
Die Host-RSS-Spitze blieb bei rund 6,35 GB. Die
Replay-Vorwärtsphase war in beiden Paaren kürzer. Die
Messung erfasst je Arm ein Update und wurde bei weiteren
laufenden Experimenten auf demselben Rechner durchgeführt.
Der Folgeversuch verwendet die wiederhergestellte
getrennte Kantenzählung und die Übergabe der verwendeten
Gate-Puffer an die Aufzeichnung.
[XL-Vergleich der verkürzten Aufzeichnung](xl-replay-compact-recording.json)

## Kombiniertes XL-Replay mit übernommenen Gate-Puffern

Der Vergleich verbindet die verkürzte Replay-Aufzeichnung
mit der Übernahme der bereits verwendeten Gate-Puffer aus
Framework `01828f4`. Basis ist Framework `825fba2`.
Beide Varianten zählen die aktiven Kanten getrennt von
der Aggregation und verwenden denselben lokalen Stand
der Struktur-API. Die Paare starten am Seed-37-Checkpoint
bei Update 768 und verarbeiten je 512 Zielübergänge mit
Replay-Segmentlänge 12.

| Paar | Update Basis (s) | Update kombiniert (s) | Replay-Vorwärts Basis (s) | Replay-Vorwärts kombiniert (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 18,895 | 18,900 | 6,133 | 4,875 |
| 2 | 15,949 | 15,450 | 4,923 | 4,125 |

Die Checkpoints sind in beiden Paaren bytegleich.
Die Replay-Vorwärtsphase sank um 16 bis 21 Prozent.
Das erste Gesamtupdate blieb praktisch gleich, das
zweite war rund 3 Prozent kürzer. Die Host-RSS-Spitze
blieb bei rund 6,35 GB. Die Messung erfasst die
kombinierte Änderung in zwei einzelnen Updates bei
parallel laufenden Experimenten.
[Messwerte](xl-replay-compact-owned-gates.json)

Der Replay-Profiler erfasst jetzt die Gesamtzahl
aufgezeichneter Rekurrenzschritte und die größte
Nutzlast der Gate- und Signalfelder eines Segments.
Der Wert enthält weder andere Tape-Daten noch
temporäre Puffer und ist daher getrennt von der
gemessenen Host-RSS-Spitze.

Ein instrumentierter Kontrolllauf am selben Checkpoint
zeichnete bei 512 Zielübergängen 1.024 Rekurrenzschritte
auf. Die maximale Nutzlast der Kantenfelder betrug
111.186.432 Bytes und stimmt mit der Rechnung für ein
12-Token-Segment überein. Das Update dauerte 15,552
Sekunden, davon 4,012 Sekunden Replay-Vorwärtsrechnung.
Beide Checkpoints stimmen mit den Prüfsummen des
gepaarten kombinierten Versuchs überein.

## Abruf nach Training mit 242 Fülltokens bei Seed 37

Die Auswertung auf PG514 ergibt für das feste Gate bei
0, 32 und 242 Fülltokens jeweils null korrekte Wechsel
von sechs. Das trainierbare Gate erreicht zwei, null
und null. Beide Arme verarbeiteten dieselben 1.024
Zielübergänge mit 527 unterschiedlichen Zielwörtern.
Die mittlere Gewichtung bei 242 Fülltokens betrug
0,761 am Zielwort und 0,287 je Füllposition. Beim
32-Token-Trainingsplan waren es 0,963 und 0,250.
Der längere Plan stellte bei Seed 37 keinen Abruf
über 242 Fülltokens her. Seed 91 repliziert diesen
Versuch mit identischem Protokoll.
[Abruf](medium-paired-needle-write-gate-long-seed37.tsv) ·
[Ablationsdifferenz](medium-paired-needle-write-gate-long-residual-seed37.tsv) ·
[Schreibstärken](medium-paired-needle-write-gate-long-strength-seed37.tsv)

## XL-Replay mit 12 und 24 Tokens über vier Updates

Beide Varianten verwenden dasselbe Binary mit verkürzter
Tape-Aufzeichnung und übernommenen Gate-Puffern. Sie
beginnen bei Seed 37, Update 768, und trainieren je vier
Updates auf denselben zwei PG11-Fenstern. Jedes Update
verarbeitet 512 Ziele und jeder Arm zeichnet insgesamt
4.096 interne Schritte auf. Die Reihenfolge wechselt
zwischen den beiden Paaren.

| Paar | Segment 12 (s) | Segment 24 (s) |
| --- | ---: | ---: |
| 1 | 59,453 | 60,301 |
| 2 | 60,346 | 60,261 |

Die Einzelverluste und beide finalen Checkpoints stimmen
innerhalb jedes Paars überein. Segment 24 verdoppelt die
größte Nutzlast der Kantenfelder von 111.186.432 auf
222.372.864 Bytes. Die Host-RSS-Spitze liegt in allen
Armen bei rund 6,35 GB. Ein reproduzierbarer Laufzeitgewinn
durch Segment 24 ist in dieser Stichprobe nicht messbar.
Segment 12 bleibt die Einstellung für den XL-Pilot.
[Messwerte](xl-replay-segment12-24-four-updates.json)

## Additive Schreibregel als Gedächtniskontrolle

Mit `--write-rule --long-filler 242 --validation-only`
vergleicht der Runner die bisherige `NormalizedDelta`-Regel
mit der additiven Aktualisierung des Frameworks. Beide
Varianten verwenden ein trainierbares Schreibgate, dieselben
Adressinitialisierungen und dieselben Trainingsbeispiele.
Die additive Variante trägt das äußere Produkt von Wert und
Schlüssel ein. Die Delta-Variante verwendet dagegen den
Vorhersagefehler des bisherigen Speicherzustands und den
geklemmten Normdivisor. Der Vergleich variiert damit die
gesamte Schreibregel. Eine mögliche Verbesserung lässt sich
hier noch keinem einzelnen Bestandteil der Regel zuordnen.

Bei additiven Schreibvorgängen mit identischem Schlüssel,
Wert und Gate hebt sich der gemeinsame Eintrag zwischen zwei
Gedächtniszuständen auf. Lean zeigt für dieselbe Abfrage, dass
die anfängliche Abfragedifferenz exakt mit dem Produkt der
effektiven Retentionsfaktoren multipliziert wird. Dieser
Satz betrifft den Unterschied zweier Zustände bei gleicher
Schreibfolge. Die absoluten Werte der gespeicherten Matrix
können sich trotzdem durch die addierten Einträge ändern.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/d9f358b/Token/Memory/DeltaRead.lean)

Die Gate-Diagnose gibt in `memory-state.tsv` zusätzlich
die euklidische Norm der assoziativen Matrix unmittelbar
vor dem ausgewerteten Abfragetoken aus. So lässt sich
prüfen, ob längere Füllpassagen mit größeren Speicherwerten
einhergehen. Eine größere Norm kann auch aus Einträgen
stammen, die für die gesuchte Information irrelevant sind.

Die zusätzliche Zustandsdiagnose wurde mit dem
`NormalizedDelta`-Archiv aus dem 242-Token-Training
bei Seed 37 geprüft. Die Abruf-Tabelle stimmt bytegleich
mit der ursprünglichen Auswertung überein. Alle 36
Prompts lieferten eine positive Matrixnorm.

| Fülltokens | Prompts | Mittlere Matrixnorm vor Abfrage | Spannweite |
| ---: | ---: | ---: | ---: |
| 0 | 12 | 9,237 | 8,844–10,048 |
| 32 | 12 | 9,093 | 8,152–10,191 |
| 242 | 12 | 11,017 | 10,517–11,745 |

Die höhere mittlere Norm bei 242 Fülltokens geht in
diesem Versuch mit null von sechs korrekten Wechseln
einher. Ein gepaarter Zwei-Update-Pilot vergleicht die
Matrixnormen der additiven und der NormalizedDelta-Regel
bereits vor Abschluss der längeren Kalibrierung.

## Zwei-Update-Pilot der Schreibregeln

Der gepaarte Seed-37-Pilot verarbeitet je 16 Ziel- und
2.160 Eingabetokens. Beim zweiten Update mit 242
Fülltokens beträgt der Trainingsverlust 8,558 Nats
für NormalizedDelta und 35,014 Nats für additive Writes.

| Fülltokens bei Validierung | Mittlere Matrixnorm NormalizedDelta | Mittlere Matrixnorm additiv | Korrekte Wechsel NormalizedDelta | Korrekte Wechsel additiv |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7,467 | 14,962 | 1 von 6 | 0 von 6 |
| 32 | 9,706 | 39,861 | 0 von 6 | 0 von 6 |
| 242 | 11,804 | 178,186 | 0 von 6 | 0 von 6 |

Die additive Matrixnorm ist bei 242 Fülltokens rund
15-mal so groß. Die Messung zeigt das gemeinsame
Auftreten höherer Matrixnormen und höherer
Trainingsverluste in einem frühen Checkpoint. Sie
prüft keine kausale Wirkung einer Normbegrenzung.
Der längere Versuch zeigt, ob die Unterschiede nach
128 Updates bestehen bleiben.
[Abruf](medium-paired-needle-write-rule-pilot-seed37.tsv) ·
[Matrixnormen](medium-paired-needle-write-rule-state-pilot-seed37.tsv)

Der Validierungsrunner unterstützt `--memory-mix` für
archivierte assoziative Readouts. Die Kontrolle setzt
beim additiven Zwei-Update-Checkpoint die Beimischung
für die Ausgabe von 0,5 auf 0,05. Die gespeicherten
Parameter, Adressen, Gates und Schreibregeln sind
identisch. Die aufgezeichneten Matrixnormen werden
zwischen beiden Auswertungen direkt verglichen. Damit
lässt sich der Einfluss der Ausgabemischung vom
Wachstum der Matrix unterscheiden.

Die Kontrolle des additiven Zwei-Update-Checkpoints
bestätigt bytegleiche Tabellen für Schreibstärken und
Matrixnormen bei beiden Mischwerten. Nach 242 Fülltokens
sinkt der mittlere negative Log-Wahrscheinlichkeitswert
der zwölf korrekten Zielwörter durch die kleinere
Beimischung von 21,562 auf 8,933 Nats. Bei null
Fülltokens steigt er von 7,807 auf 8,792 Nats. Bei
beiden Mischwerten gibt es an keiner Distanz einen
korrekten Wechsel in beide Zielrichtungen. Die
schwächere Beimischung reduziert in diesem Checkpoint
die hohen Langdistanzverluste. Der gespeicherte Zustand
und die korrekten Abrufwechsel bleiben gleich.
[Abruf](medium-paired-needle-additive-mix-seed37.tsv) ·
[Zielwortverluste](medium-paired-needle-additive-mix-target-nll-seed37.tsv)

Der Zwei-Update-Pilot zeigt auch Unterschiede in der
Selektion der Schreibpositionen. Bei 242 Fülltokens ist
die mittlere Gate-Öffnung am Zielwort mit additiver
Schreibregel 0,00036, pro Füllposition dagegen 0,39149.
NormalizedDelta erreicht in derselben Auswertung
0,44552 am Zielwort und 0,43857 pro Füllposition.
Der frühe additive Checkpoint schreibt damit das
Zielwort schwächer als die Fülltokens. Eine geringere
Ausgabemischung korrigiert diese Schreibrichtung nicht.

Im 128-Update-Vergleich reproduziert der
NormalizedDelta-Arm alle 128 Trainingsverluste und
die Abruf-Tabelle des vorherigen Seed-37-Laufs exakt.
Die frühe Abnahme des additiven Trainingsverlusts
zwischen Update 2 und 8 von 35,014 auf 8,558 Nats
betrifft verschiedene Trainingsbeispiele derselben
Fülllänge. Die Selektivität des finalen Checkpoints
wird auf denselben Validierungsprompts bestimmt.
[Gate-Werte nach zwei Updates](medium-paired-needle-write-rule-gates-pilot-seed37.tsv)

## 242-Token-Kalibrierung mit Seed 91

Die Replikation verarbeitete je 1.024 Zielübergänge
mit denselben 527 unterschiedlichen Zielwörtern.
Bei 242 Fülltokens erreicht das trainierbare Gate
0,904 am Zielwort und 0,199 je Füllposition. Es weist
damit einen größeren Abstand zwischen Zielwort und
Füllposition als Seed 37 auf. Dennoch erreicht Seed 91
mit festem und trainierbarem Gate bei 0, 32 und 242
Fülltokens jeweils null von sechs korrekten Wechseln.
Bei 242 Fülltokens ergibt sich für beide Seeds und
beide Gate-Varianten insgesamt null von zwölf
korrekten Wechseln pro Gate-Variante. Das direkte
Training auf der langen Distanz und die selektivere
Schreibstärke reichen in diesen Läufen für den Abruf
unbekannter Wörter nicht aus.
[Abruf](medium-paired-needle-write-gate-long-seed91.tsv) ·
[Ablationsdifferenz](medium-paired-needle-write-gate-long-residual-seed91.tsv) ·
[Schreibstärken](medium-paired-needle-write-gate-long-strength-seed91.tsv)

## Direkte Dämpfung des trainierten Schreibgates

Der Validierungsrunner testet beide trainierten
NormalizedDelta-Archive mit `--gate-bias-shift=-2`.
Der Wert ist ein einzelner vorab gewählter Eingriff
in den Logit des Schreibgates. Er senkt für dieselben
Merkmale die Schreibstärke an allen Positionen,
einschließlich der Zielwörter. Adressprojektionen,
Retentionsparameter, Ausgabemischung und Checkpoints
bleiben für den Vergleich identisch. Gate-Messwerte,
Matrixnormen und korrekte Abrufwechsel zeigen gemeinsam,
ob die Dämpfung der Fülltoken-Writes beim gegebenen
Profil des trainierten Gates ausreicht.

Die Bias-Absenkung bei der Auswertung senkt die mittlere
Gate-Öffnung pro Füllposition bei 242 Fülltokens von
0,287 auf 0,072 bei Seed 37 und von 0,199 auf 0,046 bei
Seed 91. Am Zielwort sinken die Öffnungen von 0,761 auf
0,342 beziehungsweise von 0,904 auf 0,590. Beide Seeds
bleiben bei null von sechs korrekten Wechseln an der
langen Distanz. Die Dämpfung verringert also die
Fülltoken-Writes, zugleich aber auch den Zielwort-Write.
Diese Kontrolle prüft die gemeinsame Absenkung des
Gates und liefert keinen Nachweis für eine unabhängig
wirkende Unterdrückung der Fülltoken-Writes.
[Seed 37](medium-paired-needle-gate-shift-seed37.tsv) ·
[Seed 91](medium-paired-needle-gate-shift-seed91.tsv)

## Gemischtes Training mit geschützten Schreibpositionen

Der Modus `--mixed-writes --long-filler 242 --validation-only`
vergleicht zwei trainierbare NormalizedDelta-Gates. Der
Kontrollarm schreibt während des gesamten Trainings an
allen Positionen. Im neuen Arm erhält jeweils ein Paar
mit 0 und 242 Fülltokens die bekannte Zielwortposition
als Schreibmaske. Im nächsten Paar sind alle
Schreibpositionen freigegeben. Damit bekommt bei 128
Updates jede Fülllänge 32 maskierte und 32 unmaskierte
Updates. Die Auswertung beider Archive verwendet alle
Positionen und optional die Ablation ohne Speicher.
Die Trainingsmaske ändert weder Eingabesequenzen noch
Zielbudget.

Für additive Writes zeigt Lean außerdem eine Schranke für
einzelne Matrixeinträge. Bei anfänglich höchstens `B` im
Betrag bleibt diese Schranke unter beliebig vielen
Schreibvorgängen erhalten, wenn jeder ungewichtete
Schreibbeitrag höchstens `(1 - retention) * B` beträgt.
Vorausgesetzt sind eine nichtnegative Retention und
Gates zwischen 0 und 1. Bei Retention 0,995 entspricht
der Faktor vor dem maximalen Schreibbeitrag daher 200.
Das Resultat gilt für reelle Matrixeinträge und hängt
von einer Schranke auf die eingehenden Beiträge ab.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/243d20a/Token/Memory/DeltaRead.lean)

## Additive Schreibregel nach 128 Updates

Beide Varianten trainierten auf 138.240 Eingabe-
und 1.024 Zieltokens. Auf PG514 erzielten beide bei
242 Fülltokens null von sechs korrekten Abrufwechseln.
Der additive Arm erzielte auch bei 0 und 32
Fülltokens keinen korrekten Wechsel. NormalizedDelta
erreichte bei null Fülltokens zwei Wechsel.

Die mittlere additive Matrixnorm bei der langen
Distanz fiel vom frühen Wert 178,186 auf 3,303.
NormalizedDelta lag beim 128-Update-Checkpoint bei
11,017. Das additive Gate erreicht am Zielwort eine
mittlere Öffnung von 0,00342 und pro Füllposition
0,00212. Das hohe frühe Normwachstum setzte sich somit
nicht fort. Am Ende dämpft das Gate allerdings auch
die Zielwort-Writes stark. Die Zusatzdiagnose reproduziert
die ursprünglichen Abrufwerte bytegleich.
[Abruf](medium-paired-needle-write-rule-long-seed37.tsv) ·
[Ablationsdifferenzen](medium-paired-needle-write-rule-long-residual-seed37.tsv) ·
[Matrixnormen](medium-paired-needle-write-rule-long-state-seed37.tsv)

Die Kontrolle `--empty-memory` setzt für das archivierte
Readout alle Schreibstärken auf null. Die Beimischung
bleibt bei 0,5. Damit bleibt auch der Faktor 0,5 vor
dem Backbone-Signal erhalten. Die reguläre Ablation
verwendet dagegen das Backbone-Signal mit Faktor 1.
Der Vergleich von aktivem und leerem Speicher bei
gleicher Mischung prüft den eigentlichen Speicherbeitrag
an den gleichen Zielwörtern. Die Validierung prüft
für alle Prompts, dass die Matrixnorm bei der
Leer-Kontrolle null bleibt.

Die Leer-Kontrolle bestätigt für jeden der beiden
Checkpoints null Matrixnorm bei allen 36 Prompts.
Nach 242 Fülltokens ergeben sich folgende mittlere
Verluste der zwölf korrekten Zielwörter.

| Schreibregel | Backbone allein | Leerer Speicher bei gleicher Mischung | Aktiver Speicher |
| --- | ---: | ---: | ---: |
| NormalizedDelta | 12,323 | 9,118 | 9,138 |
| Additiv | 10,895 | 8,654 | 8,777 |

Der Verlust ist beim leeren Speicher geringfügig
niedriger als beim aktiven. Der Vorteil gegenüber
dem Backbone allein tritt damit bereits bei
abgeschwächtem Backbone-Signal auf. Bei gleicher
Mischung ergibt die Differenz zwischen aktivem und
leerem Speicher weiterhin für beide Varianten null
korrekte Wechsel nach 242 Fülltokens. Künftige
Kalibrierungen können diese Kontrolle mit
`--empty-memory` automatisch mitführen.
[Zielwortverluste](medium-paired-needle-empty-memory-losses-seed37.tsv) ·
[Ablationsdifferenzen](medium-paired-needle-empty-memory-residual-seed37.tsv)

Der Kalibrierungsrunner schreibt nach einem erfolgreichen
Fit pro Arm eine Ergebnisdatei mit Laufzeit und Prüfsummen
für Archiv und Trainingslog. Mit `--reuse-training-from`
kann ein neuer Lauf fertige Arme übernehmen. Dazu müssen
Binary, Startcheckpoint, Trainingsbücher in derselben
Reihenfolge, Updatezahl und Fülllängen übereinstimmen.
Arme ohne gültig abgeschlossene Ergebnisdatei werden neu
trainiert. Auswertungen und ergänzende Kontrollen laufen
im neuen Ausgabeordner. Die ursprünglichen Dateien bleiben dort,
wo sie erzeugt wurden.

Die Ende-zu-Ende-Prüfung verwendete den Medium-Checkpoint
von Seed 37 und je ein Update für beide positionsmaskierten
Wortpools. Der zweite Lauf verwendete beide aufgezeichneten
Trainingsarme erneut. Die Tabellen der Abrufwechsel und
Zielwortverluste waren bytegleich. Die Budgetdatei weist
für beide übernommenen Arme je acht Ziele und 112 Eingaben
aus und markiert sie als wiederverwendet.

## Direkte Abfrage des gespeicherten Schlüssels

Die Kontrolle `--single-write --aligned-query` erlaubt
weiterhin nur den Schreibvorgang am Zielwort. Für die
letzte Abfrage verwendet sie den Schlüssel dieses
Schreibvorgangs direkt. Das Backbone verarbeitet
denselben Prompt. Trainierte Gewichte, Ausgabemischung,
Schreibgate und Speicherwert bleiben dieselben wie
bei `--single-write` mit gelernter Abfrage. Dieser
Versuch verwendet die bekannte Zielwortposition
und prüft, ob die gelernte Abfrageadresse einen
Teil des Fehlers erklärt. Die Auswertung läuft auf
dem Validierungsbuch für beide Trainingsseeds.

Für einen leeren Speicher und genau einen Write mit
Einheitsschlüssel beweist Lean, dass die Abfrage den
mit dem Gate gewichteten Wert mal der Schlüssel-Abfrage-
Überlappung zurückgibt. Die direkte Abfrage mit dem
geschriebenen Schlüssel entfernt diesen Faktor.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/bb0fba3/Token/Memory/DeltaRead.lean)

Bei Seed 37 erreicht die gelernte Abfrage mit
vorgegebener Schreibposition nach 242 Fülltokens
drei von sechs korrekten Wechseln. Die direkte
Schlüsselabfrage erreicht einen von sechs. Im
regulären Versuch mit allen Schreibpositionen waren
es null. In diesem Seed verbessert die vorgegebene
Schreibposition den Abruf, während die direkte
Schlüsselabfrage allein keinen zusätzlichen Vorteil
liefert. Die Replikation prüft den zweiten Seed.
[Seed 37](medium-paired-needle-aligned-query-seed37.tsv)

Seed 91 zeigt die umgekehrte Rangfolge. Bei
vorgegebener Schreibposition erzielt die gelernte
Abfrage null von sechs korrekten Wechseln und die
direkte Schlüsselabfrage einen von sechs. Seed 37
erzielt drei beziehungsweise einen Wechsel. Diese
Werte bleiben innerhalb jedes Laufs bei 0, 32 und
242 Fülltokens gleich. Die direkte Schlüsselabfrage
ergibt damit je einen Wechsel in beiden Seeds. Die
gelernte Abfrage variiert zwischen den Seeds.
Das Experiment identifiziert eine Wechselwirkung
zwischen Schreibposition und Abfrage. Eine einzige
Fehlerursache lässt sich daraus nicht ableiten.
[Seed 91](medium-paired-needle-aligned-query-seed91.tsv)

Der Kalibrierungsrunner führt beide Ein-Schreib-Kontrollen
für trainierte Gate-Arme mit `--query-controls` aus. Die
Tabellen vergleichen dann an denselben Prompts alle
Schreibpositionen, einen Write mit gelernter Abfrage und
einen Write mit direkter Schlüsselabfrage. Zusammen mit
`--empty-memory` bietet der Lauf außerdem die Ablation
bei gleicher Ausgabemischung.

Der gemischt trainierte Arm von Seed 37 verarbeitete
64 maskierte und 64 unmaskierte Updates. Das
Eingabe- und Zielbudget war in beiden Armen gleich.
Bei 242 Fülltokens ergab die Validierung auf PG514:

| Auswertung | Korrekte Wechsel | Verlust der korrekten Zielwörter (Nats) |
| --- | ---: | ---: |
| Training mit allen Schreibpositionen | 0 von 6 | 9,138 |
| Gemischtes Training, alle Schreibpositionen | 0 von 6 | 8,669 |
| Gemischtes Training, leerer Speicher | 0 von 6 | 8,517 |
| Gemischtes Training, einzelner Write und gelernte Abfrage | 1 von 6 | 8,859 |
| Gemischtes Training, einzelner Write und direkte Schlüsselabfrage | 1 von 6 | 9,056 |

Das gemischte Training erhöhte bei freigegebenen
Schreibpositionen die mittlere Gate-Öffnung am
Zielwort von 0,761 auf 0,995, an Füllpositionen
von 0,287 auf 0,366. Die mittlere Matrixnorm stieg
von 11,017 auf 19,881. Bei gleicher Mischung lag
der Zielwortverlust mit leerem Speicher unter dem
mit aktivem Speicher. Das gemischte Training
überträgt in diesem Seed den Abruf mit geschützter
Schreibposition nicht auf freie Schreibpositionen.
[Abruf](medium-paired-needle-mixed-writes-seed37.tsv) ·
[Zielwortverluste](medium-paired-needle-mixed-writes-losses-seed37.tsv)

## Abgeschlossener XL-Pilot mit Seed 17

Der Audit prüft den Abschluss bei Update 1.024,
das gemeinsame Budget von 524.288 Zieltokens
und die drei exportierten Modell- und Trainingsarchive.

| Messwert | NERVA | SwiGLU-Referenz |
| --- | ---: | ---: |
| Reine Trainingszeit (s) | 30.403,966 | 2.443,224 |
| Zieltokens pro Sekunde | 17,244 | 214,589 |
| Validierungsverlust | 6,464851 | 6,284846 |
| Testverlust PG55 | 6,392391 | 6,140085 |
| Testverlust PG16 | 6,370757 | 6,163966 |

Die Referenz erreicht beim gleichen Zielbudget rund
den 12,44-fachen Trainingsdurchsatz und den niedrigeren
Verlust auf beiden Testbüchern. Die Timer erfassen
die Trainingsarbeit der ausgeführten Pfade. Auswertung,
Checkpoint-Ausgabe und der Einfluss nebenläufiger
Prozesse gehen nicht als eigene Messwerte in den
Vergleich ein. Die später geprüften Änderungen an der
Replay-Aufzeichnung waren in diesem Lauf noch nicht
aktiv. Die Laufdaten liegen unter
`modern-reference-100m-cuda-sbp44bi8/paired-1024-seed17`.
[Zeitintervalle beider Seeds](xl-paired-training-intervals.tsv)

## Funktionstest für begrenztes Kontextgedächtnis

Der Kalibrierungslauf mit `--window-memory --ablate-mask --validation-only`
vergleicht normalisierte Delta-Updates mit trainierbarem Schreibgate gegen
dichte Attention über Backbone-Zustände in einem begrenzten Fenster.
Beide Varianten verwenden dieselben Trainingspaare und Zielpositionen.
Fenstergröße, Speicherbedarf und Rechenaufwand unterscheiden sich vom
Delta-Speicher. Die Auswertung vergleicht vertauschte Präfixe bei
identischem jüngstem Kontext und prüft je Variante zusätzlich den
Backbone ohne den Speicher-Readout. Dieser Lauf untersucht den Abruf auf
Validierungsdaten.

Für eine Backbone-Featurebreite `d` verwendet der Delta-Readout eine
Matrix mit `d × ceil(d / 64)` FP32-Werten. Seine Zustandsgröße
wächst bei fester Featurebreite unabhängig von der Sequenzlänge.
Der Attention-Readout belegt bei gefülltem Fenster `2 × W × d`
FP32-Werte für Schlüssel und Werte. Bei `W = 256` sind das
`2.048 × d` Byte gegenüber `4 × d × ceil(d / 64)` Byte für
die Delta-Matrix. Diese Größen beschreiben die gespeicherten
Nutzdaten eines einzelnen Kontextzustands. Modellparameter,
Backbone-Zustand, Metadaten, temporäre Kopien und Trainingspuffer
liegen außerhalb dieser Rechnung. Der tatsächliche Spitzenbedarf
muss gemessen werden.

Neu gestartete Läufe protokollieren die Dauer jeder Auswertung
in `evaluation-time.tsv`. Die Zeit umfasst Modellladen, Vorbereitung,
Vorhersagen und Berichtserzeugung. Für isolierte Inferenzlatenz bleibt
eine Messung innerhalb des Modellpfads erforderlich.

## Technische XL-Skalierung mit wiederverwendetem Gradientenpuffer

Zwei Messpaare starten bei Seed 37 und Update 768. Je Variante
läuft ein Update mit 512 Zieltokens und Replay-Segmentlänge 12.

| Paar | Trainingszeit Basis / Puffer (s) | Replay-Backward Basis / Puffer (s) |
| --- | ---: | ---: |
| 1 | 15,407 / 15,307 | 5,729 / 5,506 |
| 2 | 15,435 / 14,810 | 5,422 / 5,364 |

Der Verlust war in beiden Paaren identisch. Modell- und
Trainingsarchive stimmten bytegenau überein. Das Host-RSS lag
bei rund 6,35 GB. Die Messung erfasst eine Änderung am temporären
Puffer pro Replay-Segment. Aussagen zum Durchsatz vollständiger
Trainingsläufe oder zur Sprachqualität bleiben offen.
[Messbericht mit Prüfsummen](xl-replay-gradient-scratch.json)

Die Variante mit einem Puffer pro Sequenzfenster (`114b8b3`)
wurde in zwei weiteren Messpaaren gegen dieselbe Basis geprüft.

| Paar | Trainingszeit Basis / Fensterpuffer (s) | Replay-Backward Basis / Fensterpuffer (s) |
| --- | ---: | ---: |
| 1 | 15,834 / 15,790 | 5,829 / 5,512 |
| 2 | 15,529 / 15,839 | 5,483 / 5,463 |

Verlust und Archive waren wiederum identisch. Der Replay-Backward war
in beiden Paaren kürzer. Die gesamte Trainingszeit sank im ersten
Paar und stieg im zweiten. Die beiden Einzelschrittmessungen belegen
somit keinen reproduzierbaren Vorteil für die gesamte Update-Zeit.
[Messbericht mit Prüfsummen](xl-replay-gradient-scratch-window.json)

## Direkter Vergleich von Delta-Gedächtnis und Fenster-Attention

Beide Varianten starteten beim Medium-Checkpoint nach Update 4.096
mit Seed 37. Die Kalibrierung verwendete PG11, PG12 und PG76,
128 Updates mit insgesamt 1.024 Zieltokens und 138.240 Eingabetokens
pro Variante. PG514 diente ausschließlich der Validierung.
Ein Paar zählt als erfolgreich, wenn beide vertauschten Präfixe
das jeweils zugehörige Zielwort bevorzugen.

| Variante | 0 Fülltokens | 32 Fülltokens | 242 Fülltokens | Kalibrierungsdauer (s) |
| --- | ---: | ---: | ---: | ---: |
| Delta mit trainierbarem Schreibgate | 2/6 | 0/6 | 0/6 | 339,242 |
| Fenster-Attention | 0/6 | 0/6 | 0/6 | 143,440 |
| Jeweiliger Backbone ohne Readout | 0/6 | 0/6 | 0/6 | — |

Bei 242 Fülltokens bewegten beide Readouts die mittlere
Präferenzmarge nur geringfügig (Delta +0,00036, Attention +0,00156
Nats). Die Attention-Kalibrierung dauerte in diesem Lauf weniger
lang. Das Training umfasst unterschiedliche Readout-Berechnungen
und der Vergleich verwendet einen Seed und ein Validierungsbuch.
Die Daten liefern bei 32 und 242 Fülltokens keinen Nachweis für
zuverlässigen Abruf. Ein kontrollierter Test mit festgelegten
Schreibpositionen und eindeutig adressierten Schlüsseln kann prüfen,
ob der Engpass bei Adressierung oder beim Lesen des Zustands liegt.

[Abruf](medium-window-memory-seed37-comparison.tsv) ·
[Ablation](medium-window-memory-seed37-memory-residual.tsv) ·
[Trainingsbudget](medium-window-memory-seed37-training-budget.tsv) ·
[Zielwortverluste](medium-window-memory-seed37-target-losses.tsv)

Am selben Delta-Checkpoint wurde anschließend die Schreibposition
vorgegeben. Auf dem Validierungsbuch waren es bei 0, 32 und 242
Fülltokens jeweils 3 von 6 korrekt gewechselte Präferenzen mit
gelernter Abfrage. Mit direkter Abfrage über den geschriebenen
Schlüssel waren es jeweils 1 von 6. Bei freigegebenen
Schreibpositionen waren es bei 242 Fülltokens 0 von 6.
Damit hat der Readout in diesem Versuch Zugriff auf einen Teil der
Information, solange Fülltokens vom Schreiben ausgeschlossen sind.
Retentionsupdates erfolgen nur beim Schreiben. Die Maske
entfernt daher sowohl neue Beiträge als auch spätere
Retentionsschritte. Für die Gegenprobe hält
`paired_snapshot_generation.py --retention 1` die Schreibpositionen
und Gate-Parameter fest und deaktiviert die explizite Dämpfung
der Matrix bei Schreibupdates. Normalisierte Delta-Korrekturen
bleiben aktiv und können weiterhin gespeicherte Inhalte verändern. Die vorgegebene Position ist
Versuchsinformation und kein Nachweis selbstständiger Schreibselektion.
[Schreib- und Abfragekontrollen](medium-window-memory-seed37-write-controls.tsv)

Bei 242 Fülltokens betrug die mittlere Gate-Öffnung am Zielwort
0,761 und pro Fülltoken 0,287. Die mittlere Matrixnorm stieg
gegenüber der Variante ohne Fülltext von 9,237 auf 11,017.
Die Gate-Werte zeigen eine Bevorzugung der Zielposition bei
fortgesetztem Schreiben an Füllpositionen. Die größere Norm
belegt keinen Erhalt der abrufrelevanten Information. Der Runner
erstellt beide Zusammenfassungen jetzt automatisch, wenn die
Auswertung die entsprechenden Diagnosedaten enthält.
[Gate-Öffnung](medium-window-memory-seed37-gate-summary.tsv) ·
[Matrixnorm](medium-window-memory-seed37-state-summary.tsv)

Die Retentions-Gegenprobe auf demselben Seed-37-Checkpoint
und Validierungsbuch ließ die korrekt gewechselten Paare bei
2/6, 0/6 und 0/6 (0, 32 und 242 Fülltokens). Bei 242
Fülltokens stieg die mittlere Marge von 0,00036 auf 0,00050 Nats.
Damit beseitigt das Abschalten der expliziten Dämpfung in dieser
Konfiguration den Abrufverlust nicht. Die Delta-Korrekturen bei
späteren Schreibvorgängen bleiben eine mögliche Ursache.
Für einen Einheitsschlüssel zeigt Lean, dass die Abfrage mit
demselben Schlüssel bei Retention 1 nach einem normierten
Delta-Update den Wert `(1 - g) × alter Abruf + g × neuer Wert`
liefert. Bei vollständig geöffnetem Gate ergibt sich der
neue Wert. Der Satz gilt für den einzelnen ausgerichteten
Schreibvorgang über reellen Zahlen. Im Sprachmodell wurden
die hierfür nötigen Schlüsselüberlappungen in dieser
Gegenprobe nicht gemessen.
[Retentions-Gegenprobe](medium-window-memory-seed37-retention.tsv) ·
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/2a92972)

Mit `--additive-writes --retention 1` wurde am selben
Checkpoint nur für die Diagnose die normalisierte Delta-Regel
durch additive Updates ersetzt. Beide Varianten liefen mit
Retention 1 und denselben Gate-Öffnungen. Bei 242 Fülltokens
stieg die mittlere Marge von 0,00050 auf 0,09481 Nats.
Die Zahl korrekt gewechselter Paare blieb bei 32 und 242
Fülltokens bei 0/6 und ohne Fülltext bei 2/6. Der Test
ändert zugleich die Korrektur des vorhandenen Inhalts und die
Normierung neuer Beiträge. Er belegt daher einen Einfluss der
Schreibregel auf die Marge. Der Nutzen separat trainierter
additiver Modelle lässt sich daraus nicht ableiten.
[Vergleich der Schreibregeln](medium-window-memory-seed37-write-rule.tsv)

## Replikation der trainierten Schreibregeln mit Seed 91

Beide Varianten starteten beim Medium-Checkpoint nach Update 4.096.
Trainings- und Bewertungsbücher stimmen per Prüfsumme mit Seed 37
überein. Je Variante wurden 128 Updates mit 138.240 Eingabetokens
und 1.024 Zieltokens ausgeführt. Beide Readouts und beide Ablationen
lösten bei 0, 32 und 242 Fülltokens jeweils 0 von 6 Abrufpaaren
auf PG514. Damit wiederholt sich der fehlende Abruf bei 242
Fülltokens in beiden Seeds.

| Messwert bei 242 Fülltokens | NormalizedDelta | Additiv |
| --- | ---: | ---: |
| Mittlere Präferenzmarge (Nats) | +0,005191 | 0,000000 |
| Mittlere Öffnung am Zielwort | 0,904113 | 0,000000 |
| Mittlere Öffnung pro Fülltoken | 0,199305 | 0,001381 |
| Mittlere Matrixnorm | 10,220 | 28,987 |

Das additive Gate lässt in Seed 91 am Zielwort keine Öffnung
in der protokollierten Genauigkeit erkennen. Die höhere Matrixnorm
geht mit keinem Zielwortsignal in der Präferenzmarge einher.
Die Kalibrierung dauerte 342,0 Sekunden für Delta und 333,8 Sekunden
für additive Updates. Diese Zeiten stammen aus einem einzelnen Lauf
pro Variante, während der XL-Pilot parallel lief.

[Abruf](medium-write-rule-seed91-comparison.tsv) ·
[Ablation](medium-write-rule-seed91-memory-residual.tsv) ·
[Trainingsbudget](medium-write-rule-seed91-training-budget.tsv) ·
[Auswertungszeiten](medium-write-rule-seed91-evaluation-time.tsv) ·
[Delta-Gate](medium-write-rule-seed91-diverse-gate-summary.tsv) ·
[Additives Gate](medium-write-rule-seed91-additive-gate-summary.tsv) ·
[Delta-Matrixnorm](medium-write-rule-seed91-diverse-state-summary.tsv) ·
[Additive Matrixnorm](medium-write-rule-seed91-additive-state-summary.tsv)

Die Schreib- und Abfragekontrollen auf dem Delta-Checkpoint
mit Seed 91 ergaben bei 242 Fülltokens folgende Werte.

| Kontrolle | Seed 37 | Seed 91 |
| --- | ---: | ---: |
| Freie Schreibpositionen und gelernte Abfrage | 0/6 | 0/6 |
| Geschützte Schreibposition und gelernte Abfrage | 3/6 | 0/6 |
| Geschützte Schreibposition und direkter Schlüssel | 1/6 | 1/6 |

Bei Seed 91 stieg die mittlere Präferenzmarge zwischen
geschütztem Schreiben mit gelernter Abfrage und direktem
Schlüssel von −0,03091 auf +0,16118 Nats. Bei Seed 37
sank sie von +0,11123 auf +0,08797 Nats. Der Vorteil der
geschützten Schreibposition mit gelernter Abfrage trat
nur in Seed 37 auf. Die Abfrage ist damit neben dem
Schreiben ein messbarer Engpass. Die direkte Schlüsselabfrage
dient der Diagnose und erhält den Schlüssel aus der bekannten
Schreibposition.
[Schreib- und Abfragekontrollen für Seed 91](medium-write-rule-seed91-write-controls.tsv)

## Abgeschlossener XL-Pilot mit Seed 37

Der zweite Pilot bei rund 100 Millionen Parametern hat Update
1.024 mit 524.288 Zieltokens pro Architektur abgeschlossen.
Der Abschlussaudit bestätigt das gemeinsame Budget und alle drei
Modell- und Trainingsarchive.

| Messwert | NERVA | SwiGLU-Referenz |
| --- | ---: | ---: |
| Reine Trainingszeit (s) | 26.893,422 | 2.143,373 |
| Zieltokens pro Sekunde | 19,495 | 244,608 |
| Validierungsverlust | 6,469683 | 6,303859 |
| Testverlust PG55 | 6,404130 | 6,161948 |
| Testverlust PG16 | 6,389687 | 6,151241 |

Die Referenz erreicht rund den 12,55-fachen Trainingsdurchsatz.
Der geringere Testverlust auf beiden Büchern wiederholt den
Befund aus Seed 17. Dieser Vergleich gilt für das gleiche
Zieltokenbudget und die ausgeführten Trainingspfade.
Die Timer schließen Auswertungen und Exporte aus. Die Messung
lief teilweise neben anderen Experimenten.
[Zeitintervalle beider Seeds](xl-paired-training-intervals.tsv)

## Replay-Puffer über vier Updates am finalen XL-Checkpoint

Zwei Messpaare starteten vom exportierten Trainingscheckpoint
mit Seed 37 und Update 1.024. Jedes Binary verarbeitete je Paar
vier Updates mit 512 Zieltokens, Replay-Segmentlänge 12 und
PG11-Fenstern an den Tokenpositionen 400 und 710. Die
Reihenfolge der Binaries wurde zwischen den Paaren gewechselt.

| Paar | Trainingszeit Basis / Fensterpuffer (s) | Replay-Backward Basis / Fensterpuffer (s) |
| --- | ---: | ---: |
| 1 | 64,123 / 61,361 | 22,068 / 21,269 |
| 2 | 60,481 / 59,905 | 21,087 / 21,072 |

Alle vier Einzelverluste und beide finalen Archive
stimmten pro Paar überein. Die gesamte Trainingszeit
lag mit dem Fensterpuffer um 4,3 % beziehungsweise 1,0 %
niedriger. Die Host-RSS-Spitze blieb bei rund 6,35 GB.
Bei den vorangegangenen Einzelschrittmessungen war der
Laufzeitvorteil uneinheitlich. Die kurze Messserie weist
die Gleichwertigkeit für diese Updates nach. Der
Durchsatzeffekt über einen vollständigen Lauf bleibt offen.
[Messbericht mit Prüfsummen](xl-terminal-window-gradient-scratch.json)

## Rückwärtsrechnung für reine Amplitudenkanten

Framework-Commit `6989b34` überspringt bei Soft- und Sparse-Routing
die Kanalprüfung pro Kante, sobald die Kantentabelle keine Gate-Kanäle
enthält und die Ableitungen pro Quellneuron vorliegen. Die Schleife
prüft weiterhin das aufgezeichnete Gate und erhält die Summationsfolge.
Beide Builds verwendeten denselben lokalen Stand der Struktur-API.
Der Vergleich startete vom finalen XL-Checkpoint mit Seed 37 und
verarbeitete je Variante zwei Updates mit je 512 Zieltokens.

| Paar | Trainingszeit Basis / Änderung (s) | Replay-Backward Basis / Änderung (s) |
| --- | ---: | ---: |
| 1 | 30,829 / 29,892 | 10,281 / 9,834 |
| 2 | 29,825 / 29,693 | 9,852 / 9,824 |

Die Einzelverluste und beide finalen Archive stimmten pro Paar
überein. Das zweite Paar zeigt einen kleinen Zeitunterschied.
Die Messung erfasst zwei Updates pro Variante.
[Messbericht mit Prüfsummen](xl-amplitude-transport.json)

## Rückwärtsrechnung mit statischem Routing

Für statisches Routing ohne Gate-Kanäle verwendet
Framework-Commit `23c1090` die aufgezeichneten Gates direkt
für den Gradiententransport. Die Gate-Ableitung ist in diesem
Fall null. Zwei Messpaare auf dem statisch beschnittenen
Medium-Checkpoint mit Seed 37 nutzten je vier Updates
mit 512 Zieltokens. Die Build-Arbeitskopien teilten
denselben lokalen Stand der Struktur-API.

| Paar | Trainingszeit Basis / Änderung (s) | Replay-Backward Basis / Änderung (s) |
| --- | ---: | ---: |
| 1 | 1,612 / 1,657 | 0,26156 / 0,26259 |
| 2 | 1,424 / 1,355 | 0,26147 / 0,26205 |

Verluste und Checkpoints waren innerhalb beider Paare identisch.
Die Zeit der Rückwärtsphase blieb annähernd gleich.
Die Stichprobe zeigt keinen reproduzierbaren Laufzeitgewinn.
[Messbericht mit Prüfsummen](medium-static-backward.json)

## Gewichtsgradienten bei festen Routing-Parametern

Framework-Commit `ff9e408` iteriert direkt über die Kanten und
deren Gewichtsgradienten, wenn die Routing-Parameter feststehen
und die Kantentabelle keine Gate-Kanäle enthält. Die
aufgezeichneten Gates bleiben maßgeblich. Jeder Durchlauf
startete vom finalen XL-Checkpoint mit Seed 37 und verarbeitete
zwei Updates mit je 512 Zieltokens. Die Builds teilten den
lokalen Stand der Struktur-API.

| Paar | Trainingszeit Basis / Änderung (s) | Replay-Backward Basis / Änderung (s) |
| --- | ---: | ---: |
| 1 | 29,430 / 26,916 | 9,699 / 9,033 |
| 2 | 29,377 / 28,377 | 9,640 / 9,026 |

Die Einzelverluste und beide finalen Archive waren
in jedem Paar identisch. Der Replay-Backward war im
ersten Paar 6,9 % und im zweiten Paar 6,4 % kürzer.
Die gesamte Trainingszeit sank in dieser Stichprobe
um 8,5 % beziehungsweise 3,4 %.
[Messbericht mit Prüfsummen](xl-fixed-routing-gradients.json)

## Gemeinsame Adressprojektion für Lesen und Schreiben

`paired_needle_calibration.py --shared-address --ablate-mask
--validation-only --long-filler 242` vergleicht zwei trainierbare
Adressprojektionen mit einer gemeinsamen trainierbaren Projektion
für Schlüssel und Abfragen. Beide Varianten verwenden dieselbe
Blockmittelwert-Initialisierung, dieselbe Adresslernraten-Einstellung,
normalisierte Delta-Updates und ein trainierbares Schreibgate.
Die gemeinsame Projektion spart eine der beiden Adressmatrizen.
Die Größe des temporären Gedächtniszustands bleibt gleich.
Das Experiment prüft, ob die gemeinsame Projektion die Abfrage
nach Fülltext zuverlässiger macht. Die Eingaben an den
Schreib- und Abfragepositionen können sich weiterhin unterscheiden.

## Gemessene Überlappung der Schreibschlüssel

Die Abrufdiagnose erfasst für jeden ausgewerteten Prompt
`Σ gᵢ × <k_Ziel, kᵢ>²` über alle Fülltokens, wobei
`gᵢ` die Stärke des jeweiligen Schreibvorgangs ist.
Beim Delta-Checkpoint mit Seed 91 liegt die Summe über
je zwölf Prompts im Mittel bei 4,181 für 32 Fülltokens
und bei 28,918 für 242 Fülltokens. Damit schreiben
Füllpositionen in Richtungen mit messbarer Überlappung
zum Zielwortschlüssel. Die Summe misst weder den erhaltenen
Zielwert noch die Abfrageüberlappung und belegt keinen
kausalen Anteil am Abrufverlust. Die protokollierten
Zielwortverluste stimmten mit der früheren Auswertung überein.

Die Auswertung prüft den vollständigen Messsatz pro Prompt und
schreibt Minimum, Mittelwert und Maximum nach Fülllänge in
`write-key-overlap-summary.tsv`.
[Schlüsselüberlappung für Seed 91](medium-write-rule-seed91-key-overlap.tsv)

Für einen einzelnen gemeinsamen Delta-Schreibvorgang bei Retention 1
gilt im reellen Modell eine exakte Beziehung. Sind Schreibschlüssel
`k` und Abfrage `q` normiert und liegt der anfängliche Unterschied
der beiden Gedächtniszustände entlang von `q`, bleibt der Anteil
`1 - g × <k,q>²` des Abrufunterschieds erhalten. Der Schreibvorgang
kann den Zustandsunterschied drehen. Die Summe der gemessenen
quadratischen Überlappungen über einen ganzen Fülltext lässt sich
deshalb nicht direkt in einen Abrufverlust umrechnen.
[Lean-Beweis für einen Schritt](https://github.com/SirGator/NERVA_Math/commit/7defb8a)

## Abruf mit gemeinsamer Adressprojektion bei Seed 91

Beide Varianten trainierten 128 Updates mit je insgesamt
138.240 Eingabetokens und 1.024 Zieltokens. Auf PG514 löste
die gemeinsame Projektion ohne Fülltext 1 von 6 Abrufpaaren.
Die getrennten Projektionen lösten dort 0 von 6. Bei 32
und 242 Fülltokens lösten beide Varianten jeweils 0 von 6.
Auch ohne Gedächtnis-Readout blieben alle Paarwerte bei 0.
Die Parameterersparnis ging in diesem Versuch mit keinem
messbaren Abrufvorteil über längere Abstände einher.

Nach dem Abbruch des übergeordneten Runners beendete der
Trainingsprozess Update 128 und exportierte das Archiv.
Die beiden fehlenden Validierungen wurden mit diesem Archiv
und dem bereits gesicherten Binary nachgeholt.
[Vergleichstabelle](medium-shared-address-seed91.tsv)

Am selben Checkpoint mit gemeinsamer Adressprojektion löste die
geschützte Schreibposition bei 242 Fülltokens 1 von 6 Paaren.
Die zusätzliche Abfrage mit dem gespeicherten Schlüssel erhöhte
den Wert auf 2 von 6. Bei freien Schreibpositionen waren es
0 von 6. Die mittlere Präferenzmarge lag bei −0,00019, +0,15692
und +0,20895 Nats für freie, geschützte und zusätzlich direkt
adressierte Abrufe. Die beiden Kontrollen verwenden die aus dem
Versuchsaufbau bekannte Schreibposition. Der Lauf umfasst einen
Checkpoint und ein Validierungsbuch.
[Kontrollmessungen](medium-shared-address-seed91-controls.tsv)

Die gemeinsame Projektion erreichte bei 242 Fülltokens eine
mittlere gate-gewichtete Überlappungssumme von 44,85 gegenüber
28,92 bei getrennten Projektionen. Gleichzeitig stieg die
mittlere Gate-Öffnung pro Fülltoken von 0,199 auf 0,415.
Teilt man die Überlappungssumme durch die gesamte Gate-Masse
der Fülltokens, ergibt sich eine gewichtete mittlere
quadratische Überlappung von 0,447 mit gemeinsamer und 0,600
mit getrennter Projektion. Die höhere Überlappungssumme geht
somit mit mehr Schreibaktivität einher, obwohl die gewichtete
Überlappung pro Einheit Schreibstärke geringer ausfällt.
Die Messung verwendet jeweils zwölf Prompts auf PG514.
[Schlüsselüberlappung](medium-shared-address-seed91-overlap.tsv) ·
[Gate-Öffnungen](medium-shared-address-seed91-gates.tsv)

Am selben Checkpoint senkten Gate-Bias-Verschiebungen von −1 und −2
die mittlere Gate-Öffnung bei 242 Fülltokens von 0,415 auf 0,274
und 0,162. Am Zielwort sank sie von 0,956 auf 0,893 und 0,773.
Alle drei Einstellungen lösten 0 von 6 Abrufpaaren. Eine globale
Absenkung der Schreibstärke reichte in diesem Versuch also nicht aus.
Die Verschiebung wirkt auch auf den Zielwort-Write und isoliert
deshalb die Wirkung der Fülltextschreibvorgänge nicht.
[Bias-Kontrollen](medium-shared-address-seed91-bias.tsv)

Die Kontrolle `--mask-filler` sperrt Schreibvorgänge nach
Position ausschließlich im Fülltext. Die Backbone-Eingabe und
die übrigen Schreibpositionen bleiben erhalten. Am gemeinsamen
Seed-91-Checkpoint stieg die Zahl gelöster Paare bei 32 und
242 Fülltokens jeweils von 0 auf 1 von 6. Bei 242 Fülltokens
stieg die mittlere Marge von −0,00019 auf +0,13054 Nats.
Ohne Fülltext blieben alle einzelnen Zielwortverluste exakt
gleich. Die Kontrolle nutzt die bekannte Füllspanne und
entfernt sowohl Delta-Korrekturen als auch Retentionsschritte
an diesen Positionen.
[Positionsmasken-Kontrolle](medium-shared-address-seed91-mask-filler.tsv)

Bei getrennten Adressprojektionen erhöhte dieselbe Fülltextmaske
den Abruf bei 242 Fülltokens in Seed 37 von 0 auf 2 von 6 Paaren.
In Seed 91 blieb er bei 0 von 6. Die mittlere Präferenzmarge
stieg in Seed 37 von +0,00036 auf +0,19385 Nats und sank in Seed 91
von +0,00519 auf −0,01975 Nats. Ohne Fülltext stimmten die
einzelnen Zielwortverluste beider Varianten in beiden Seeds exakt
überein. Das Blockieren späterer Fülltextschreibvorgänge kann
den Abruf verbessern. Ob die vorhandene Abfrage das erhaltene
Signal nutzt, hängt in diesen Messungen vom Checkpoint ab.
[Replikation mit getrennten Projektionen](medium-separate-address-mask-filler.tsv)

Bei Retention 1 löste der Seed-37-Checkpoint mit getrennten
Adressprojektionen bei 242 Fülltokens 0 von 6 Paaren mit
freien Schreibpositionen und 2 von 6 mit Fülltextmaske.
Die mittlere Präferenzmarge stieg von +0,00050 auf +0,19605 Nats.
Ohne Fülltext waren alle einzelnen Zielwortverluste exakt gleich.
Die explizite Dämpfung ist in beiden Armen abgeschaltet. Der
Unterschied zeigt damit einen Einfluss der Delta-Schreibupdates
im Fülltext auf den Abruf in diesem Versuch. Die Kontrolle
verwendet die bekannte Füllspanne auf PG514.
[Schreibmaske bei Retention 1](medium-seed37-unit-retention-mask-filler.tsv)

## Gemischtes Training mit maskierten Fülltextschreibvorgängen

`--mixed-filler --long-filler 242 --validation-only` vergleicht
das reguläre Delta-Training mit einem Arm, der in jeder zweiten
Charge mit langem Fülltext die Schreibvorgänge ausschließlich
im Fülltext unterdrückt. Beide Arme sehen dieselben Sequenzen
und dieselben Zielpositionen. Bei 128 Updates werden 32 Chargen
maskiert. Die Auswertung verwendet freie Schreibpositionen.
Damit prüft der Lauf, ob das teilweise geschützte Training
den späteren Abruf ohne Positionsinformation verbessert.

Mit `--filler-control` ergänzt der Runner für unterstützte
assoziative Readouts eine Validierung mit maskierten Fülltext-Writes.
Beide Auswertungen verwenden dasselbe Modellarchiv. Der Laufplan
in `inputs.json` führt die Kontrolle separat auf.

Der Seed-37-Lauf mit gemischter Fülltextmaske ist abgeschlossen.
Beide Arme verarbeiteten je 138.240 Eingabe- und 1.024 Zieltokens
in 128 Updates. Das Protokoll bestätigt 32 maskierte Chargen.
Mit freien Schreibpositionen lösten beide Arme bei 32 und 242
Fülltokens jeweils 0 von 6 Paaren. Ohne Fülltext löste die
gemischte Variante 1 von 6 und die Kontrollvariante 2 von 6.
Mit zusätzlicher Fülltextmaske bei der Validierung löste die
gemischte Variante bei 242 Fülltokens 1 von 6 Paaren
(Marge +0,11470 Nats gegenüber −0,00069 ohne Maske).
Der Vorteil der Maske zur Auswertungszeit übertrug sich in
diesem Versuch nicht auf freie Schreibpositionen.
[Abrufvergleich](medium-mixed-filler-seed37.tsv) ·
[Fülltextmaske bei der Auswertung](medium-mixed-filler-seed37-masked.tsv)

## XL-Validierung unter einer gemeinsamen Obergrenze für die Trainingszeit

Der erste gespeicherte NERVA-Messpunkt bei Update 256
benötigte in beiden Seeds mehr reine Trainingszeit als die
SwiGLU-Referenz bis zu ihrem finalen Checkpoint bei Update 1.024.

| Seed | NERVA bei Update 256 (s) | SwiGLU bei Update 1.024 (s) | Validierungsverlust NERVA / SwiGLU |
| --- | ---: | ---: | ---: |
| 17 | 8.954,408 | 2.443,223 | 7,091272 / 6,284846 |
| 37 | 7.694,193 | 2.143,372 | 7,095418 / 6,303859 |

Setzt man die Trainingszeit des ersten NERVA-Messpunkts als
Obergrenze an, liegt der bereits verfügbare SwiGLU-Checkpoint
in beiden Seeds deutlich innerhalb dieses Budgets und hat den
niedrigeren Validierungsverlust. Er verwendet 524.288 Zieltokens
gegenüber 131.072 bei NERVA. Der Vergleich nutzt gemessene
Trainingszeit der jeweiligen Implementierungen. Für einen
Vergleich bei gleicher gemessener Dauer wären zusätzliche
Checkpoints oder gesonderte Läufe erforderlich.
[Zeitintervalle beider Seeds](xl-paired-training-intervals.tsv)

## Kumulierter Replay-Vergleich am finalen XL-Checkpoint

Zwei archivierte Binaries wurden direkt verglichen. Die Basis
stammt aus dem Versuch vor der verkürzten Replay-Aufzeichnung.
Der neuere Build enthält zusätzlich die später vermessenen
Änderungen an Gate-Puffern und Gewichtsgradienten. Beide
verarbeiteten je Messpaar dieselben vier Updates mit je 512
Zieltokens, Replay-Segmentlänge 12 und PG11-Offsets 400 und 710
ab Seed 37, Update 1.024.

| Paar | Trainingszeit Basis (s) | Neuerer Build (s) | Zeitersparnis |
| --- | ---: | ---: | ---: |
| 1 | 67,394 | 58,514 | 13,2 % |
| 2 | 66,309 | 57,016 | 14,0 % |

In beiden Paaren stimmten die vier Verluste und die finalen
Modell- und Trainingsarchive überein. Das Host-Spitzen-RSS lag
jeweils bei rund 6,35 GB. Die Messung erfasst den gemeinsamen
Effekt der Builds auf diese vier Updates. Sie ermittelt weder
Einzelbeiträge noch den Gewinn eines vollständigen Pilotlaufs.
[Messbericht mit Prüfsummen](xl-combined-replay-final.json)

## XL-Batchgröße bei gleichem Tokenbudget

Am finalen Seed-37-Checkpoint wurden vier Updates mit je zwei
Fenstern gegen zwei Updates mit je vier Fenstern verglichen.
Beide Varianten verarbeiteten 2.048 Zieltokens aus PG11 mit
Replay-Segmentlänge 12. Pro Viererbatch wurden die Offsets 400
und 710 jeweils zweimal verwendet. Das Binary entsprach dem
Kandidaten aus dem Vergleich der Gewichtsgradienten bei festen
Routing-Parametern.

| Paar | Trainingszeit zwei / vier Fenster (s) | Optimizer-Zeit zwei / vier Fenster (s) |
| --- | ---: | ---: |
| 1 | 58,452 / 50,207 | 15,233 / 7,660 |
| 2 | 57,337 / 49,764 | 13,856 / 7,183 |

Bei vier Fenstern sank die Trainingszeit in den beiden Paaren
um 14,1 % und 13,2 %. Das Host-Spitzen-RSS lag weiterhin bei
rund 6,35 GB. Die unterschiedliche Zahl der Optimizer-Schritte
verändert den Trainingsverlauf. Der Durchsatzvergleich mit
verschiedenen Fenstern pro Update wird separat gemessen.
[Messbericht](xl-repeated-window-batching.json)

Der Folgeversuch verwendete acht verschiedene, nicht überlappende
PG11-Fenster in identischer Reihenfolge. Derselbe Build verarbeitete
sie ab dem finalen Seed-37-Checkpoint in vier Zweier- oder zwei
Viererbatches. Pro Lauf wurden 2.048 Zieltokens gezählt.

| Paar | Trainingszeit zwei / vier Fenster (s) | Optimizer-Zeit zwei / vier Fenster (s) |
| --- | ---: | ---: |
| 1 | 57,735 / 51,874 | 13,621 / 7,808 |
| 2 | 59,704 / 51,511 | 15,245 / 7,875 |

Die Trainingszeit sank um 10,2 % und 13,7 %. Der
Host-Spitzenspeicher lag weiterhin bei rund 6,35 GB.
Die Messung bestätigt den Durchsatzvorteil auf diesen
unterschiedlichen Fenstern. Validierungsqualität bei
unterschiedlichen Batchgrößen wurde hier nicht gemessen.
[Messbericht mit Prüfsummen](xl-distinct-window-batching.json)

Die vier exportierten Modelle wurden anschließend mit ihrer
archivierten Routing-Konfiguration auf den ersten 512
Zielübergängen von PG514 bei Kontextlänge 256 ausgewertet.
Beide Zweierbatch-Arme erreichten einen Verlust von 6,593375444,
beide Viererbatch-Arme 6,592073679. Die Differenz von 0,00130
Nats gilt für diesen Ausschnitt nach 2.048 Trainingstokens.
Die zwei Zeitmesspaare reproduzierten für jede Batchgröße
dasselbe Archiv und bilden keine unabhängigen Modell-Seeds.
[Validierungsausschnitt](xl-distinct-window-validation.tsv)

Der Replay-Runner automatisiert diesen Aufbau mit
`--window-batches 2 4`. Die gemeinsame Offset-Liste muss
durch beide Batchgrößen teilbar sein. Der Runner leitet
die Update-Zahl je Arm ab, protokolliert das gemeinsame
Tokenbudget und prüft die vollständige Verarbeitung.
In diesem Durchsatzmodus ist Archivgleichheit kein
Erfolgskriterium.

Mit `--validation PFAD --validation-targets 4096` wertet
derselbe Runner die exportierten Archive nach allen
Zeitmessungen aus. Der Bericht hält die Prüfsumme des
Validierungsdokuments und den Verlust je Messarm fest.
Der Kontext entspricht der im Profil gewählten Fensterlänge.

## Ressourcensamples während der XL-Viererbatch-Fortsetzung

Zwölf Prozessabfragen im Abstand von zehn Sekunden während
der frühen Viererbatch-Updates zeigten jeweils 714 MiB
GPU-Prozessspeicher. Das Host-RSS lag in der Stichprobe zwischen
4.270.868 und 6.201.372 KiB. Der GPU-Wert stammt aus der
Prozessansicht von `nvidia-smi`. Die Stichprobe erfasst weder
kurzzeitige Spitzen zwischen Abfragen noch einen direkten
Vergleich mit der ungesampelten Zweierbatch-Ausführung.
[Ressourcensamples](xl-batch-4-resource-samples.tsv)

## XL-Fortsetzung über 16.384 Zieltokens pro Batchgröße

Beide Varianten starteten beim finalen Seed-37-Checkpoint
und verarbeiteten dieselben 64 unterschiedlichen PG11-Fenster
in derselben Reihenfolge mit Replay-Segmentlänge 12.

| Messwert | Zwei Fenster pro Update | Vier Fenster pro Update |
| --- | ---: | ---: |
| Updates | 32 | 16 |
| Trainingszeit (s) | 464,476 | 390,517 |
| Optimizer-Zeit (s) | 113,576 | 51,262 |
| Zieltokens pro Sekunde | 35,27 | 41,96 |
| Validierungsverlust PG514 | 6,49765 | 6,43552 |

Viererbatching senkte die gemessene Trainingszeit um 15,9 %.
Der Validierungsverlust auf 4.096 Zielübergängen lag um
0,06213 Nats niedriger. Die Messung umfasst einen Startcheckpoint
und je einen sequenziell ausgeführten Lauf pro Batchgröße.
Die Zahl der Optimizer-Schritte unterscheidet sich.
[Messbericht mit Eingabe- und Archivprüfsummen](xl-batch-continuation.json)
