# NERVA Token – Skalierungsplan bis zu einer Milliarde Parameter

Beide Forschungspfade nutzen dieselbe NERVA-Runtime.

- **Funktionale Forschung** untersucht Gedächtnis, Lernfähigkeit,
  Adressierung, neuronale Dynamik und Informationsverarbeitung.
  Eine neue Fähigkeit wird zuerst in kleinen Modellen mit
  kontrollierten Aufgaben, Ablationen und mehreren Seeds nachgewiesen.
- **Technische Skalierungsforschung** überträgt vorhandene Mechanismen
  auf größere Modelle. Sie misst CUDA-Ausführung, Parallelisierung,
  Routing-Kosten, Trainingsdurchsatz und Spitzenbelegung von RAM
  und VRAM. Die 100-Mio.-Stufe dient derzeit primär diesem Nachweis.
  Qualitätsvergleiche bleiben Teil der Funktionsbewertung.

| Größenordnung | Forschungszweck |
| --- | --- |
| 100–1.000 Neuronen | Grundlegende Mechanismen nachweisen |
| 100.000 Parameter | Zusammenspiel der Mechanismen prüfen |
| 1 Mio. Parameter | Funktionale Architektur entwickeln |
| 5–20 Mio. Parameter | Übertragbarkeit und Qualität untersuchen |
| 100 Mio. Parameter | Technische Skalierbarkeit messen |
| Ab 1 Mrd. Parameter | Großskalige Leistungsfähigkeit untersuchen |

Die mathematische Arbeit untersucht Speicher- und Rechenkomplexität,
Gradientenstabilität, neuronale Stabilität sowie Parameterabhängigkeiten
bei wachsender Netzgröße. Formale Schranken werden mit ihren Annahmen
dokumentiert. Gemessener Durchsatz, Speicherbedarf und Modellqualität
werden als empirische Ergebnisse ausgewiesen.
[Architekturforschung und Versuche](architecture-research.md)

## Modellfamilie und Zielbudgets

| Modell | Parameter | Pilottraining | Pretraining |
| --- | ---: | ---: | ---: |
| Micro | 100.000 | 0,2 Mio. | 2 Mio. |
| Small | 1 Mio. | 2 Mio. | 20 Mio. |
| Medium | 5 Mio. | 10 Mio. | 100 Mio. |
| Large | 20 Mio. | 40 Mio. | 400 Mio. |
| XL | 100 Mio. | 200 Mio. | 2 Mrd. |
| XXL | 500 Mio. | 1 Mrd. | 10 Mrd. |
| Ultra | 1 Mrd. | 2 Mrd. | 20 Mrd. |
| Ultra 7B | 7 Mrd. | 14 Mrd. | 140 Mrd. |

Die Budgets zählen verarbeitete Trainingsziele. Wiederholte Daten
zählen zum Rechenbudget. Die Menge eindeutiger Daten, die Zahl der
Wiederholungen, Quellen, Lizenzen und Datensplit-Fingerabdrücke
werden separat erfasst. Der Plan verwendet als Startwerte zwei
Zielübergänge pro Parameter im Pilot und zwanzig im Pretraining.
Die passende Relation für NERVA ist eine empirische Frage. Micro
folgt derselben Relation als Funktionsprüfung. Der 100-Mio.-Entwurf
hat einen technischen CUDA-Funktionstest mit Wiederaufnahme bestanden.
Der gepaarte 100-Mio.-Qualitätslauf ist kürzer als das hier geplante
XL-Pilotbudget. Für 500 Mio. und darüber gelten Planungsgrößen.
[Technischer XL-Stand und gepaarte Referenz](benchmarks/scale-training.md#cuda-ausgabekopf-beim-100-mio-checkpoint)

Der Datenpfad wächst vom Buchkorpus zu vielfältigeren, rechtlich
nutzbaren Quellen. Jede Stufe protokolliert die Datenversion und
prüft Überschneidungen zwischen Trainings-, Validierungs- und
Testdaten. NERVA und die Referenz verwenden für gepaarte Vergleiche
denselben Tokenizer, dieselben Splits und Zielübergänge.

Der derzeitige XL-Vergleich kodiert 26 Trainingsbücher mit BPE 4.096
zu 5.710.856 Korpustokens. Das erste gepaarte Ziel von 1.024 Updates
umfasst 524.288 Zielübergänge je Arm. Auf dem heutigen Korpus
entsprächen 200 Mio. Pilotziele rechnerisch rund 35 Korpusdurchläufen,
selbst bei lückenloser Nutzung. Die Datenmenge ist deshalb eine
eigene Skalierungsachse neben Modellgröße und Durchsatz.
[Korpus und Laufprotokoll](benchmarks/scale-training.md#lernratenwahl-und-trainingsstart-bei-100-mio)

## Entwicklung und Freigabe

| Stufe | Arbeit | Freigabenachweis für die nächste Stufe |
| --- | --- | --- |
| 1–5 Mio. | Trainierbare neuronale Zeitkonstanten, synaptisches Gedächtnis, dynamisches Routing und adaptive Rechentiefe einzeln ablatieren | Reproduzierbarer Nutzen erfolgreicher Mechanismen auf getrennten Daten und mehreren Seeds |
| 20 Mio. | Erfolgreiche Mechanismen kombinieren und gegen moderne Decoder-only-Transformer prüfen | Numerisch stabiles Training und konkurrenzfähige Qualität bei dokumentierten Parameter-, Daten- und Rechenbudgets |
| 100 Mio. | GPU-Auslastung, Durchsatz, Speicherbedarf und Wiederaufnahme messen. Kontext und Sprachqualität separat vergleichen | Belastbarer Durchsatz inklusive Auswertung und Checkpoints sowie gemessene Host- und GPU-Speicherspitzen für das geplante 500-Mio.-Pilotbudget |
| 500 Mio. | Einen Pilot mit größerem Korpus, effizientem GPU-Training und verblindeter Bewertung freier Generierung durchführen | Verständliche Textgenerierung und positive Skalierung über mehrere Budgets und Seeds |
| 1 Mrd. | Basismodell vortrainieren, erst danach Instruction-Tuning und standardisierte Benchmarks | Wirtschaftlichkeit und Qualitätsgewinn weiterer Skalierung anhand reproduzierbarer Vergleiche |
| 3–7 Mrd. | Externe Rechenleistung und Vergleich mit etablierten Open-Weight-Modellen einplanen | Fortsetzung abhängig von gemessenen Kosten und Nutzen |

Die Freigabe betrifft größere produktive Trainingsbudgets. Begrenzte
Funktions- und Ressourcenproben liefern die dafür nötigen Messwerte.
Der Funktionsnachweis verwendet Validierungs- und Testverlust,
Generalisierung, freie Sprachqualität und effektiven Kontext.
Die technische Freigabe verwendet Durchsatz, Latenz, Spitzenbelegung
und numerische Übereinstimmung. Ein technischer XL-Pilot kann bei
offenen Qualitätsfragen weiterlaufen. Großes Pretraining setzt
voraus, dass die zu übertragenden Mechanismen ihren Nutzen in
kleineren Modellen gezeigt haben.

## Rechenpfad und lokales Ressourcenbudget

Der Ryzen 9 7900X mit rund 62 GB Host-RAM und die RTX 3060 mit
12 GiB VRAM bilden den lokalen Messstand. Das XL-Update mit 512
Zielübergängen und CUDA-Ausgabekopf dauerte 40,379 Sekunden, rund
12,68 Ziele pro Sekunde. Eine lineare Umrechnung dieses einzelnen
Durchsatzes ergibt rund 1.826 Tage für zwei Milliarden Ziele.
Das Szenario mit 10.000 Zielen pro Sekunde ergibt 2,31 Tage bei
zwei Milliarden und 23,15 Tage bei zwanzig Milliarden Zielen.
Die Rechenbeispiele verwenden durchgehendes Training. Für die
Freigabe zählen nachhaltig gemessene Raten und Spitzenbelegungen
einschließlich Auswertung, Checkpoints und Datenzufuhr.
[XL-Update mit CUDA-Ausgabekopf](benchmarks/scale-training.md#cuda-ausgabekopf-beim-100-mio-checkpoint)

Bei Medium und Large entfällt im geprüften Segment-Replay je eine
zusätzliche Vorhersageprojektion für alle 512 Zielübergänge. Die
gepaarten Trainingsarchive sind bytegleich. Die gemessenen
Laufzeitunterschiede fallen auf der parallel genutzten GPU klein
aus. Die Laufzeitreferenz von 40,379 Sekunden für XL stammt aus
dem früheren Versuch und bleibt die Eingabe zur Budgetrechnung.
[Messung der eingesparten Replay-Projektionen](benchmarks/scale-training.md#wiederverwendete-ausgabegradienten-beim-segment-replay)

Die verbleibende Rückwärtsprojektion bündelt Zeilen je Replay-Segment.
Dadurch sinkt die Zahl ihrer CUDA-Starts im Medium- und Large-Vergleich
von 512 auf 44 pro Update. Die Projektion behält einen einzigen
Gewichtsgradientenpuffer. Die Archive stimmen mit dem bisherigen Pfad
überein. Die Fortschrittsmessung für XL erfolgt separat.
[CUDA-Bündelung bei gleicher Trainingsarbeit](benchmarks/scale-training.md#geb%C3%BCndelte-cuda-r%C3%BCckw%C3%A4rtsprojektion-im-segment-replay)

Die optionale Bündelung des ersten CUDA-Vorwärtsdurchlaufs
erreichte beim XL-Kurztest rund 19,6 Ziele pro Sekunde.
Der Einzelpfad erreichte im selben Versuch 18,0. Beide
Varianten erzeugten bytegleiche Archive. Die nächste
Skalierungsfreigabe erfordert einen längeren Durchsatztest
mit gemessenem VRAM und Auswertungs- und Checkpointkosten.
[Gepaarter XL-Kurztest und Medium-/Large-Kontrollen](benchmarks/scale-training.md#geb%C3%BCndelter-cuda-ausgabekopf-beim-ersten-replay-durchlauf)

Beim kontinuierlichen Backward verwendet das Framework die
Puffer für den Kantentransport und den direkten Zustandsgradienten
über die internen Schritte hinweg wieder. Bei `R` Zustandszeilen und
`K` Schritten sinkt das insgesamt für diese temporären Vektoren
neu angeforderte Speichervolumen von O(RK) auf O(R) pro Backward-Aufruf.
Die Kantenzahl und das Speichervolumen der weiterhin aufbewahrten
Eingabegradienten ändern sich dadurch nicht. Der technische XL-Vergleich
misst Laufzeit und prüft die resultierenden Checkpoints am selben
Ausgangspunkt. Er setzt keinen neuen Nachweis zur Kontextfähigkeit voraus.

| Priorität | Arbeit und Messkriterium |
| --- | --- |
| Sehr hoch | Vorwärts- und Rückwärtsrechnung, Routing, Zustände und Optimierer schrittweise GPU-resident halten. Transfers, Synchronisationen und Host-RAM instrumentieren. |
| Sehr hoch | Parallele Sequenzbatches für gleiche Zieltokenbudgets ausmessen. Nutzdurchsatz, Belegung und Speicher pro aktivem Band berichten. |
| Sehr hoch | Gemischte Präzision mit expliziter Akkumulationspräzision prüfen. Verluste, Gradienten und Stabilität gegen FP32 messen. |
| Hoch | Kernel-Fusion, kompakte Graphspeicherung und segmentweise Neuberechnung entlang gemessener Engpässe weiterentwickeln. |
| Hoch | Bei Sparse Routing ausgeführte Kantenoperationen, Auswahlkosten und reale Laufzeit messen. |
| Später | Multi-GPU und verteiltes Training mit skalierbaren Daten- und Checkpointpfaden prüfen. |

Eine Milliarde Gewichte entspricht 4 GB in FP32, 2 GB in FP16,
1 GB als INT8-Nutzlast oder 0,5 GB dicht gepackt als INT4-Nutzlast.
Skalen und Quantisierungsmetadaten kommen gegebenenfalls hinzu.
FP32-AdamW mit jeweils einer Kopie von Gewichten, Gradienten und
beiden Momenten braucht allein 16 GB für eine Milliarde Parameter.
Das überschreitet 12 GiB schon vor Graphmetadaten, neuronalen
Zuständen, Aktivierungen und temporären Puffern. Eine lokale
Milliardenprobe benötigt daher einen anderen Speicherpfad wie
Offload oder anders repräsentierte Optimizer-Zustände. Für 500 Mio.
Parameter belegt dieselbe Rechnung 8 GB. Die tatsächliche Eignung
entscheidet die gemessene Spitzenbelegung.

```sh
cargo run --offline --locked --example scale_budget -- family 12 512 40.379 10000
cargo run --offline --locked --example scale_budget -- graph 99998768 48258 1158192 2 256 2 12 1
```

Der erste Aufruf rechnet die Modellfamilie mit beobachtetem und
angenommenem Durchsatz durch. Der zweite verwendet die XL-Topologie.
Das vollständige Tape zählt zwei FP32-Felder pro
Kante und Schritt für Gate und Signalabgabe. Bei zwei
256-Token-Tapes sind das 9.487.908.864 Bytes. Ein
12-Token-Replay-Segment benötigt mit beiden Feldern
222.372.864 Bytes. Die aktuelle kontinuierliche
Replay-Aufzeichnung behält nur die Gates und kommt in
diesem Segment auf 111.186.432 Bytes für Kantenfelder.
Der Rechner weist bei einem vorgegebenen Kantenbudget
beide Segmentgrenzen aus. Restlicher Tape-Inhalt, Graph
und temporäre Puffer fließen separat in die Messungen ein.
[XL-Messung mit verkürzter Replay-Aufzeichnung](benchmarks/scale-training.md#kontinuierliches-xl-replay-ohne-aufgezeichnete-signalabgaben)

## Mathematische und empirische Skalierung

Die zu messende Antwortgröße ist der Vorhersageverlust
`ℓ = f(N, S, D, T, C, M)` mit Neuronen `N`, Synapsen `S`, interner
Tiefe `D`, Trainingszielen `T`, Kontextlänge `C` und neuronalen oder
synaptischen Zuständen `M`. Vokabular, Daten und Readout werden je
Versuchsreihe kontrolliert oder als zusätzliche Variablen ausgewiesen.
Lean sichert die algebraischen Kanten- und Speicherzählungen und
die Stabilitätsbedingungen der zugrunde liegenden Übergänge ab.
Empirische Skalierungsfits benötigen mehrere Budgets, Seeds und
gehaltene Daten. Das Ziel ist eine belastbare Schätzung der günstigen
Modellgrößen und Mechanismenkombinationen.
[Formalisierte FP32- und Replay-Budgets](https://github.com/SirGator/NERVA_Math/commit/3ce4ee3)

| Eigenschaft | Kurzfristig | Langfristig |
| --- | --- | --- |
| Parameter | 100 Mio. | 1–7 Mrd. |
| Effektiv genutzter Kontext | 1.024 Tokens | 131.072+ Tokens |
| Vokabular | 4.096–16.384 | 32.768–65.536 |
| Interne Rechentiefe | 1–8 Schritte | Adaptiv mit harter Grenze |
| Synaptisches Gedächtnis | Prototyp | Integriert |
| Netzwerkstruktur | Überwiegend statisch | Während des Trainings optimierbar |

Effektiver Kontext wird über kontrollierte Präfixtausche und korrekte
freie Ausgaben gemessen. Die angegebenen Größen sind Entwicklungsziele.

Für geplante Replay-Segmente kann `scale_budget graph`
ein separates Budget für die zwei dichten FP32-Kantenfelder
auswerten. `--edge-fields-budget=BYTES` gibt die größte
Segmentlänge innerhalb des angegebenen Kontexts aus.
Bei einer Million Kanten, zwei internen Schritten und
einem gleichzeitig gehaltenen Tape beanspruchen diese
Felder 16.000.000 Bytes je Position. Ein Budget von
400.000.000 Bytes fasst somit 25 Positionen.

```sh
cargo run --example scale_budget -- graph \
  100000000 10000 1000000 2 256 2 24 1 --edge-fields-budget=400000000
```

Der Wert begrenzt nur diese beiden Kantenfelder. Für
weitere Tape-Daten, Replay-Checkpoints, Modellparameter,
Optimizer und temporäre Puffer braucht es zusätzliche
Budgets und Prozessmessungen.
