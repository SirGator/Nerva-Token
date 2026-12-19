# NERVA Token

Ein kleines, trainierbares autoregressives Sprachmodell auf Basis des
bestehenden NERVA-Frameworks. Es ist ein Forschungsprototyp: er zeigt, dass die
iterative, zyklische Ausführung des Frameworks ein Sprachmodell trägt, und
misst, was dabei herauskommt. Er ist kein fertiges Sprachmodell.

## Zieldefinition

Das Ziel ist ein vollwertiges, theoretisch skalierbares LLM mit alternativer
neuronaler Architektur — kein zweites NERVA Sensory mit Sprachausgabe. Festgelegt
ist, was das Modell ist; offen sind die neuronale Architektur und die
Trainingsmethode. Der Modellvertrag steht in
`NERVA_Math/Token/Foundations/Goal.lean`, die Grundvariablen `M(N, L, d, K, C, V)`
in `NERVA_Math/Token/Scaling/ModelSize.lean`.

| Eigenschaft | Festlegung | Stand im Prototyp |
| --- | --- | --- |
| Langzeitwissen | in den trainierten Parametern | erfüllt: Embedding, Head, Backbone-Gewichte |
| Kurzzeitgedächtnis | Token-Kontext | **offen**: der Prototyp trägt den Zustand über die Tokens einer Sequenz fort, statt ein Kontextfenster zu lesen |
| Kontextlänge | konfigurierbar | offen: die Sequenzlänge ist durch den Korpus gegeben |
| Neuronenanzahl | nach dem Pretraining fest | erfüllt: der Prototyp wächst nicht; der Phasen-Scheduler des Frameworks ist hier nicht verdrahtet |
| Netzwerkstruktur | nach der Konsolidierung fest | erfüllt: feste Topologie |
| Gewichte | während der Inferenz fest | erfüllt: `greedy` und `sample` trainieren nicht |
| Autonome Aktivität | keine | erfüllt: jede Sequenz startet mit zurückgesetztem Backbone |
| Kontinuierliches Lernen | nein | erfüllt |
| Generierung | autoregressiv | erfüllt |
| Neuronenwiederverwendung | ja | erfüllt: 4 interne Schritte pro Token |
| Interne Berechnung | garantiert begrenzt | erfüllt: `HaltingConfig::fixed(config.steps)` |
| Skalierbarkeit | grundlegende Anforderung | teilweise: Skalierungsleiter vorhanden, Skalierungsgesetz offen |

Die zentrale Forschungshypothese: Kann ein festes generatives Sprachmodell durch
die mehrfache Verwendung einzelner Neuronen, optimierte Synapsenstrukturen und
dynamisches Pretraining bei gleicher Modellqualität weniger Parameter und
Rechenressourcen benötigen als ein klassischer Transformer? Der Prototyp misst
bisher Kosten und Stabilität, keine Qualität — diese Frage ist offen.

## Lage und Abhängigkeit

```
Project NERVA/
├── NERVA/            Framework (Graph, Neuronen, iterative Runtime, Training)
├── NERVA_Math/       Mathematische Grundlagen (Lean)
└── Nerva_Tokens/     dieses Modell
```

`Cargo.toml` verweist auf das Framework im Nachbarordner:

```toml
[dependencies]
nerva = { path = "../NERVA", features = ["tensor", "training"] }
```

## Ausführen

```bash
cargo run --release -- 300                    # Training, danach greedy und Sampling
cargo run --release --example scaling         # Skalierungsleiter
cargo test
cargo clippy --all-targets
```

`cargo run --release` ist wichtig: der Debug-Build ist etwa zehnmal langsamer.

## Architektur

Ein Token durchläuft folgende Schritte:

1. Die Embedding-Zeile des Tokens treibt die Eingabeschicht in jedem internen
   Schritt als externe Amplitude an.
2. Das zyklische Backbone rechnet eine feste Anzahl Schritte und behält seinen
   Zustand, das nächste Token startet also auf den Membranpotenzialen des
   vorherigen.
3. Die Abweichung der Readout-Neuronen vom Ruhepotenzial wird zum Feature-Vektor
   eines linearen Heads, der das nächste Token vorhersagt.

Das Backbone besteht aus vier Schichten (Eingabe, zwei verborgene Schichten,
Readout) mit Vorwärts-, Seitwärts-, Rückwärts- und Selbstverbindungen sowie
Sprungverbindungen. Zusätzlich gibt es direkte Kanten von der Eingabe zum
Readout: die Sprungverbindungen des Schichtenkonstruktors überspannen nur zwei
Schichten, ohne die Residualkanten sähe der Readout das Embedding erst nach
zwei dämpfenden Hops. Der Head sieht zentrierte Features, weil der Readout
durch die erregenden Residualkanten einen tokenunabhängigen Offset trägt.

### Was aus dem Framework kommt

| Teil | Herkunft |
| --- | --- |
| Graph und Schichten | `nerva::framework::layered` |
| Auswahl der Zielneuronen | `nerva::framework::select_targets` |
| Neuronendynamik | `nerva::core` über `nerva::runtime::iterative` |
| Zustände, Gates, Abbruch | `nerva::runtime::iterative` |
| Gradienten | `nerva::training::StraightThroughBackward` |
| Optimierer | `nerva::training::AdamW` |

Im Modell liegt nur, was das Framework absichtlich nicht weiß: Tokenizer,
Embedding-Tabelle, linearer Head, Next-Token-Ziel und die Kalibrierung. Es gibt
keine zweite Neuronenphysik, keinen zweiten Optimierer und keine eigene
Auswahlregel für Verbindungen.

## Skalierung: Zielgrößen statt Handabstimmung

Amplituden hängen an der Modellgröße: mehr Verbindungen pro Neuron erhöhen den
eingehenden Antrieb, und ein größerer Antrieb treibt rekurrente Schleifen über
eine Verstärkung von eins. Statt jede Amplitude von Hand zu wählen, misst das
Modell sie beim Aufbau und skaliert die Parameter, bis sie Zielgrößen treffen.
Diese Ziele bleiben über alle Größen gleich und machen die Modelle vergleichbar.

| Größe | Bedeutung |
| --- | --- |
| `drive_target` | stärkster mittlerer Eingangsantrieb eines Neurons pro Schritt, in mV |
| `input_target` | größte Abweichung der Eingabeschicht, in mV |
| `calibrate_readout` | Readout-Skalierung folgt der gemessenen Feature-Amplitude |
| `connections_per_neuron` | ausgehende Verbindungen pro Quelle und Verbindungsart |
| `stability_factor` | wie weit die eingehende Gewichtssumme über den kalibrierten Wert wachsen darf |

Die Kalibrierung sucht beide Skalen mit einer Bisektion im Log-Raum, abwechselnd
für Embedding und Gewichte (`calibration_rounds`, `calibration_iterations`,
`calibration_tolerance`). Eine Fixpunkt-Iteration schwingt: nahe der
Stabilitätsgrenze multipliziert eine kleine Gewichtsänderung den Antrieb, im
Versuch lag der Sprung zwischen 0.002 und 36 mV. Die Linearität der gemeinsamen
Gewichtsskala ist in `NERVA_Math/Token/Scaling/LoopGain.lean` bewiesen.

`connections_per_neuron` begrenzt die Kantenzahl über das vorhandene `fan_out`
des Schichtenkonstruktors; die Residualkanten benutzen dieselbe Auswahlregel.

## Gemessener Stand

Korpus: drei deutsche Sätze, 19 Zeichen, 76 vorhergesagte Tokens pro Epoche.
Backbone der Referenz: 44 Neuronen, 1600 Kanten, 4 interne Schritte pro Token.

| Größe | Wert |
| --- | --- |
| Unigramm-Entropie | 2.5928 |
| Bigramm-Entropie | 1.1619 |
| Referenz, 1500 Epochen, Seed 7 | 1.4421 |
| Referenz, 300 Epochen (Demo, Trainings-Loss der letzten Epoche) | 1.8888 |
| Spikes während des Trainings | 0 |

Die Referenz lag vor der Kalibrierung bei 1.5831 mit handabgestimmten
Amplituden. Die Kalibrierung ist auf dieser einen Aufgabe also etwas besser,
und ihr eigentlicher Gewinn ist die Vergleichbarkeit über Größen.

Die Streuung über Seeds ist groß: 1.4421 (Seed 7), 2.1153 (Seed 11), 1.8561
(Seed 23). Mit eingefrorenem Backbone (`backbone_learning_rate = 1e-9`) liegt
Seed 7 bei 1.7882; das Backbone-Training hilft also, aber nicht bei jedem Seed
gleich. Größere Lernraten kippten in Spiking, mit trainierten Routing-Gates lag
der Loss bei 2.97 mit 1454 Spikes. Deshalb bleiben die Gates eingefroren
(`train_routing = false`).

Das Modell liegt weiterhin über der Bigramm-Referenz, und der generierte Text
kollabiert nach 300 Epochen auf wenige Zeichen.

## Skalierungsleiter

`cargo run --release --example scaling -- [neuronen,...] [epochen] [fan_out] [stability_factor]`
gibt Kosten, Kalibrierung, Spikes und Loss je Größe aus. 200 Epochen, Seed 7:

Dicht (`fan_out 0`):

| Neuronen | Kanten | Operationen/Token | Drive | Spikes | Loss |
| --- | --- | --- | --- | --- | --- |
| 44 | 1 600 | 6 400 | 0.0193 | 0 | 1.5411 |
| 100 | 9 104 | 36 416 | 0.0181 | 0 | 1.8138 |
| 250 | 60 104 | 240 416 | 0.0195 | 693 | 5.7861 |

Dünn besetzt (`fan_out 16`):

| Neuronen | Kanten | Operationen/Token | Drive | Spikes | Loss |
| --- | --- | --- | --- | --- | --- |
| 44 | 1 600 | 6 400 | 0.0193 | 0 | 1.5411 |
| 100 | 4 592 | 18 368 | 0.0210 | 0 | 1.6413 |
| 250 | 11 792 | 47 168 | 0.0183 | 0 | 1.7887 |
| 500 | 23 792 | 95 168 | 0.0187 | 0 | 2.4359 |
| 1000 | 47 792 | 191 168 | 0.0184 | 0 | 1.5651 |

Befunde:

- **Die Kalibrierung trägt.** Der gemessene Drive liegt über alle Größen
  zwischen 0.018 und 0.021 mV bei einem Ziel von 0.02 mV.
- **Dichte Kanten wachsen quadratisch, dünn besetzte linear.** Von 44 auf 250
  Neuronen wächst die Kantenzahl dicht um Faktor 38, dünn besetzt um Faktor 7.
- **Der Loss folgt der Größe nicht monoton.** Bei 76 Trainingstokens und 200
  Epochen ist der Loss vor allem Rauschen; ein Skalierungsgesetz für die
  Qualität gibt es noch nicht.
- **Dichte Graphen werden beim Training instabil.** Bei 250 Neuronen feuert das
  Netz trotz stabiler Kalibrierung (693 Spikes, Loss 5.79).

## Stabilität

Zwei gemessene Grenzen:

- **Antrieb.** In einer Messung bei 44 Neuronen blieb `drive_target` bis
  0.05 mV stabil, 0.1 mV kippte (43 767 Spikes). Der Default liegt bei 0.02 mV.
- **Gewichtsschranke.** `stability_factor` begrenzt die Summe der eingehenden
  Gewichte pro Neuron. Sie wirkt, aber der passende Faktor hängt von der Größe ab:

| Modell | Faktor 2.0 | Faktor 0.5 |
| --- | --- | --- |
| 44 Neuronen, dicht, 1500 Epochen | 1.4421 | 1.7542 |
| 250 Neuronen, dicht, 200 Epochen | 5.7861 (693 Spikes) | 2.0225 (0 Spikes) |
| 250 Neuronen, dünn, 200 Epochen | 1.7887 | 1.5917 |

Die Schranke, die bei 44 Neuronen am besten ist, ist bei 250 dichten Neuronen
zu locker. Eine größenunabhängige Regel fehlt noch; die naheliegende Größe ist
der gemessene Antrieb statt der Gewichtssumme.

## Dokumentierte Grenzen

- **Gradienten:** `StraightThroughBackward` nähert die Jacobi-Matrix der Zelle
  durch die Identität an. Die Gradienten der Kanten sind eine grobe Schätzung.
- **Routing:** die Gates sind eingefroren. Ein trainierbares Gate kann die
  Schleifenverstärkung über eins treiben.
- **Kalibrierung:** sie setzt den Startzustand, nicht den Endzustand. Das
  Training kann die Gewichte über die Stabilitätsgrenze treiben; die Schranke
  fängt das nur mit dem richtigen Faktor ab.
- **Sprachmodell:** Zeichenebene, keine Attention, keine Positionskodierung
  außer dem persistenten Zustand, keine längeren Kontexte.
- **Training:** Embedding und Head werden auf der Host-Seite trainiert, die
  Backbone-Gewichte über die Framework-Gradienten.
- **Effizienz:** es gibt keinen Nachweis, dass die zyklische Architektur bei
  gleicher Qualität weniger Parameter oder Rechenaufwand braucht. Die
  Skalierungsleiter misst bisher nur Kosten und Stabilität, keine Qualität.
- **Skalierungsgesetz:** Schwellen, Lernraten und Routingfaktoren werden noch
  von Hand gewählt. Bewiesen ist nur die Linearität der gemeinsamen
  Gewichtsskala und die Schranke eines Aggregats
  (`NERVA_Math/Token/Scaling/LoopGain.lean`).

## Nächste Schritte

1. Antriebsschranke statt Gewichtsschranke: den Drive während des Trainings
   messen und begrenzen.
2. Skalierungsregeln für Schwellen, Lernraten und Routingfaktoren ableiten und
   in Lean prüfen.
3. Exakte Ableitung der Neuronendynamik statt Straight-Through.
4. Bigramm-Referenz erreichen und übertreffen, erst dann über größere Korpora.
5. Vergleich Forward gegen Zyklisch bei gleicher Parameterzahl.
