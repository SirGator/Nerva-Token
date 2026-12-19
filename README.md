# NERVA Token

Ein kleines, trainierbares autoregressives Sprachmodell auf Basis des
bestehenden NERVA-Frameworks. Es ist ein Forschungsprototyp: er zeigt, dass die
iterative, zyklische Ausführung des Frameworks ein Sprachmodell trägt, und
misst, was dabei herauskommt. Er ist kein fertiges Sprachmodell.

## Lage und Abhängigkeit

```
Project NERVA/
├── NERVA/                 Framework (Graph, Neuronen, iterative Runtime, Training)
├── NERVA_Math/            Mathematische Grundlagen (Lean)
└── Nerva_Tokens/Token/    dieses Modell
```

`Cargo.toml` verweist auf das Framework im Nachbarordner:

```toml
[dependencies]
nerva = { path = "../../NERVA", features = ["tensor", "training"] }
```

## Ausführen

```bash
cargo run --release -- 300   # 300 Epochen Training, danach greedy und Sampling
cargo test                   # Unit- und Integrationstests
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
zwei dämpfenden Hops.

Der Head sieht zentrierte Features: der Readout trägt durch die erregenden
Residualkanten einen tokenunabhängigen Offset, die Zentrierung entfernt ihn.

### Was aus dem Framework kommt

| Teil | Herkunft |
| --- | --- |
| Graph und Schichten | `nerva::framework::layered` |
| Neuronendynamik | `nerva::core` über `nerva::runtime::iterative` |
| Zustände, Gates, Abbruch | `nerva::runtime::iterative` |
| Gradienten | `nerva::training::StraightThroughBackward` |
| Optimierer | `nerva::training::AdamW` |
| Tensor-Sicht auf die Kanten | `nerva::compute::tensor` |

Im Modell liegt nur, was das Framework absichtlich nicht weiß: Tokenizer,
Embedding-Tabelle, linearer Head und Next-Token-Ziel. Es gibt keine zweite
Neuronenphysik und keinen zweiten Optimierer; die Host-Parameter (Embedding,
Head, Bias) laufen durch denselben `AdamW` wie die Graphparameter.

## Gemessener Stand

Korpus: drei deutsche Sätze, 19 Zeichen, 76 vorhergesagte Tokens pro Epoche.
Backbone: 44 Neuronen, 1600 Kanten, 4 interne Schritte pro Token.

| Größe | Wert |
| --- | --- |
| Unigramm-Entropie | 2.5928 |
| Bigramm-Entropie | 1.1619 |
| Modell, 1500 Epochen, Seed 7 | 1.5831 |
| Modell, 300 Epochen (Demo, Trainings-Loss der letzten Epoche) | 1.6835 |
| Spikes während des Trainings | 0 |

Über drei Seeds (7, 11, 23) gemittelt:

| Backbone-Lernrate | Mittlerer Loss |
| --- | --- |
| `1e-9` (eingefroren) | 1.95 |
| `1e-4` (Default) | 1.84 |

Das Backbone-Training bringt also im Mittel nur einen kleinen Gewinn und ist
seed-abhängig. Größere Lernraten kippen: `1e-3` endete bei 83.6 mit 772 Spikes,
`3e-5` bei 2.21 mit 247 Spikes. Mit trainierten Routing-Gates (`train_routing =
true`) lag der Loss bei 2.97 mit 1454 Spikes.

Das Modell liegt damit deutlich über der Bigramm-Referenz. Der generierte Text
ist nach 300 Epochen noch unsauber und wiederholt Zeichen.

## Dokumentierte Grenzen

- **Gradienten:** `StraightThroughBackward` nähert die Jacobi-Matrix der
  Zelle durch die Identität an. Die Gradienten der Kanten sind damit eine grobe
  Schätzung, kein exakter Rückwärtspass durch die Neuronendynamik.
- **Routing:** die Gates sind eingefroren (`train_routing = false`). Ein
  trainierbares Gate kann die Schleifenverstärkung über eins treiben, dann
  feuert das Netz und ein zurückgesetztes Membranpotenzial entfernt das Signal,
  das der Gradient braucht.
- **Stabilität:** die Schleifenverstärkung muss unter eins bleiben. Mit
  `max_weight = 0.12` liefen die Ausgänge auf 35 mV und 92 bis 120 Spikes, mit
  `0.04` bleiben sie unter 2 mV ohne Spike.
- **`readout_scale`:** der Divisor zwischen Readout-Abweichung und Feature ist
  auf die aktuellen Amplituden abgestimmt. Ändert sich die Konnektivität oder
  `step_us`, muss er neu bestimmt werden.
- **Sprachmodell:** Zeichenebene, keine Attention, keine Positionskodierung
  außer dem persistenten Zustand, keine längeren Kontexte.
- **Training:** Embedding und Head werden auf der Host-Seite trainiert, die
  Backbone-Gewichte über die Framework-Gradienten.
- **Effizienz:** es gibt noch keinen Nachweis, dass die zyklische Architektur
  bei gleicher Qualität weniger Parameter oder Rechenaufwand braucht.

## Nächste Schritte

1. Exakte Ableitung der Neuronendynamik statt Straight-Through.
2. Bigramm-Referenz erreichen und übertreffen.
3. Routing stabil trainierbar machen (Gates an die Schleifenverstärkung koppeln).
4. Größerer Korpus, Token-Ebene statt Zeichen, dann Attention-Frage.
5. Vergleich Forward gegen Zyklisch bei gleicher Parameterzahl.
# Nerva-Token
