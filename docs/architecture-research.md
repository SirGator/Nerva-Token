# NERVA Token – Forschungsprogramm

Ziel ist ein autoregressives Sprachmodell, dessen neuronale und synaptische
Mechanismen einen reproduzierbaren Vorteil bei vergleichbarer Modellqualität
erzielen. Qualität umfasst freie Generierung, Generalisierung und
nachweisbare Nutzung früherer Information.

[H70 · Gedächtnis nach einer Unterbrechung der Aktivität](benchmarks/h70-matrix.md)
untersucht, welche Information bei freiem und geschütztem Schreiben
nach einem Reset des rekurrenten Graphen abrufbar bleibt.
[H70-B · Temporäre Kantenspuren](benchmarks/h70-edge.md) prüft
die Reaktivierung innerhalb des Graphen mit 128 Neuronen, getrennten
Löschkontrollen und fünf Retentionsvarianten.
[Intrinsische Schreibentscheidung](benchmarks/h70-intrinsic.md)
vergleicht eine lokale Schreibregel mit den H70-Kontrollen und misst
ihren Einfluss auf die Verluste eingefrorener Sprachmodelle.

Funktionsnachweise beginnen bei 100–1.000 Neuronen. Modelle um
100.000 Parameter prüfen das Zusammenspiel, Modelle um eine Million
Parameter die integrierte Architektur. Bei 5–20 Mio. Parametern prüfen
wir, ob erfolgreiche Mechanismen übertragbar sind und Sprachqualität
gewinnen. Der technische 100-Mio.-Pilot hat eigene Erfolgskriterien
für Durchsatz, Speicher und Wiederaufnahme.
[Modellgrößen und Freigaben](scaling-roadmap.md)

## P0 – Bestandsaufnahme

Dieser Stand bezieht sich auf die versionierten Quellen von NERVA
`00697b1`, Token `fcd1aed`, Math `0d6dd57` und dem Sensory-Bericht
`0d84c89`. Experimente haben eigene Quellstände und Manifeste.
Die [Framework-Bestandsaufnahme](https://github.com/SirGator/NERVA/blob/00697b1/docs/framework-2-inventory.md)
beschreibt die gemeinsame Graph- und Runtime-Architektur. Der
[Framework-Fortschritt](https://github.com/SirGator/NERVA/blob/00697b1/docs/framework-2-roadmap.md)
führt typisierte Mechanismen, deklarative Komposition und die ergänzten
Speicherfamilien weiter.

| Bereich | Implementierter Pfad | Offene Prüfung |
| --- | --- | --- |
| Autoregressives Modell | Zeichenvokabular mit optionalem BPE, Embedding, gemeinsamer kontinuierlicher Graph, wählbares Readout und Vokabularprojektion. `train_text` verwendet Cross-Entropy, AdamW für Graph- und Projektionsparameter, SGD für kontinuierliche Zellkoeffizienten sowie exakte segmentweise Neuberechnung im Skalierungsprogramm. | Zusammenhang und semantische Präfixnutzung bei trainierten Modellen gemeinsam messen. |
| Zellzustand | Schnelle Aktivität mit trainierbaren Zellkoeffizienten und optionalen neuronenspezifischen Memory- und Bias-Offsets. `SlowState` ergänzt einen Zustand je Neuron. Das gemeinsame BPTT leitet die drei globalen Slow-State-Koeffizienten ab. Der Mehrskalen-Readout kann eine Retention pro Skala trainieren. | Neuronen- oder gruppenspezifische langsame Zeitkonstanten und selektive Aufnahme im kontinuierlichen Backbone. |
| Synaptischer Zustand | Der gemeinsame Ereignispfad besitzt Kurzzeitplastizität und Lernspuren. Der iterative Token-Graph berechnet Kantenamplituden aus Gewichten, Routing und Zellaktivität. Der assoziative Readout besitzt einen eigenen Sitzungszustand mit additiver oder Delta-Aktualisierung und optionaler Schlüsselprojektion. | Kurzzeitiger Zustand als optionaler iterativer Übertragungsmechanismus. Pro Kante, pro Quell- oder Zielgruppe und faktorisiert bei vergleichbarem Speicherbudget prüfen. |
| Routing und Tiefe | Statische, Soft-, Sparse- und zielabhängige Gates, Eingangsbudgets und Halteregeln mit harter Schrittgrenze. Trainingsableitungen verwenden aufgezeichnete Pfade. | Übersprungene Aggregationen, Auswahlkosten und aktive Pfade zusammen messen. Trainierbares Halten gegen feste Tiefe und vernachlässigbare Qualitätseinbußen prüfen. |
| Struktur | Trainingsphasen, lokale Regeln, gradientenbasierte Relaisbildung, Pruning und stabile Synapsen-IDs. | Dynamische und statische Varianten bei gleichem Endbudget und dokumentiertem Gesamtaufwand. |
| Speicher und Kontext | Zellinterner Slow State, diagonale Skalen, Fenster-KV, assoziative Matrix und Delta-Schreiben für deklarative oder Token-spezifische Readouts. Tests decken unter anderem verzögertes Kopieren, mehrere Abfragen und wiederholtes Überschreiben ab. | Kontextwechsel, langfristige Referenzen und gezielt benötigte Information über längere Spannen auf getrennten Daten prüfen. |
| Ressourcen | CPU, CUDA, Sparse-Graph, Tensorpfade, Replay, getrennte Archive und INT8-Pfade. Das 20-Mio.-Archiv reproduzierte bitgleich ein beschleunigtes Training mit gemeinsam genutzten Routing-Ableitungen. | Rechen-, Zeit- und Speicherbudgets auch zwischen Architekturen angleichen. |
| Forschungsausführung | Mathematische Zulässigkeitsfilter, deklarative Architektursuche, Pareto-Kriterien und kontrollierte Ablationen existieren im Framework. | Vergleichsmanifeste für zusammengeführte Sprachmodellentscheidungen und gestufte Auswahl mit mehreren Seeds. |

Ein Token-Inferenzexport enthält trainierte Gewichte und Graphstruktur.
Generierung verwendet ein explizites Ausgabelimit und die obere Schrittgrenze
der Runtime. Aktivität, langsame Zustände und Readout-Speicher gehören der
Sitzung und lassen sich zurücksetzen. Optimierer und plastische
Trainingszustände gehören ins Trainingsarchiv. Die
[Medium-Sitzungsprüfung](benchmarks/scale-training.md#langsamer-modellzustand-in-getrennten-generierungssitzungen)
prüfte Reset, Fortsetzung und unveränderte Archive auf CPU und CUDA für
die Seeds 37 und 91. Sensory verwendet denselben Graphkern über die
Ereignisruntime mit lokalen Lernregeln.

## Referenzen und Ausgangsdaten

Der historische Referenztransformer und die aktuelle SwiGLU-Variante
stehen in `examples/compare/transformer.rs`. Die SwiGLU-Variante ist ein
Decoder mit einem Block, kausaler Self-Attention, RoPE auf Queries und
Keys, Residualpfaden, RMSNorm mit fester Skala und AdamW mit Warmup und
Cosine-Schedule. Die aktuellen Paare teilen BPE-4096, Buchkorpus, Splits,
Kontext 256 und 512 Zielübergänge pro Update. Die Einblockarchitektur
und die feste Normskala begrenzen die Aussagekraft als Referenz für
tiefere Decoder. Ein trainierter rekurrenter oder State-Space-Referenzlauf
im selben Sprachvergleich steht aus.

| Register | Beobachtung und Einschränkung |
| --- | --- |
| [SwiGLU bei Small](benchmarks/scale-training.md#small-vergleich-mit-der-swiglu-referenz) | Bei 994.464 NERVA- und 994.488 Transformer-Koeffizienten gewann die Referenz nach 4.096 Updates in beiden Seeds auf beiden Testbuchabschnitten. Der Verlustabstand lag zwischen 0,071 und 0,133 Nats pro Token. Die Stichprobe zur Generierung zeigte keinen reproduzierten Vorteil bei Zeichenwiederholungen. |
| [Medium mit langsamem Zustand](benchmarks/scale-training.md#passender-und-vertauschter-langpräfix-bei-identischer-länge) | Bei gleicher Länge und gleichem 16-Token-Suffix lag der passende ältere Text für zwei Seeds auf beiden Abschnitten leicht vorn. Die vier mittleren Differenzen lagen bei 0,000684 bis 0,000974 Nats pro Token. Normale Zustandsweitergabe zeigte in diesem Vergleich keine sichtbare Differenz. |
| [Medium-Readout-Ablation](benchmarks/scale-training.md#medium-mit-adaptiver-und-fester-langsamer-retention) | Die adaptive langsame Skala fiel in diesem Versuch auf 0,7017424. Feste längere Skalen erhöhten die Abhängigkeit von älteren Tokens je nach Buch in günstiger oder ungünstiger Richtung. |
| [Trainierbares Schreibgate bei Medium](benchmarks/scale-training.md#242-token-kalibrierung-mit-seed-91) | Nach direktem Training mit bis zu 242 Fülltokens bevorzugt das trainierbare Gate das Zielwort. Festes und trainierbares Gate erzielen über zwei Seeds je 0 von 12 Abrufwechseln bei 242 Fülltokens. Eine gemeinsame Absenkung des Gate-Bias verbessert die Trefferzahl ebenfalls nicht. |
| [Aktiver und leerer assoziativer Speicher](benchmarks/scale-training.md#additive-schreibregel-nach-128-updates) | Bei gleicher Ausgabemischung erzielt der leere Speicher nach 242 Fülltokens einen etwas niedrigeren Zielwortverlust als der aktive. Ergebnis für additive und geklemmte Delta-Writes am Validierungsbuch bei Seed 37. |
| [XL-Kalibrierung](benchmarks/scale-training.md#lernratenwahl-und-trainingsstart-bei-100-mio) | Vier Läufe bis 128 Updates bestimmten 0,0003 aus der Validierung für die 99.994.968-Parameter-Referenz. Das Paar mit 99.998.768 NERVA-Koeffizienten erreichte bei Seed 17 das Budget von 1.024 Updates. Seed 37 läuft. |
| [Kompaktes XL-Replay](benchmarks/scale-training.md#xl-replay-mit-12-und-24-tokens-über-vier-updates) | Die Kantenfelder eines 12-Token-Segments belegen rund 111 MB. Segment 24 verdoppelt diese Nutzlast. Beide Segmentlängen liefern in zwei gepaarten Vier-Update-Vergleichen bytegleiche Checkpoints ohne reproduzierbaren Laufzeitvorteil für Segment 24. |

Parameterabgleich und gleiches Zieltokenbudget sind bereits abgedeckt.
Gleiche Trainingszeit, tatsächliche Operationen, gleiches Inferenzbudget
und gleicher maximaler Speicher bleiben eigene Vergleichsachsen. Ein
Modellstand bleibt für die jeweilige Bewertung eingefroren. Änderungen
an Architektur und Lernraten werden über separate Validierungsdaten
gewählt. Die bisherige Buchauswertung und die 24 Promptpaare liefern
begrenzte Aussagen zur freien Sprachqualität. Größere unabhängige
Testdaten und verblindete Urteile gehören zur Bewertung weiterer Kandidaten.

## Mathematische Zuordnung

| Lean-Modul | Bewiesene Aussage und Geltungsbereich |
| --- | --- |
| `Token.Stability.Contraction` und `Token.Memory.InputSensitivity` | Bei vorausgesetzter Kontraktion gehen Zustandsunterschiede unter einem gemeinsamen Suffix geometrisch zurück. Eine beschränkte Auslese überträgt diese Schranke. Die Voraussetzungen sind für die konkrete Runtime separat zu prüfen. |
| `Token.Memory.Diagonal` und `memoryStep_fold_retention_error_le` | Der ideale diagonale Speicher bleibt bei Retention zwischen null und eins im Intervall. Bei zwei Retentionen begrenzt die Intervallbreite mal Koeffizientendifferenz die lokale Abweichung. Über die Folge summiert sich diese Abweichung geometrisch. [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/71bddc1/Token/Memory/InputSensitivity.lean) |
| `Token.Memory.Delta` und `Token.Memory.DeltaRead` | Die formalisierte Delta-Regel korrigiert die gelesene Komponente des geschriebenen Schlüssels. Orthogonale Abfragen werden unter den Satzvoraussetzungen nicht beeinflusst. Ähnliche gelernte Schlüssel benötigen eine Interferenzmessung. |
| `Token.Execution.Termination`, `NodeBudget` und `SequenceReplay` | Formale Obergrenzen der begrenzten Ausführung und Eigenschaften deterministischer Neuberechnung. CUDA-Laufzeiten und Gleitkommaeffekte werden separat gemessen. |
| `Token.Optimization.Pareto` | Formale Dominanzrelation für vorgegebene Messgrößen. Vergleichbarkeit der Messpunkte bleibt eine Eigenschaft des Versuchsaufbaus. |

## P1 – Erster Folgeversuch

Die prüfbare Frage ist, wie lange der replizierte Vorteil des passenden
älteren Präfixes im bereits trainierten Medium-Slow-State beobachtbar
bleibt. Der Versuch friert die vier Exporte von Update 4.224 ein
und verlängert nur den gemeinsamen jüngsten Suffix auf 64, 256 und
1.024 Tokens. Die vorhandenen 16-Token-Werte dienen als Referenz.
Präfixlänge 2.048, 73 Zielgrenzen, die zwei disjunkten Buchabschnitte,
die Seeds 37 und 91 sowie die Tauschzuordnung bleiben gleich.
Zieltokengewichtete Verluste und die Richtung pro Fenster werden
gegen die Zustandsweitergabe ohne Slow State geprüft. Das ist eine
Diagnose vorhandener Gewichte auf bereits verwendeten Testabschnitten.
Sie dient als Grundlage für eine getrennte kontrollierte Probe mit
trainierbaren Zeitkonstanten auf Entwicklungsdaten.

Die Versuchsdaten liegen unter `medium-shared-suffix-rMqo3MV9`.
`plan.json` enthält die SHA-256-Fingerabdrücke der Exporte,
Buchabschnitte, Ausgangstabelle und des Ausführungsprogramms.
Die CSV der bisherigen 16-Token-Probe liefert die exakt zugeordneten
Originalwerte. Die neuen Aufrufe verwenden dieselbe RTX 3060 und
das bereits für den Tauschversuch verwendete Programm.

```sh
"$TRAIN_TEXT" --score-window-boundaries "$MODEL" 1024 8 \
  --cuda-device=0 --histories=2048 --per-boundary \
  --swap-prefix-before-tail="$TAIL" "$BOOK_55" "$BOOK_16"
```

Für den isolierten Übergang `s' = r*s + u` mit gemeinsamem Eingang
gilt nach `K` internen Schritten pro Token und `L` gemeinsamen Tokens
der Retentionsfaktor `r^(K L)`. Bei zwei Schritten pro Token erfordert
eine Halbwertszeit von 4.096 Tokens `r ≈ 0,99991539`. Diese Rechnung
beschreibt den isolierten Speicher. Der gekoppelte Backbone kann
frühere Information durch Rückkopplung, Sättigung und Auslese ändern.
Für die nächste Trainingsvariante sind deshalb gruppenspezifische
Skalen, ein kontrollierter Abruf mit vertauschtem Präfix und
Gradientenprüfungen wichtiger als weitere manuelle Verstärkungsraten.

### Abgeschlossener Suffixvergleich

Bei 64 gemeinsamen Tokens blieb der mittlere Vorsprung des passenden
Präfixes beim langsamen Zustand auf beiden Buchabschnitten und in
beiden Seeds sichtbar. Er fiel in allen vier Paarungen kleiner aus
als bei 16 gemeinsamen Tokens.

| Seed | Testabschnitt | 16 Tokens | 64 Tokens | 256 Tokens | 1.024 Tokens |
| ---: | --- | ---: | ---: | ---: | ---: |
| 37 | Buch 55 | +0,000736810 | +0,000345051 | +0,000028446 | +0,000000067 |
| 37 | Buch 16 | +0,000683854 | +0,000170231 | +0,000010014 | −0,000000023 |
| 91 | Buch 55 | +0,000720419 | +0,000179097 | +0,000039160 | −0,000000045 |
| 91 | Buch 16 | +0,000973783 | +0,000645463 | +0,000071688 | +0,000000256 |

Die Werte geben Tausch minus Original in Nats pro Token an. Bei 256
gemeinsamen Tokens blieb die mittlere Differenz in allen vier Fällen
positiv, war jedoch kleiner als bei 64 Tokens. Bei 1.024 Tokens lagen
die Werte um null und hatten unterschiedliche Vorzeichen. In diesem
Versuch ist damit kein konsistenter Vorteil des passenden älteren
Präfixes nach 1.024 gemeinsamen Tokens belegt. Bei normaler
Zustandsweitergabe stimmten die Fensterverluste bei allen vier
Suffixlängen bis zur ausgegebenen Genauigkeit überein. Alle vier
Modellarchive hatten nach dem Lauf dieselben Prüfsummen wie davor.
[Ergebnistabelle mit Fensterzählungen](benchmarks/medium-update-4224-suffix-lengths.csv)

### Trainierbare Retentionsgruppen im Backbone

Eine Gruppe von Neuronen-IDs teilt einen trainierbaren Offset zur
gemeinsamen langsamen Retention. Die gemeinsame Retention bleibt bei
installierten Gruppen fest. Die Eingangsverstärkung und Kopplung
des Slow State behalten ihre bisherige Ableitung. Die Gruppenzuordnung
wird mit dem trainierten Modell gespeichert. Sitzungen halten die
Aktivitäts- und Slow-State-Werte separat. Die Rust-Tests prüfen gleiche
Gruppenupdates bei vollständigem BPTT und Replay sowie Wiederaufnahme
aus einem BPE-Trainingsarchiv und den festen Inferenzexport.
[Gemeinsamer Framework-Pfad](https://github.com/SirGator/NERVA/commit/c596173)

`--slow-state=0.995,0.005,0.02 --slow-retentions=0.995,0.995,0.995,0.995`
initialisiert vier Gruppen mit demselben Zellübergang. Der Trainer
verteilt die sortierten Neuronen-IDs abwechselnd auf die Gruppen.
Die Bibliothek unterstützt explizite disjunkte Zuordnungen. Eine
Gruppe mit derselben Initialisierung liefert die Kontrollbedingung.

Der gepaarte Medium-Versuch ab Update 4.096 liegt unter
`medium-grouped-retention-Y1qXkbEU`. Er verwendet Seeds 37 und 91,
eine und vier Gruppen, Kontext 1.024 und exaktes Replay in Segmenten
von zwölf Positionen. Jeder Arm erhält 32 Updates mit je 2.048
Zielübergängen. Der Vergleich hält Startretention, Daten, Ziele und
Lernraten gleich. Er verwendet den vorderen Validierungsausschnitt und
einen davon getrennten diagnostischen Ausschnitt aus demselben Buch.
Die bisherigen Testabschnitte gehen in diese Entwicklungsentscheidung
nicht ein. Die Methode prüft zunächst die gelernte Gruppendivergenz
und den Validierungsverlust. Ein Vorteil beim Abruf alter Information
benötigt zusätzlich eine kontrollierte Kontextprobe.

| Seed | Validierung vor Training | Eine Gruppe danach | Vier Gruppen danach | Differenz vier minus eins |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 5,663929061 | 5,629477494 | 5,629494516 | +0,000017022 |
| 91 | 5,688932678 | 5,654599539 | 5,654615598 | +0,000016059 |

Die Werte beziehen sich auf 3.458 Validierungstokens und das
256-Token-Auswertungsfenster. Je Arm liefen 65.536 Trainingsziele
auf der RTX 3060 in 223 bis 233 Sekunden. Der Endabstand der
vier Gruppen blieb in beiden Seeds unter 0,000025. Der kleine
Vorteil aus der synthetischen Ersttoken-Probe setzte sich im
Validierungsverlust auf Buchtext in diesem Training nicht durch.
Die Eingabefingerabdrücke und vollständigen Befehle stehen im
Laufordner in `plan.json` und `seed*-groups*.command.json`.

### Kontrollierter Abruf mit Retentionsgruppen

Ein festes synthetisches Experiment vergleicht eine und vier
trainierbare Retentionsgruppen auf verzögertem Kopieren. Pro Arm
läuft derselbe Graph mit 32 Neuronen, zwei internen Schritten je
Token und zwei Aktivitätswerten je Neuron. Beide Arme beginnen
bei Retention 0,995. Vier Gruppen brauchen drei zusätzliche
trainierbare Koeffizienten und dieselbe Größe des Aktivitätszustands.

Die 81 eindeutigen Nutzlasten aus je vier Tokens werden mit
Split-Seed 20261220 vor der Auswertung in 54 Trainings-, zwölf
Validierungs- und 15 Testfälle eingeteilt. Jeder Arm trainiert
4.320 Zielübergänge in 20 Updates mit den Modellseeds 7, 29
und 71. Für den Kontrast ersetzt eine andere Nutzlast den frühen
Präfix. Der anschließende Füllabschnitt und das bewertete Ziel
bleiben unverändert. Der freie Abruf erzeugt vier neue Tokens
aus jedem Prompt.

| Fülltokens | Erstes Token korrekt, 1 Gruppe | Erstes Token korrekt, 4 Gruppen | Tauschdifferenz, 1 Gruppe | Tauschdifferenz, 4 Gruppen |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 19/45 | 19/45 | +0,256952 | +0,256271 |
| 16 | 26/45 | 27/45 | +0,327637 | +0,310060 |
| 64 | 13/45 | 22/45 | +0,048961 | +0,289303 |
| 256 | 15/45 | 16/45 | −0,000001 | +0,000747 |

Die Differenz misst Tausch minus Original beim Verlust des
ersten Zieltokens in Nats. Bei 64 Fülltokens verbesserte sich
der Ersttreffer in allen drei Seeds. Über alle vier freien
Ausgabepositionen stieg die Zahl korrekter Tokens von 56 auf
85 von 180. Mit jeweils korrekten vorherigen Zieltokens stieg
sie von 55 auf 79. Keine Variante erzeugte in einem Testfall
die vollständige Viererfolge, auch nach Präfixtausch. Bei 256
Fülltokens blieb der Einfluss des alten Präfixes klein. Eine
Einzelgruppe erreichte bei 16 Fülltokens die Retentionsgrenze
eins. Für solche Zellen mit weiterem Eingang liefert die
Framework-Schranke keinen endlichen invarianten Zustandsradius.

Die beobachtete Verbesserung betrifft den gezielten Abruf
einzelner Tokens bei 64 Fülltokens. Das Medium-Training prüft
die gleiche Aufteilung auf Buchtext. Der CPU-Lauf wurde im
Release-Build auf einem Ryzen 9 7900X reproduziert.
[Alle Messwerte](benchmarks/grouped-retention-copy.csv)

```sh
cargo run --offline --locked --release --example memory_copy -- --grouped-retention
```

### Selektives Schreiben in den assoziativen Speicher

Das Framework interpoliert zwischen der bisherigen Matrix und dem
normalisierten Delta-Update mit der Schreibstärke `a`. Bei `a = 0`
bleibt die Matrix unverändert, bei `a = 1` gilt das bisherige Update.
Token berechnet `a` kausal als Sigmoid aus den aktuellen
Backbone-Merkmalen. BPTT leitet die Schreibentscheidung aus dem
späteren Vorhersagefehler ab. Zwei separat optionale Optimierer
steuern Retention und Gate. Das Inferenzarchiv speichert die
Gate-Parameter. Jede Sitzung initialisiert ihren eigenen Matrixzustand.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/335fbcd)

Lean beweist die Endpunkte, die Skalierung orthogonaler Abfragen
und die Schranke für zwei verschiedene Speicherzustände mit
gemeinsamem Schlüssel, Wert und Gate. Der Faktor für den quadrierten
Abstand ist höchstens `(1 - a + a*r)^2`. Dabei liegt `a` in `[0, 1]`
und `r` ist nichtnegativ. Die Schranke verwendet reelle Arithmetik.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/f79a761)

Der Delayed-Recall-Versuch übernimmt die eindeutigen Nutzlasten,
die Split- und Modellseeds und das Präfixtauschverfahren des
Retentionsversuchs. Jede Variante trainiert 64 Updates mit
insgesamt 13.824 Zielübergängen. Retention `0,995`, Readout-Mix
`0,5` und die unkomprimierten Schlüssel bleiben gleich. Die
Kontrollen schreiben immer mit Stärke `1` beziehungsweise `0,5`.
Das gelernte Gate startet bei `0,5` und trainiert mit SGD und
Lernrate `0,3`. Jede Variante nutzt 64 temporäre FP32-Matrixwerte.
Das gelernte Gate hat neun zusätzliche trainierbare Koeffizienten.

| Fülltokens | Schreibstärke | Erstes Token korrekt | Korrekte frei erzeugte Tokens | Exakte Viererfolgen |
| ---: | --- | ---: | ---: | ---: |
| 64 | 1 | 12/45 | 51/180 | 0/45 |
| 64 | 0,5 | 12/45 | 58/180 | 0/45 |
| 64 | Gelernt | 12/45 | 58/180 | 0/45 |
| 256 | 1 | 12/45 | 51/180 | 0/45 |
| 256 | 0,5 | 12/45 | 55/180 | 0/45 |
| 256 | Gelernt | 12/45 | 52/180 | 0/45 |

Das gelernte Gate schreibt die Nutzlast bei 64 Fülltokens mit
mittlerer Stärke `0,536` und den Füllabschnitt mit `0,375`. Bei
256 Fülltokens sind es `0,509` und `0,297`. Der Unterschied zeigt,
dass das Gate die beiden Arten von Eingabe in dieser Aufgabe
unterscheidet. Die mittlere Tauschdifferenz beim ersten Ziel
blieb in jedem einzelnen Testarm betragsmäßig unter `1,2 · 10⁻⁷`
Nats. Vollständiger freier Abruf und ein Vorteil des gelernten
Gates gegenüber der festen Halbgewichtung blieben aus. Der
Befund gilt für diesen 32-Neuronen-Backbone mit gemeinsamem
Schreibschlüssel und Leseschlüssel. Die Laufzeitdaten stammen
von einem Ryzen 9 7900X mit parallelen Hintergrundläufen.
[Validierungs- und Testmesswerte](benchmarks/selective-associative-copy.csv)

```sh
cargo run --offline --locked --release --example memory_copy -- --selective-writes
```

### Trainierbare Adressen für Schlüssel und Abfragen

Der bestehende Delta-Speicher kann nun eine gemeinsame trainierbare
Projektion oder zwei unabhängige Projektionen für Schreibschlüssel
und Abfragen verwenden. Beide Richtungen werden vor der Verwendung
normalisiert. Nullvektoren verwenden den festgehaltenen Nullzweig.
Das Framework stellt die lineare Projektion und ihre Ableitung bereit.
Token trainiert die Projektionen mit demselben BPTT wie Backbone und
Schreibgate. Deklarative Trainingsarchive speichern die Projektionen
und die persistenten Parameter des Readouts zusammen mit dem
Backbone-Optimierer. Die Lernraten werden beim Fortsetzen wieder
angegeben. Tests bestätigen dasselbe nächste Update, dieselbe native
und deklarative Auswertung und dieselben Ergebnisse nach Inferenzexport.
[Gemeinsame Projektion im Framework](https://github.com/SirGator/NERVA/commit/c50a2bd)

Die Abrufprobe schreibt vier Schlüssel-Wert-Paare und verwendet
eigene Tokens für Abfragen. Sie trainiert auf 54 Nutzlasten mit
0 und 16 zusätzlichen Fülltokens, validiert auf zwölf und prüft
auf 15 anderen Nutzlasten. Rotation und Abfrage werden je Split
vollständig variiert. Der Abstand 64 und die umgekehrte Reihenfolge
sind Testbedingungen. Alle Arme verwenden pro Seed dieselben
20.736 Ziele in 864 Updates, einen 32-Neuronen-Graphen und 64
temporäre Matrixwerte. Die Adressierung startet als Identität.
Gemeinsame und getrennte Projektionen trainieren mit SGD `0,3`
und 64 beziehungsweise 128 zusätzlichen Koeffizienten. Retention
`0,995` und Readout-Mix `0,5` bleiben für alle Arme fest.

| Adressierung bei 64 zusätzlichen Fülltokens | NLL in Nats | Zieltokens korrekt | Beide Abfragen korrekt | Beide Schreibvarianten korrekt | NLL-Differenz beim Schreibtausch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feste Identität | 1,041959 | 306/720 | 124/744 | 34/192 | +0,153185 |
| Gemeinsam trainiert | 1,001937 | 343/720 | 113/744 | 54/192 | +0,329185 |
| Getrennt trainiert | 0,960376 | 343/720 | 80/744 | 52/192 | +0,614704 |

Eine Abfragepaarung hält die vier Einträge fest und ändert die
Abfrage zwischen zwei Schlüsseln mit verschiedenen Zielwerten.
Die zweite Paarung ändert ausschließlich den früher geschriebenen
Wert des abgefragten Schlüssels. Beide Prompts stammen aus demselben
Split. Die NLL-Differenz hält bei diesem Eingriff das Bewertungsziel
fest. Eine größere Differenz zeigt stärkere Abhängigkeit vom alten
Wert. Korrektheit beider Abfragen oder beider Schreibvarianten
misst, ob das Modell diese Abhängigkeit zuverlässig verwendet.

Getrennte Projektionen erreichten im Mittel die stärkste Reaktion
auf frühere Werte, auch bei umgekehrter Schreibreihenfolge. Bei 64
Fülltokens stieg die Einzelgenauigkeit gegenüber der gemeinsamen
Projektion nicht, und die Korrektheit beider Abfragen sank. Die
Ergebnisse gelten für den kontrollierten CPU-Versuch auf einem
Ryzen 9 7900X mit den Seeds 11, 37 und 91. Lean beweist für den
idealen Fall, dass sich bei geänderter Nutzlast und festem Schlüssel
der Abfrageunterschied proportional zur Schlüssel-Abfrage-Überlappung
verhält. Ein gemeinsamer orthogonaler Schreibsuffix skaliert diesen
Unterschied allein über die Retention.
[Rohdaten](benchmarks/learned-address-recall.csv) · [Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/31efbe6)

```sh
cargo run --offline --locked --release --example key_value_recall -- --learned-addresses
```

### Vollständig unterdrückte Schreibzugriffe bei Fülltokens

Eine Schreibmaske mit einem Flag pro Token schaltet einen
assoziativen Übergang auf reinen Lesezugriff. Die bisherige
Matrix bleibt dabei einschließlich ihrer bisherigen Werte
erhalten. Der Backbone läuft weiter und die Abfrage empfängt
weiterhin Gradienten. Bei getrennter Adressierung entfällt
zusätzlich die Projektion des Schreibschlüssels. Dieselbe
Maske wird explizit an den Trainer oder die Inferenzsitzung
übergeben. Sie verwendet in diesem Versuch ausschließlich das
sichtbare Fülltoken. Der Checkpoint enthält die trainierten
Parameter, die Wahl der Maske gehört zur Versuchskonfiguration.

Der Vergleich verwendet denselben 32-Neuronen-Aufbau und dieselben
auf Nutzlasten getrennten Daten wie der Schreibgate-Versuch.
Geprüft werden gemeinsame und getrennte, trainierbare Adressen
mit jeweils voller Schreibfreigabe und vollständig unterdrückten
Füllzugriffen beim Training. Der Tausch der Maske erst zur
Auswertung zeigt, ob die Unterdrückung allein hilft. Jeder
Trainingsarm erhält 13.824 Zielübergänge in 64 Updates. Alle
Arme verwenden Delta-Retention `0,995`, Mix `0,5` und 64
temporäre Matrixwerte. Die Adressprojektionen starten als
Identität und verwenden SGD `0,3`. Gemessen werden je drei
Seeds auf einem Ryzen 9 7900X.

| Fülltokens | Adressen | Training mit Füllwrites | Auswertung mit Füllwrites | Erstes Token korrekt | Eigenständig erzeugte Tokens korrekt | Tauschdifferenz in Nats |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 64 | Gemeinsam | Ja | Ja | 12/45 | 51/180 | ≈ 0 |
| 64 | Gemeinsam | Ja | Aus | 16/45 | 61/180 | +0,018053 |
| 64 | Gemeinsam | Aus | Aus | 13/45 | 57/180 | +0,116150 |
| 64 | Getrennt | Aus | Aus | 13/45 | 62/180 | +0,150481 |
| 256 | Gemeinsam | Ja | Ja | 12/45 | 51/180 | ≈ 0 |
| 256 | Gemeinsam | Ja | Aus | 16/45 | 69/180 | +0,020339 |
| 256 | Gemeinsam | Aus | Aus | 13/45 | 57/180 | +0,116150 |
| 256 | Getrennt | Aus | Aus | 13/45 | 62/180 | +0,150481 |

Die Tauschdifferenz vergleicht den Verlust beim ersten Ziel
mit dem Ersatz der alten Nutzlast und bei identischem jüngstem
Kontext. Das Training ohne Füllwrites erhöht
in diesen Daten den Einfluss der alten Nutzlast auch über 256
Fülltokens. Das alleinige Unterdrücken bei Auswertung lieferte
stellenweise mehr korrekte frei erzeugte Einzeltokens. In jedem
Arm gelangen null vollständige Viererfolgen, auch mit getauschtem
Präfix. Das vollständige Unterdrücken der Füllwrites erhält
damit einen messbaren Zugriff auf alte Information. Gezielter
Abruf der Reihenfolge bleibt eine offene Anforderung. Die Probe
gilt für ein bekanntes Füllsymbol.
[Alle 96 Messzeilen](benchmarks/masked-associative-copy.csv)

```sh
cargo run --offline --locked --release --example memory_copy -- --masked-writes
```

### Geordneter Abruf aus assoziativen Speicherplätzen

Der gemeinsame Adresscursor vergibt beim Schreiben aufsteigende,
begrenzte Speicherplätze. Im Token-Versuch schließt ein sichtbarer
Marker die Schreibphase und fragt den ersten Eintrag ab. Bei jedem
weiteren Token rückt der Cursor vor, unabhängig von dessen Inhalt.
Nach dem letzten Eintrag endet der Speicherabruf. Der Backbone
kann weiter generieren. Eine neue Sitzung oder ein Reset setzt
Matrix und Cursor gemeinsam zurück. Der bestehende Delta-Speicher
verarbeitet die Einheitsvektoren als Schlüssel und Abfragen. BPTT
leitet den Fehler zu den Merkmalen der ursprünglichen Schreibpositionen.
[Gemeinsamer Adresscursor](https://github.com/SirGator/NERVA/commit/27f0b30)

Alle vier Arme verwenden denselben Graphen mit 32 Neuronen, denselben
Marker, dieselben drei Seeds und dieselben disjunkten Nutzlastsplits
wie in der vorherigen Kopierprobe. Fülllängen 0 und 16 wechseln im
Training. Jeder Arm verarbeitet 25.920 Ziele in 120 Updates. Die
drei Speicherarme nutzen 32 temporäre Matrixwerte und den gleichen
Readout-Mix. Die Inhaltskontrolle projiziert die Backbone-Merkmale
auf vier Adresskoordinaten. Die feste und fortlaufende Kontrolle
verwenden dieselben Schreibadressen und unterscheiden sich nur in
der Abfrage. Die feste Kontrolle wiederholt den ersten Speicherplatz.

| Methode | Exakte Viererfolgen bei 0 Fülltokens | Bei 16 | Bei 64 | Bei 256 | Bei 1.024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Backbone | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| Inhaltsabfrage | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| Erster Platz | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 |
| Fortlaufend | 30/45 | 31/45 | 31/45 | 31/45 | 31/45 |

Bei 1.024 Fülltokens erkannten feste und fortlaufende Abfrage das
erste Token jeweils in 45 von 45 Fällen. Die fortlaufende Abfrage
generierte 164 von 180 Einzelpositionen richtig und kopierte in
32 von 45 Fällen auch die vier Tokens eines getauschten Präfixes
exakt. Der Verlauf von 16 bis 1.024 war in den geprüften Läufen
gleich. Die Erklärung dafür umfasst die Getrenntheit der
Schreibkoordinaten. Lean beweist, dass ein einzelner Delta-Write
bei Retention eins genau seine Koordinate aktualisiert. Aus dem
Nullzustand ergibt sich pro belegtem Platz der gespeicherte Wert
mit Faktor `1/2`. Spätere Writes auf andere Koordinaten lassen ihn
in diesem Modell unverändert.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/afda02a)

Die Markierung und die erlaubten Schreibtokens gehören zur
Versuchskonfiguration. Die Aufgabe liefert dem Modell damit den
Start und die Reihenfolge der Abfragen. Der Versuch misst, ob
ein Modell die gespeicherten Werte über eine ungesehene Verzögerung
frei reproduziert. Relevanzwahl und Kontextstruktur in Buchtext
sind weitere Experimente. Ein zweiter CPU-Lauf auf dem Ryzen 9
7900X reproduzierte alle 84 Messzeilen außer den Laufzeiten.
[Rohdaten](benchmarks/ordered-associative-copy.csv)

```sh
cargo run --offline --locked --release --example memory_copy -- --ordered-recall
```

### Variable Abruflänge und gelerntes Endtoken

Die Session kann eine Fortsetzung beim ersten erzeugten
Endtoken abschließen. Für die Längenprobe gilt in allen Fällen
dieselbe Obergrenze von neun neuen Tokens. Das Modell erhält
weiterhin einen sichtbaren Abrufmarker. Danach sagt es die
Nutzlast und ein zusätzliches Endtoken voraus. Das Training
wechselt zwischen Längen vier und sechs sowie Fülllängen null
und 16. Die ersten drei Nutzlasttokens bestimmen eine gemeinsame
Split-Gruppe für alle Längen. Daten mit demselben Dreierpräfix
kommen damit nur in einem der drei Splits vor.

Je Modellseed trainieren der Backbone, die feste Abfrage und
die fortlaufende Abfrage je 31.104 Zieltokens in 144 Updates.
Beide Speicherarme verwenden sieben Plätze mit insgesamt 56
temporären FP32-Werten. Seeds 7, 29 und 71 werden getrennt
initialisiert. Die Testmatrix umfasst Längen drei bis sieben
und Verzögerungen von 16, 64 oder 1.024 Fülltokens. Null und 16
sind die Validierungsverzögerungen bei den trainierten Längen.

| Testlänge | Im Training | Exakte Kopien bei vorgegebener Länge | Exakte Kopien mit gelerntem Ende | Ende an der richtigen Position |
| ---: | --- | ---: | ---: | ---: |
| 3 | Nein | 19/24 | 6/24 | 8/24 |
| 4 | Ja | 43/72 | 16/72 | 26/72 |
| 5 | Nein | 27/72 | 8/72 | 22/72 |
| 6 | Ja | 21/72 | 9/72 | 20/72 |
| 7 | Nein | 19/72 | 6/72 | 11/72 |

Die Tabelle zeigt die fortlaufende Abfrage bei 1.024 Fülltokens.
Die aggregierten Werte der Tabelle sind bei allen drei geprüften
Testverzögerungen gleich. Backbone und feste Abfrage erreichten
für alle fünf Testlängen null exakte Kopien. Die fortlaufende
Abfrage überträgt den Abruf auf kürzere und längere Nutzlasten.
Das gelernte Endtoken reduzierte die Zahl vollständiger, frei
abgeschlossener Folgen deutlich. Die Messung gilt für den
sichtbaren Marker und die bekannte Schreibmaske. Sie liefert
einen getrennten Test für Speicherabruf und Stoppfehler.
[Alle Messwerte und Präfixtauschkontrollen](benchmarks/variable-associative-copy.csv)

```sh
cargo run --offline --locked --release --example memory_copy -- --variable-recall
```

### Mehrere Schlüssel mit verzögerter Überschreibung

Eine synthetische Aufgabe speichert drei Schlüssel in wechselnder
Reihenfolge und überschreibt einen davon. Nach einer Füllstrecke erhält
jeder Schlüssel eine eigene Abfrage auf demselben Präfix. Das Modell
erzeugt den Wert und das Endtoken selbst, begrenzt auf vier Ausgabetokens.
Eine zweite Abfrage verschiebt alle Werte im gespeicherten Präfix
zyklisch um eins. Fülltokens, Marker und Abfrage bleiben identisch.
Der gepaarte Inhaltstest verlangt die richtige Antwort auf beide Präfixe.

Die drei Testseeds 7, 29 und 71 trainierten je Arm mit 192 Updates und
18.432 Zielübergängen, bei vier oder 16 Fülltokens. Die relativen
Differenzen der drei Ausgangswerte definieren Gruppen für Training,
Validierung und Test. Eine globale Wertverschiebung bleibt in derselben
Gruppe. Jeder Testseed prüfte 144 Präfixe mit je drei Abfragen.
Die Modellarme teilen den 32-Neuronen-Backbone. Ihre Speichergrößen
und zusätzlichen Adressparameter variieren.

| Arm | Speicherzustand in FP32-Werten | Adressparameter | Wert und Ende exakt / 1.296 | Alle drei exakt / 432 | Aktualisiert richtig / 432 | Alter Wert / 432 | Unverändert richtig / 864 | Beide Präfixe richtig / 1.296 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Backbone | 0 | 0 | 324 | 12 | 108 | 108 | 216 | 0 |
| Geordnete Adressen | 32 | 0 | 497 | 27 | 63 | 217 | 434 | 331 |
| Gelernte Schlüssel und Abfragen | 64 | 128 | 831 | 112 | 186 | 204 | 645 | 582 |
| Explizite Schlüssel | 24 | 0 | 1.181 | 317 | 317 | 115 | 864 | 1.140 |

Die Zähler stimmen bei 16, 64 und 1.024 Fülltokens überein. Mit
expliziten Schlüsseln trafen alle drei Seeds jeden unveränderten Wert.
Alle 115 inhaltlichen Fehler dieser Variante bei der ursprünglichen
Abfrage waren alte Werte. Der explizite Arm erhält die Schlüsseladresse
aus der Tokenrolle. Der gelernte Arm erhält nur die Schreibmaske und
lernt getrennte Projektionen für Schlüssel und Abfrage. Der geordnete
Arm liest nach Position unabhängig von der angefragten Schlüssel-ID.

In Lean liest die Delta-Matrix bei Einheitsretention die Koordinate
eines Einheitsvektors unabhängig von Schreibvorgängen an fremden
Koordinaten. Zwei Schreibvorgänge am selben Schlüssel aus leerem
Zustand hinterlassen ein Viertel des ersten und die Hälfte des
zweiten Wertmerkmals. Ein Rust-Test prüft diese Gewichtung und die
rückwärts propagierten Gradienten mit zentralen Differenzen. Der
Satz gilt für explizite, orthogonale Adressen über den reellen Zahlen.
Die Auswahl eines diskreten Ausgabetokens bleibt ein empirischer Befund.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/c2b88e7)

```sh
cargo run --offline --locked --release --example memory_copy -- --keyed-overwrite
```

[Einzelmessungen und Laufzeiten](benchmarks/keyed-overwrite-recall.csv)

#### Drei Abfragen in einer fortgesetzten Sitzung

Eine zusätzliche Auswertung startet den Speicher einmal pro Fall.
Anschließend folgen die drei Abfragen ohne erneute Eingabe des
Schreibpräfixes. Jede frei generierte Antwort wird einschließlich
ihres Endtokens in der Sitzung verarbeitet. Der überschriebene
Schlüssel wird zuletzt abgefragt. Im Training enthielt jede Sequenz
genau eine Abfrage.

| Arm | Alle drei Antworten und Enden exakt / 432 | Aktualisiert zuletzt richtig / 432 | Unverändert richtig / 864 |
| --- | ---: | ---: | ---: |
| Backbone | 0 | 0 | 108 |
| Geordnete Adressen | 15 | 108 | 325 |
| Gelernte Schlüssel und Abfragen | 0 | 22 | 339 |
| Explizite Schlüssel | 295 | 298 | 858 |

Die drei Testdistanzen liefern dieselben Zähler. Die Variante mit
gelernten Adressen erreichte bei separaten Sitzungen 112 vollständige
Fälle und verliert diese Leistung bei fortgesetzter Sitzung.
Zwischenzeitlich erzeugte Tokens, längere Abfragesequenzen und die
feste Reihenfolge mit der überschriebenen Abfrage zuletzt ändern
sich dabei gemeinsam. Der beobachtete Rückgang begründet eine
Gegenprobe, die frühere Antworten und die Abfragereihenfolge separat
variiert.

## Folgemeilensteine

Modellfamilie, Datenbudgets, Ressourcenrechnung und Freigaben bis
zur Milliardenstufe stehen im [Skalierungsplan](scaling-roadmap.md).

1. **P1.** Bei variablen Nutzlasten die Stoppentscheidung vom Inhalt
   der gelesenen Werte entkoppeln. Danach prüfen, wie gut gelernte
   Schreib- und Abrufentscheidungen Marker und feste Adressfolge
   ersetzen.
2. **P2.** Feste Tiefe als Qualitäts- und Kostenkontrolle. Bedingtes
   Routing und Halten unter harten Budgets anhand tatsächlich
   ausgeführter Operationen prüfen. Auf Medium-Buchtext erhöhte
   der vorhandene Konvergenzhalter den Validierungsverlust um
   mindestens 0,91 Nats pro Token, sobald er im getesteten Raster
   nennenswert Schritte einsparte. Die nächste Variante muss
   den Vorhersagenutzen zusätzlicher Schritte berücksichtigen.
   [Validierung mit zwei eingefrorenen Medium-Modellen](benchmarks/declarative-halting.md#konvergenzbasierte-tiefe-auf-buchtext)
   Dynamisches Routing mit vier eingehenden Kanten pro Ziel senkte
   die Zahl der Kantenbeiträge, erhöhte aber die CPU-Laufzeit.
   Die statische Auswahl nach Routennutzung sparte in der CPU-Probe
   Laufzeit, lag nach 32 Updates bei gleichem Aggregationsbudget
   aber im Testverlust hinter der trainierten dynamischen Auswahl.
   Bei 128 Updates stieg der Validierungsverlust der statischen
   Variante für beide Seeds.
   [Routing-Vergleiche](benchmarks/declarative-halting.md#kompakter-graph-aus-häufig-ausgewählten-kanten)
3. **P3.** Entwicklung, Konsolidierung und Fine-Tuning gegen eine
   statische Referenz mit gleichem Endbudget testen. Der kompakte
   Graph nach Routennutzung dient als statische Kontrolle. Beim
   Vergleich auch die Zieltokenzahl und den Rechenaufwand vor der
   Konsolidierung erfassen, damit ein früherer dichter Trainingsabschnitt
   in das Gesamtbudget eingeht. Die erste Relaisprobe mit einem
   zusätzlichen Neuron zeigte bei 32 Updates keinen messbaren
   Vorteil. Gradientengesteuertes Pruning um 25 % hielt den
   Testverlust auf zwei Seeds und senkte die CPU-Auswertungszeit
   in fünf Wiederholungen im Median um rund 2–3 %. Ein kurzer
   Transfercheck auf normalisierter technischer Dokumentation
   zeigte dieselbe Richtung. Für die Kombination mit Gedächtnis
   oder dynamischem Routing bleibt der konsolidierte Graph
   mit fester Rechentiefe die Kontrolle.
   [Strukturversuche](benchmarks/declarative-halting.md#zeitpunkt-der-gradientengesteuerten-konsolidierung)
4. **P4.** Mechanismen auf Wechselwirkungen prüfen und nur
   reproduzierbare Varianten in die Skalierung übernehmen.
5. **P5.** Medium als primäre Plattform, dann Large und XL.
   Micro zur Funktionsprüfung und XXL erst nach verifiziertem
   Qualitäts- und Ressourcenpfad.

### Automatische Prüfung der Vergleichsläufe

Der Begleiter für gepaarte `train_text`-Läufe
protokolliert gemeinsam erreichte Updatebudgets
in einem JSON-Bericht. Nach Prozessende prüft
er die Zielupdatezahl, gleiche Zieltokenbudgets,
endliche Validierungs- und Testverluste und
vorhandene, nicht leere Abschlussarchive
beider Modelle. Ein unvollständiger Lauf
erzeugt einen Fehlerbericht und einen
Fehlerstatus. Der Begleiter greift nicht
in das Training ein und lädt die Archive
nicht erneut zur Auswertung.

```sh
python3 docs/benchmarks/tools/paired_run_audit.py \
  "$log" "$run" "$transformer" "$report" --updates "$updates" --follow-pid "$pid"
```

Die Prüfung wurde an abgeschlossenen
Seed-17-Läufen bei rund 20 und 100 Mio.
Parametern ausgeführt. Beim 20-Mio.-Lauf
mit 2.097.152 Zieltokens je Arm betrug
der protokollierte Testverlust 6,032582
für NERVA und 5,492625 für die
Transformer-Referenz. Beim 100-Mio.-Pilot
mit 524.288 Zieltokens waren es 6,392391
und 6,140085. Diese Zahlen sind gepaarte
Einzel-Seed-Messungen pro Größe.

### Reihenfolge mehrerer Abfragen

Die Überschreibungsprobe prüft jetzt alle sechs
Reihenfolgen für drei Abfragen in derselben
Inferenzsitzung. Index 0 bezeichnet den
überschriebenen Schlüssel. Die beiden
anderen Indizes bezeichnen die erhaltenen
Schlüssel in zyklischer Reihenfolge.
Trainingsbudgets und Splits entsprechen
der bisherigen Probe.

Nach 1.024 Fülltokens waren mit expliziter
Schlüsseladressierung je nach Reihenfolge
293 bis 308 von 432 Sitzungen vollständig
korrekt. Wenn der überschriebene Schlüssel
zuerst kam, waren es 308 in beiden
Reihenfolgen. Der geordnete Speicher
erreichte 6 bis 15. Backbone und gelernte
Adressierung erreichten in keiner
Reihenfolge eine vollständig korrekte
Sitzung. Das Ergebnis gilt für den
kontrollierten Abruf mit expliziten
Abfragetokens und getrennten Testfällen.
[Messwerte](benchmarks/keyed-query-orders.csv)

Der Runner prüft alle 360 erwarteten Zeilen
einschließlich Seeds, Abfragereihenfolgen,
Budgets und Grenzen der Trefferzahlen. Erst
nach erfolgreicher Prüfung veröffentlicht
er die Ergebnisdatei.

```sh
cargo build --offline --locked --release --example memory_copy
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --binary target/release/examples/memory_copy
```

### Überschreiben nach dem ersten Abruf

Eine weitere Auswertung fügt in derselben
Inferenzsitzung nach dem ersten Abruf
einen neuen Schreibzugriff ein. Eine
Kontrolle schreibt denselben Wert erneut.
Die Eingaben haben dieselbe Länge.
Anschließend fragt die Sitzung den
geschriebenen Schlüssel und die zwei
unveränderten Schlüssel ab. Trainingsdaten
und Updatebudget bleiben gleich. Die
Reihenfolge aus Abruf und erneutem
Schreiben kommt erst in der Auswertung vor.

Nach 1.024 Fülltokens löste die explizite
Schlüsseladressierung 307 von 432
Sitzungen inklusive Wertänderung vollständig
korrekt und 308 von 432 mit unverändertem
Wert. Der geordnete Speicher erreichte
4 beziehungsweise 6. Backbone und gelernte
Adressierung lösten keine vollständige
Sitzung. Die automatische Prüfung
bestätigte alle 120 Messzeilen und
identische Trefferzahlen vor dem
Eingriff innerhalb jedes Paares.
[Messwerte](benchmarks/keyed-session-update.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study session-update --binary target/release/examples/memory_copy
```

### Verzögerter Abruf nach dem Umschreiben

Dieselbe Sitzungsprobe prüft jetzt zusätzlich
256 Fülltokens zwischen dem zweiten
Schreibzugriff und seiner Abfrage. Die
Trainingsdaten und Budgets bleiben gleich.
Nach 1.024 Fülltokens vor dem ersten Abruf
veränderte die zusätzliche Verzögerung die
Resultate der expliziten Schlüsseladressierung
wie folgt. Die korrekten Abrufe schließen
das richtige Endtoken ein.

| Fülltokens nach dem Umschreiben | Neuer Wert korrekt | Alter Wert als erstes Ausgabetoken | Ganze Sitzung korrekt |
| --- | ---: | ---: | ---: |
| 0 | 430/432 | 2/432 | 307/432 |
| 256 | 401/432 | 11/432 | 289/432 |

Die Kontrolle mit unverändertem Wert
erreichte mit beiden Abständen 308 von
432 vollständigen Sitzungen. Bei der
Wertänderung und 256 Fülltokens erreichte
der geordnete Speicher eine vollständige
Sitzung. Backbone und gelernte Adressierung
erreichten keine. Der automatische Audit
prüft zusätzlich den verlangten Abstand
nach dem Umschreiben.
[Messwerte](benchmarks/keyed-delayed-session-update.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study delayed-session-update --binary target/release/examples/memory_copy
```

### Abruf nach unterschiedlich langer Verzögerung

Ein gemeinsamer Lauf prüft vier Abstände nach dem Umschreiben
mit denselben trainierten Modellen und Eingaben. Die bisherigen
Messzeilen für 0 und 256 Fülltokens wurden vollständig reproduziert.
Bei 1.024 Fülltokens vor dem ersten Abruf ergab sich für den explizit
schlüsseladressierten Speicher folgendes Bild.

| Fülltokens nach dem Umschreiben | Neuer Wert mit Endtoken korrekt | Alter Wert als erstes Ausgabetoken | Ganze Sitzung korrekt |
| --- | ---: | ---: | ---: |
| 0 | 430/432 | 2/432 | 307/432 |
| 64 | 401/432 | 11/432 | 289/432 |
| 256 | 401/432 | 11/432 | 289/432 |
| 1.024 | 401/432 | 11/432 | 289/432 |

Die Kontrolle mit unverändertem Wert erreichte bei allen vier
Abständen 308 von 432 vollständigen Sitzungen. Der Unterschied
zum direkten Abruf ist bereits bei 64 Fülltokens sichtbar. Zwischen
64 und 1.024 Fülltokens bleiben die aggregierten Zähler gleich.
Kürzere Abstände und variierende Zwischeninhalte bleiben offen.
[480 geprüfte Messzeilen](benchmarks/keyed-retention-curve.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study retention-curve --binary target/release/examples/memory_copy
```

### Wechselnde Zwischeninhalte nach dem Umschreiben

Eine zweite Auswertung ersetzt die Wiederholung des Fülltokens nach
dem Umschreiben durch eine deterministisch erzeugte Folge aus vier
Werttokens und dem Fülltoken. Diese Zwischeninhalte lösen bei
expliziter Schlüsseladressierung weder Lese- noch Schreibzugriffe aus.
Je Fall verwenden alle Vergleichsarme und beide Schreibbedingungen
dieselbe Folge. Training und erster Abruf verwenden das bisherige
Protokoll. Ohne Verzögerung stimmen alle 120 Messzeilen mit dem
vorigen Lauf überein.

| Fülltokens nach dem Umschreiben | Neuer Wert korrekt, wiederholt | Neuer Wert korrekt, wechselnd | Ganze Sitzung korrekt, wechselnd |
| --- | ---: | ---: | ---: |
| 0 | 430/432 | 430/432 | 307/432 |
| 64 | 401/432 | 359/432 | 264/432 |
| 256 | 401/432 | 359/432 | 260/432 |
| 1.024 | 401/432 | 351/432 | 255/432 |

Bei 1.024 Zwischeninhalten begann die Ausgabe in 30 Fällen mit dem
alten Wert, gegenüber 11 bei wiederholtem Fülltoken. Die Kontrolle
mit unverändertem Wert behielt für alle Abstände 308 von 432
vollständigen Sitzungen. Die Auswertung misst die erzeugte Ausgabe.
Ob die zusätzlichen Fehler im temporären Zustand oder beim Auslesen
entstehen, bleibt offen.
[480 geprüfte Messzeilen](benchmarks/keyed-varied-retention.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study varied-retention --binary target/release/examples/memory_copy
```

### Abfragemarker nach wechselnden Zwischeninhalten

Die beim Training verwendete Abfrage enthält einen Marker direkt vor
dem Schlüssel. Diese Auswertung fügt denselben Marker unmittelbar vor
dem erneuten Abruf nach dem Umschreiben ein. Die trainierten Modelle,
Zwischeninhalte und übrigen Abfragen folgen dem vorigen Protokoll.

| Abstand nach Umschreiben | Neuer Wert korrekt ohne / mit Marker | Ganze Sitzung korrekt ohne / mit Marker |
| --- | ---: | ---: |
| 0 | 430 / 414 | 307 / 299 |
| 64 | 359 / 406 | 264 / 295 |
| 256 | 359 / 405 | 260 / 292 |
| 1.024 | 351 / 403 | 255 / 292 |

Jeder Eintrag zählt aus 432 Fällen mit 1.024 Fülltokens vor dem
ersten Abruf beim explizit schlüsseladressierten Modell. Nach 1.024
wechselnden Zwischentokens begann die Ausgabe mit Marker in 16
Fällen mit dem alten Wert und ohne Marker in 30. Bei sofortigem
Abruf sank die Trefferzahl durch den Marker. Die Kontrolle mit
unverändertem Wert erreichte weiterhin 308 vollständige Sitzungen
pro Abstand. Der Effekt zeigt, dass das Abfrageformat einen Teil
der beobachteten Fehler beeinflusst. Die Auswertung erfasst die
Ausgabe und identifiziert den Speicherzustand selbst nicht.
[480 geprüfte Messzeilen](benchmarks/keyed-marked-retention.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study marked-retention --binary target/release/examples/memory_copy
```

### Prüfung des gespeicherten Zustands

Die Sitzungsprobe prüft bei expliziter Schlüsseladressierung die
Assoziationsmatrix unmittelbar nach dem zweiten Schreibzugriff und
erneut vor der Abfrage. Bei Retention 1 müssen alle Koeffizienten
bitgleich bleiben. Der Lauf mit wechselnden Zwischeninhalten und
Abfragemarker bestand die Prüfung für alle 17.280 schlüsseladressierten
Sitzungen über beide Datensplits und reproduzierte die 480
archivierten Messzeilen bytegleich.

Damit lässt sich ein Abbau der gespeicherten Matrix zwischen den
beiden Messpunkten in diesem Versuch ausschließen. Der rekurrente
Zustand kann sich weiterhin ändern und fließt mit dem abgerufenen
Kontext in die Ausgabe ein. Die Prüfung misst die Unverändertheit
der Matrix. Wie vollständig der neue Wert unmittelbar beim Schreiben
in ihr repräsentiert wird, bleibt offen.

### Rekurrenten Zustand vor dem Abruf zurücksetzen

Die Ablation setzt nach den wechselnden Zwischentokens den
rekurrenten Backbone zurück und verarbeitet anschließend den
Abfragemarker und den Schlüssel. Die explizite Assoziationsmatrix
bleibt dabei bis zur Abfrage bitgleich. Gewichte, Schreibzugriff,
Füllsequenz und Abfrageformat entsprechen der vorigen markierten
Probe.

| Abstand nach Umschreiben | Neuer Wert korrekt ohne / mit Reset | Ganze Sitzung korrekt ohne / mit Reset |
| --- | ---: | ---: |
| 0 | 414 / 410 | 299 / 297 |
| 64 | 406 / 410 | 295 / 297 |
| 256 | 405 / 410 | 292 / 297 |
| 1.024 | 403 / 410 | 292 / 297 |

Jeder Eintrag zählt aus 432 Fällen beim explizit schlüsseladressierten
Modell und 1.024 Fülltokens vor dem ersten Abruf. Nach dem Reset
blieben die Abrufzähler über alle getesteten Verzögerungen und Splits
je Seed gleich. In 11 von 432 Fällen begann die Ausgabe trotzdem
mit dem alten Wert. Der kontrollierte Reset isoliert den Beitrag
des fortgesetzten rekurrenten Zustands zum beobachteten
Abstandseffekt. Ein Reset im regulären Sprachmodell könnte
Informationen entfernen, die dort für andere Aufgaben nützlich sind.
[480 geprüfte Messzeilen](benchmarks/keyed-reset-backbone.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study reset-backbone --binary target/release/examples/memory_copy
```

### Abfrage mit ausschließlich gespeicherten Kontextmerkmalen

Die schlüsseladressierte Variante verwendet nur für die zweite
Antwort eine Kontextmischung von 1,0 statt der trainierten 0,75.
Der rekurrente Zustand läuft weiter und die übrigen Abfragen
verwenden die ursprüngliche Mischung. Die drei Vergleichsarme
reproduzierten ihre bisherigen Messzeilen.

Bei 1.024 Fülltokens vor dem ersten Abruf lieferte die Variante
den neuen Wert über alle vier Abstände jeweils 396 von 432 Mal
korrekt. In 25 Fällen begann die Ausgabe mit dem alten Wert.
Vollständig korrekt waren jeweils 280 Sitzungen. Bei der trainierten
Mischung mit Marker waren es nach 1.024 wechselnden Zwischentokens
403 korrekte Abrufe, 16 Ausgaben des alten Werts und 292 vollständige
Sitzungen. Der unveränderte Schreibwert ergab mit beiden Mischungen
jeweils 308 vollständige Sitzungen. In dieser Probe verschwindet
die beobachtete Abstandsabhängigkeit bei Mischung 1,0, während
die Trefferzahl sinkt. Eine gemeinsam mit dem Modell trainierte
Abfragemischung bleibt zu untersuchen.
[480 geprüfte Messzeilen](benchmarks/keyed-memory-only.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study memory-only --binary target/release/examples/memory_copy
```

### Training auf dem Abruf nach dem Umschreiben

Eine Trainingsvariante gibt den ersten Abruf samt korrekter Antwort
als Präfix vor, schreibt anschließend denselben oder einen anderen
Wert und fragt ihn nach vier oder 16 wechselnden Tokens ab. Der
Verlust umfasst je Sequenz den zweiten Wert und das Endtoken. Alle
Arme behalten 192 Updates und 18.432 bewertete Zielübergänge pro Seed.
Die längeren Eingabesequenzen erhöhen den Rechenaufwand gegenüber
dem Training ohne Umschreiben.

| Schlüsseladressiertes Modell | Erster Abruf | Neuer Wert beim zweiten Abruf | Alter Wert beim zweiten Abruf | Ganze Sitzung korrekt |
| --- | ---: | ---: | ---: | ---: |
| Bisheriges Training | 317 | 403 | 16 | 292 |
| Training auf zweitem Abruf | 240 | 432 | 0 | 195 |

Jede Zahl stammt aus 432 Fällen mit 1.024 Fülltokens vor dem
ersten Abruf und 1.024 wechselnden Zwischentokens nach dem
Umschreiben. Der zweite Abruf erreichte auch bei den anderen
getesteten Abständen 432 von 432. Die vollständige Sitzung
verschlechterte sich. Beim Training wurde die korrekte erste
Antwort vorgegeben, während das Modell sie bei der Auswertung
selbst erzeugte. Der Versuch motiviert einen Vergleich mit einer
Mischung aus Erstabruf- und Umschreibtraining bei gleichem
Zieltokenbudget.
[480 geprüfte Messzeilen](benchmarks/keyed-trained-rewrites.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study trained-rewrites --binary target/release/examples/memory_copy
```

### Gemischtes Training auf Erstabruf und Umschreiben

Je 96 Updates überwachen den Erstabruf beziehungsweise den Abruf
nach dem Umschreiben. Beide Aufgaben sehen dieselben Fallbatches
bei beiden Trainingsabständen. Der Audit prüft 9.216 bewertete
Zieltokens je Aufgabe und 18.432 insgesamt. Die Zahl verarbeiteter
Präfixtokens unterscheidet sich zwischen den Trainingsvarianten.

| Training | Erster Abruf | Neuer Wert beim zweiten Abruf | Ganze Sitzung korrekt |
| --- | ---: | ---: | ---: |
| Erstabruf | 317 | 403 | 292 |
| Zweiter Abruf | 240 | 432 | 195 |
| Gemischt | 266 | 432 | 261 |

Gezählt wird unter 432 Fällen mit 1.024 Fülltokens vor dem ersten
Abruf und 1.024 wechselnden Zwischentokens nach dem Umschreiben
beim schlüsseladressierten Modell. Das gemischte Training behielt
die volle Trefferzahl beim zweiten Abruf und verbesserte die
vollständige Sitzung gegenüber ausschließlichem Training auf
dem zweiten Abruf. Bei allen vier getesteten Abständen waren
261 Sitzungen vollständig korrekt. Die Erstabruf-Referenz
erreichte beim längsten Abstand 292 vollständige Sitzungen.
[480 geprüfte Messzeilen](benchmarks/keyed-mixed-training.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study mixed-training --binary target/release/examples/memory_copy
```

### Exaktes Ersetzen explizit adressierter Werte

Die gemeinsame Framework-Variante `NormalizedDelta` teilt die
Korrektur durch `max(1, ||key||²)`. Bei voller Schreibstärke
und einem Einheitsvektor als Schlüssel setzt sie den adressierten
Wert direkt. Mit Retention 1 bleiben orthogonale Adressen
erhalten. Am Übergang der Begrenzung verwendet der Pullback
die Ableitung der konstanten Seite.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/8b8aa5d)

Nur das schlüsseladressierte Modell verwendet die neue Regel,
sowohl beim Training als auch bei der Auswertung. Die drei
Vergleichsarme reproduzierten ihre bisherigen Messzeilen.
Beide Schlüsselvarianten erhielten Erstabruftraining mit 192
Updates und 18.432 Zieltokens pro Seed.

| Schreibregel | Erster Abruf | Neuer Wert beim zweiten Abruf | Alter Wert beim zweiten Abruf | Ganze Sitzung korrekt |
| --- | ---: | ---: | ---: | ---: |
| Delta | 317 | 403 | 16 | 292 |
| NormalizedDelta | 432 | 432 | 0 | 428 |

Gezählt wird unter 432 Fällen mit 1.024 Fülltokens vor dem
ersten Abruf und 1.024 wechselnden Zwischentokens nach dem
Umschreiben. Die vollständigen Sitzungen verteilen sich bei
NormalizedDelta auf 140, 144 und 144 über die drei Seeds.
Bei allen vier getesteten Abständen waren 428 vollständige
Sitzungen korrekt. Die Probe verwendet vorgegebene diskrete
Adressrollen und synthetische Eingaben. Sie misst keinen
Qualitätsgewinn bei freier Textgenerierung.
[480 geprüfte Messzeilen](benchmarks/keyed-exact-write.csv)

```sh
python3 docs/benchmarks/tools/keyed_query_order_audit.py \
  /pfad/zu/results.csv --study exact-write --binary target/release/examples/memory_copy
```

### Normalisierte Schreibregel bei gelernter Adressierung

Die explizite Einheitsvektorprobe zeigte, dass NormalizedDelta
gezieltes Überschreiben ermöglicht. Der nächste Funktionsversuch
verwendet den bestehenden 32-Neuronen-Aufbau mit festen, gemeinsamen
und getrennt gelernten Projektionen. Je Seed ändern sich zwischen
den beiden Läufen ausschließlich die Schreibregel und die daraus
folgende Optimierungsdynamik. Bewertet werden die Einzelabfrage,
kontrastive Abfragepaare und ein Austausch des früher geschriebenen
Werts bei identischer Abfrage. Die Testdaten enthalten die
umgekehrte Schreibreihenfolge und 64 zusätzliche Fülltokens.
Damit lässt sich prüfen, ob der Vorteil bei expliziten Schlüsseln
auch bei gelernten Adressen auftritt.

```sh
cargo build --offline --locked --release --example key_value_recall
target/release/examples/key_value_recall --learned-addresses > delta.csv
target/release/examples/key_value_recall --learned-addresses-normalized > normalized-delta.csv
python3 docs/benchmarks/tools/address_write_rule_report.py delta.csv normalized-delta.csv
```

Bei getrennt gelernten Projektionen und 64 Fülltokens
steigerte NormalizedDelta die Zahl korrekter Einzelabfragen
von 343 auf 580 von 720 in der trainierten Reihenfolge.
Korrekte Abfragepaare stiegen von 80 auf 443 von 744, korrekte
Schreibpaare von 52 auf 132 von 192. Bei umgekehrter
Schreibreihenfolge fielen korrekte Einzelabfragen von 338 auf
311 und korrekte Schreibpaare von 50 auf 8. Alle drei Seeds
gewannen in der trainierten Reihenfolge. Die Seeds 37 und 91
verloren beim Wechsel der Reihenfolge besonders deutlich.
Mit festen oder gemeinsam gelernten Projektionen sank die
Genauigkeit bei beiden Reihenfolgen. Der Delta-Kontrolllauf
reproduzierte alle historischen Messwerte bis auf die Laufzeit.
[Normalisierte Rohdaten](benchmarks/learned-address-normalized-delta.csv) ·
[Gepaarte Auswertung](benchmarks/learned-address-write-rules.tsv)

Im Folgelauf mit NormalizedDelta wechselte die Trainingsreihenfolge
nach jeder Epoche zwischen den beiden bereits evaluierbaren
Reihenfolgen. Trainingsnutzlasten, Initialisierungen, 864 Updates
und 20.736 Zielübergänge pro Seed blieben gleich. Beide
Reihenfolgen wurden auf getrennten Testnutzlasten bewertet.

| Training mit getrennten Projektionen, 64 Fülltokens | Korrekte Einzelabfragen vorwärts / rückwärts | Korrekte Schreibpaare vorwärts / rückwärts |
| --- | ---: | ---: |
| Nur vorwärts | 580 / 311 | 132 / 8 |
| Wechselnde Reihenfolge | 385 / 460 | 64 / 92 |

Pro Richtung gab es 720 Einzelabfragen und 192 Schreibpaare
über die drei Seeds. Wechselndes Training erhöhte die Trefferzahl
in der schwächeren Richtung und senkte den mittleren Verlust über
beide Richtungen von 1,179 auf 0,851 Nats. Die kombinierte
Einzelgenauigkeit fiel von 891 auf 845 von 1.440. Damit
verbesserte sich die Robustheit gegenüber dem geprüften
Reihenfolgewechsel auf Kosten der Spitzengenauigkeit.
Weitere Schreibreihenfolgen bleiben offen.
[Rohdaten](benchmarks/learned-address-normalized-mixed-order.csv)

```sh
target/release/examples/key_value_recall --learned-addresses-normalized-mixed-order > normalized-mixed-order.csv
```

Mit `--held-out-orders` bewertet dieselbe Funktionsprobe zusätzlich
die übrigen 16 der 24 Anordnungen von vier Schreibvorgängen.
Die vorwärts und rückwärts rotierenden Gruppen belegen acht
Anordnungen. Die zusätzlichen Anordnungen verwenden dieselben
Testnutzlasten und 64 Fülltokens, mit jeweils vier Abfragen pro
Anordnung. Der Test hält damit sowohl die Nutzlasten als auch
die Schreibreihenfolgen vom Training getrennt. Das Training und
die bisherigen Auswertungsgruppen bleiben für diesen Vergleich
gleich.

Der Runner startet alle drei Trainingsvarianten und prüft je
Seed und Projektionsart das Trainingsbudget sowie die Zahl der
bewerteten Abfragen. Er schreibt Rohdaten und zwei gepaarte
Berichte in ein neues Verzeichnis.

```sh
cargo build --offline --locked --release --example key_value_recall
python3 docs/benchmarks/tools/address_order_study.py target/release/examples/key_value_recall "$NEW_OUTPUT"
```

| Getrennt gelernte Adressen bei 16 ungesehenen Reihenfolgen | Einzelabfragen korrekt | Abfragepaare korrekt | Schreibpaare korrekt | NLL in Nats |
| --- | ---: | ---: | ---: | ---: |
| Delta | 1.356 / 2.880 | 289 | 202 | 0,964145 |
| NormalizedDelta | 1.438 / 2.880 | 466 | 184 | 1,563661 |
| NormalizedDelta, wechselndes Training | 1.410 / 2.880 | 517 | 194 | 1,065247 |

Unter den ungesehenen Reihenfolgen erzielte NormalizedDelta
mehr korrekte Einzelabfragen und kontrastive Abfragepaare als
Delta. Gleichzeitig stieg der Verlust bei allen drei Seeds.
Wechselndes Training senkte den Verlust in allen drei Seeds
gegenüber NormalizedDelta mit reiner Vorwärtsreihenfolge und
verbesserte beide Paarmetriken im Aggregat. Delta blieb beim
Verlust und bei Schreibpaaren vorn. Die drei Varianten wurden
über je 63 Kombinationen aus Seed, Projektion, Split und
Verzögerung auf vollständige und gleiche Budgets geprüft.
[Schreibregeln](benchmarks/learned-address-held-out-rules.tsv) ·
[Trainingsreihenfolge](benchmarks/learned-address-held-out-mixed-order.tsv)

Lean beweist, dass zwei vollständige NormalizedDelta-Schreibvorgänge
bei orthogonalen Schlüsseln und Retention 1 vertauschbar sind.
Der Satz gilt für feste Schlüssel und Werte. Die Funktionsprobe
verwendet Retention 0,995 und berechnet die Schlüssel aus dem
rekurrenten Zustand. Orthogonalität und Reihenfolgeunabhängigkeit
dieser Schlüssel sind dort offene Eigenschaften.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/6a4e84e)

Die Auswertung mit `--held-out-orders` protokolliert zusätzlich
die Geometrie der vier Schreibschlüssel an den Werttokens.
Der mittlere absolute Kosinus misst die Überlappung
verschiedener Schlüssel innerhalb derselben Sequenz. Der mittlere
Kosinusabstand vergleicht jeden Schlüssel mit dem Schlüssel
für dieselbe Nutzlast und Adresse in der kanonischen
Vorwärtsreihenfolge. Nullschlüssel werden gezählt und aus den
Kosinusmitteln ausgeschlossen. Die beiden Kennzahlen verwenden
nur die Werttoken-Schreibvorgänge. Der Versuch speichert auch
andere Tokenpositionen, deren Schlüssel hier unberücksichtigt
bleiben. Die Diagnose begleitet alle drei Läufe des Runners.

Der Runner schreibt die validierten Schlüsselstatistiken je
Seed, Projektionsart und Schreibreihenfolge in `geometry.tsv`.
Im Delta-Kontrolllauf reproduzierte die ergänzte Diagnose
sämtliche Abrufmetriken über 63 Versuchsbedingungen.

| Getrennt gelernte Projektionen, ungesehene Reihenfolgen | Absoluter Schlüssel-Kosinus, Spanne über Seeds | Abstand desselben Schlüssels, Maximum der Seed-Mittel |
| --- | ---: | ---: |
| Delta | 0,372–0,560 | 0,000002091 |
| NormalizedDelta | 0,699–0,998 | 0,000000934 |
| NormalizedDelta, wechselndes Training | 0,669–0,952 | 0,000000918 |

Pro Seed und Trainingsvariante umfasst diese Gruppe 1.440
Schlüsselpaare innerhalb einer Sequenz und 960 Vergleiche
mit der kanonischen Reihenfolge. Es gab keine Nullschlüssel.
Bei den Werttoken-Schreibvorgängen blieb der jeweilige
Schlüssel bei geänderter Reihenfolge nahezu gleich.
NormalizedDelta erhöhte dagegen die Überlappung
verschiedener Schlüssel in allen drei Seeds. Wechselndes
Training verringerte diese Überlappung in jedem Seed,
während sie über der Delta-Referenz blieb. Die Messung
macht Überlappung zu einem konkreten Kandidaten für die
Interferenz. Sie isoliert deren Ursache noch nicht.
Alle drei Diagnoseläufe reproduzierten alle bisherigen
Abrufmetriken über je 63 Versuchsbedingungen.
[Schlüsselgeometrie](benchmarks/learned-address-key-geometry.tsv)

Der Lean-Satz zur Reihenfolgedifferenz liefert für zwei
feste Schreibvorgänge bei Retention 1 die exakte Differenz
je Speicherkoeffizient als Produkt aus Schlüsselüberlappung
und einem Ausdruck in den ursprünglichen Schreibkorrekturen.
Das Modell im Versuch hat weitere Schreibvorgänge und eine
Retention von 0,995.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/aa4e0bc)

Die folgende Ablation ersetzt bei den vier Werttoken-Schreibvorgängen
die Eingabe der Schlüsselprojektion durch die Backbone-Merkmale des
jeweils unmittelbar vorangehenden Adresstokens. Gespeicherte Werte,
Abfragen, übrige Schreibvorgänge und Modellparameter stammen aus
demselben regulär trainierten Modell. Beide Varianten laufen für
diese Gegenprobe über denselben skalaren Sitzungspfad. Der Vergleich
prüft die Empfindlichkeit gegenüber der Quelle der Schreibschlüssel
bei der Inferenz. Die Schlüsselprojektion wurde für diese geänderte
Eingabe nicht neu trainiert.

```sh
cargo build --offline --locked --release --example key_value_recall
target/release/examples/key_value_recall --learned-addresses-normalized --previous-write-features > address-token-source.csv
```

Bei getrennt gelernten Projektionen fiel die Zahl korrekter
Abfragen auf ungesehenen Reihenfolgen im Eingriff von 1.438
auf 864 von 2.880. Der Verlust stieg von 1,564 auf 3,088 Nats
und die korrekten Schreibpaare fielen von 184 auf 6. Auch
in der ursprünglichen und umgekehrten Reihenfolge gingen
die Einzelabrufe zurück. Alle 27 skalaren Kontrollbedingungen
reproduzierten die Abrufmetriken des gepackten Pfads.
Der negative Befund betrifft den Austausch zur Inferenzzeit
bei unveränderter trainierter Projektion. Ein Training
mit Adresstoken als Schlüsselquelle ist eine eigene Hypothese.
Die wiederholte Auswertung misst zusätzlich die Schlüsselgeometrie
in beiden Armen.
[Gepaarte Auswertung](benchmarks/learned-address-token-source.tsv)

```sh
python3 docs/benchmarks/tools/address_token_source_report.py address-token-source.csv
```

Die Geometriemessung reproduzierte alle Abrufmetriken des Eingriffs.
Bei getrennten Projektionen und ungesehenen Reihenfolgen senkte
der Adresstoken-Eingriff den mittleren absoluten Schlüssel-Kosinus
bei Seed 37 von 0,998 auf 0,501 und bei Seed 91 von 0,983 auf
0,592. Bei Seed 11 stieg er von 0,699 auf 0,872. Gleichzeitig
stieg der mittlere Kosinusabstand desselben Schlüssels bei
geänderter Reihenfolge in allen drei Seeds. Der Verlust stieg
auch in den Seeds mit verringerter Überlappung. Die Verringerung
der Überlappung allein reichte bei der unveränderten Projektion
daher für bessere Abrufe nicht aus.
[Schlüsselgeometrie des Eingriffs](benchmarks/learned-address-token-geometry.tsv)

Der Folgelauf trainiert dieselbe Architektur von Anfang an mit
Adresstoken-Schlüsseln an den vier Wertpositionen. Die Werte und
Abfragen verwenden weiterhin die Merkmale des aktuellen Tokens.
Beim Rückwärtslauf erreicht der Gradient des Schreibschlüssels
den vorangehenden Backboneschritt. Geteilte Projektionsparameter
erhalten weiterhin die Gradienten beider Rollen. Numerische
Differenzen prüfen die Adresskoeffizienten für gemeinsame
und getrennte Projektionen. Trainingsnutzlasten, Initialisierungen,
Updates und überwachte Zielübergänge entsprechen der bestehenden
NormalizedDelta-Referenz.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-previous-write-features > trained-address-token-source.csv
```

| Getrennt gelernte Projektionen, 64 Fülltokens, ungesehene Reihenfolgen | Einzelabfragen | Abfragepaare | Schreibpaare | NLL in Nats |
| --- | ---: | ---: | ---: | ---: |
| Werttoken-Schlüssel trainiert und ausgewertet | 1.438 / 2.880 | 466 / 2.976 | 184 / 768 | 1,563661 |
| Adresstoken-Schlüssel trainiert und ausgewertet | 2.880 / 2.880 | 2.976 / 2.976 | 768 / 768 | 0,007191 |

Jeder der drei Seeds erreichte mit der getrennten,
auf Adresstokens trainierten Projektion 960 von 960
korrekten Abrufen auf den 16 ungesehenen Reihenfolgen.
Der mittlere absolute Schreibschlüssel-Kosinus lag
zwischen 0,029 und 0,040. Feste und gemeinsam gelernte
Projektionen blieben bei 1.056 von 2.880 korrekten Abrufen.
Die Trainingsbudgets waren über beide Quellen gleich.
Der Aufbau kennt die Positionen, an denen er das zuvor
gesehene Adresstoken als Schlüsselquelle nutzen soll.
Diese Positionswahl wurde vorgegeben. Die Adressvektoren
selbst wurden gelernt.
[Rohdaten](benchmarks/learned-address-trained-source.csv) ·
[Gepaarte Auswertung](benchmarks/learned-address-trained-source.tsv)

Mit `--long-recall` werden die ungesehenen Reihenfolgen
zusätzlich bei 256 und 1.024 Fülltokens geprüft. Beide Arme
verwenden dabei die Schlüsselquelle, auf der sie trainiert
wurden. Daten und Modellkonfiguration des Trainings bleiben
gleich.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --previous-write-features --long-recall > value.csv
target/release/examples/key_value_recall --learned-addresses-normalized --train-previous-write-features --long-recall > address.csv
python3 docs/benchmarks/tools/address_token_source_report.py value.csv --trained-address-source address.csv --long-recall
```

Zwei zusätzliche Langkontextproben behalten das Training
und die Auswertung bei 64 Fülltokens bei. Bei 256 und 1.024
Fülltokens wechselt `--long-recall-varied` die vier bekannten
Adresssymbole zyklisch durch. Der ursprüngliche Marker und die
eigentliche Abfrage bleiben erhalten. Die stärkere Ablenkung
kann sowohl den Backbone-Zustand als auch den Gedächtnisinhalt
beeinflussen. `--long-recall-hold` behält die wiederholten
Fülltokens und überspringt deren Schreibvorgänge über die
vorhandene Vokabularmaske. Die Fülltokens durchlaufen weiterhin
die neuronale Dynamik. Da Marker und Fülltoken dasselbe Symbol
verwenden, ist auch der letzte Markerschreibvorgang unterdrückt.
Die Probe prüft gemeinsam den Einfluss der durch dieses Symbol
ausgelösten Schreibvorgänge und Retentionsschritte.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-previous-write-features --long-recall-varied > varied.csv
target/release/examples/key_value_recall --learned-addresses-normalized --train-previous-write-features --long-recall-hold > hold.csv
python3 docs/benchmarks/tools/address_token_source_report.py address.csv --filler-control varied.csv
python3 docs/benchmarks/tools/address_token_source_report.py address.csv --filler-control hold.csv
```

Im abgeschlossenen Adresstoken-Arm mit wiederholtem Fülltoken
lieferten getrennt gelernte Projektionen nach 256 Fülltokens
weiterhin 2.880 von 2.880 korrekte Abrufe und 768 von 768
korrekte Schreibpaare. Nach 1.024 Fülltokens waren es
912 von 2.880 Abrufen und kein korrektes Schreibpaar.
Alle drei Seeds erreichten dort jeweils 304 von 960
Einzelabrufen. Das zeigt eine Grenze bei wiederholten,
weiterhin schreibenden Fülltokens. Die Vergleichsarme
prüfen die Rolle der Schreibvorgänge und die Belastung durch
wechselnde Distraktoren.
[Rohdaten](benchmarks/learned-address-trained-long-recall.csv)

Die Maske für Füllsymbol und Marker stellte bei getrennten
Projektionen den Abruf nach 1.024 Fülltokens in allen drei
Seeds wieder her. Statt 912 von 2.880 waren 2.880 von 2.880
Einzelabrufen korrekt. Statt null waren alle 768
kontrastiven Schreibpaare korrekt. Die Backbone-Eingabe
war dieselbe. Der Eingriff überspringt sowohl die
Gedächtniskorrektur als auch den Retentionsschritt der
maskierten Schreibvorgänge.
[Gepaarte Auswertung](benchmarks/learned-address-filler-hold.tsv)

Lean bestätigt für einen festen Queryvektor und eine Folge
dazu orthogonaler Schreibschlüssel, dass jeder Schreibschritt
den gelesenen Wert mit seiner effektiven Retention multipliziert.
Bei Gatewert `g` und Retention `r` ist der Faktor
`(1 - g) + g * r`. Über mehrere Schreibschritte ergibt sich
das Produkt der Faktoren. Bei vollständigen Schreibvorgängen
mit Retention 0,995 sind es rechnerisch rund 27,7 % nach 256
und 0,59 % nach 1.024 Schritten. Diese Werte betreffen den
orthogonalen Idealzustand. Die experimentellen Schlüssel
können zusätzlich interferieren.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/7f12d9d)

Die nächste Gegenprobe vergleicht ein festes Schreibgate
mit einem aus dem Abrufverlust gelernten Gate. Beide
beginnen bei Schreibstärke 0,9, verwenden dieselben
Adressmerkmale und haben gleich viele Gatekoeffizienten.
Nur die lernende Variante aktualisiert die Gatekoeffizienten
mit SGD und Lernrate 0,3. Zieltokenbudget und Initialisierung
der übrigen Parameter sind gleich. Das Gate erhält keine
vorgegebene Fülltokenmaske. Die Auswertung protokolliert
die mittlere Gateöffnung am ersten Werttoken und am
ersten und letzten Fülltoken der kanonischen Testreihenfolge.

```sh
cargo build --offline --locked --release --example key_value_recall
target/release/examples/key_value_recall --learned-addresses-normalized --train-fixed-write-gate --long-recall > fixed.csv
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate --long-recall > learned.csv
python3 docs/benchmarks/tools/address_token_source_report.py fixed.csv --gate-control learned.csv
```

Der vollständige Vergleich mit Werttoken-Training bestätigt
den Vorteil der trainierten Adresstoken-Schlüssel nach 256
wiederholten Fülltokens bei getrennten Projektionen
(2.880 gegenüber 1.184 korrekten Abrufen).
Nach 1.024 Fülltokens waren es 912 gegenüber 842 und mit
beiden Varianten null korrekte Schreibpaare.
[Gepaarte Auswertung](benchmarks/learned-address-long-source-comparison.tsv)

Der Gate-Runner reproduziert die feste und die gelernte
Variante, vergleicht identische Zielbudgets und prüft die
Öffnung des festen Gates bei 0,9. Er schreibt Rohdaten,
gepaarte Kurz- und Langkontextberichte und einen Bericht mit
den Gateöffnungen. Mit `--varied` verwendet der lange
Testabschnitt zyklisch wechselnde Adresssymbole. Die
Trainingsdaten bleiben auch in dieser Einstellung gleich.

```sh
python3 docs/benchmarks/tools/address_gate_study.py target/release/examples/key_value_recall "$NEW_OUTPUT" --varied
```

Die wechselnden Adresssymbole belasteten den Abruf bereits
bei 256 Fülltokens. Mit getrennten Projektionen und ohne
gelerntes Gate fielen die korrekten Abrufe dort von 2.880
auf 864 von 2.880 und die korrekten Schreibpaare von
768 auf null. Bei 1.024 Fülltokens blieben es 864 korrekte
Abrufe. Die zyklisch wechselnden Adresssymbole stammen
aus dem bekannten Vokabular.
[Gepaarte Auswertung](benchmarks/learned-address-filler-varied.tsv)

Ein weiterer Lauf verwendet für das gelernte Gate in sechs
der zwölf Epochen wechselnde Adresssymbole statt des
wiederholten Fülltokens bei Trainingsbeispielen mit 16
Füllpositionen. Die Beispiele ohne Füllpositionen, die Zahl
der Eingabetokens, die bewerteten Ziele und die übrigen
Trainingsparameter bleiben gleich. Die Probe prüft den
Transfer desselben Gate-Mechanismus auf längere wechselnde
Störsequenzen.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate-mixed-fillers --long-recall-varied > mixed.csv
python3 docs/benchmarks/tools/address_token_source_report.py learned.csv --curriculum-control mixed.csv
```

Bei wiederholtem Fülltoken und 1.024 Positionen stiegen die
korrekten Abrufe mit getrennten Projektionen durch das
gelernte Gate von 896 auf 2.002 von 2.880. Die korrekten
Schreibpaare stiegen von null auf 438 von 768. Der Vorteil
verteilte sich ungleich über die Seeds. Die mittlere
Gateöffnung am letzten Fülltoken lag bei 0,089 für Seed 11,
bei 0,418 für Seed 37 und bei 0,999 für Seed 91.
Die korrekten Einzelabrufe lagen entsprechend bei 960,
738 und 304 von je 960. Damit reproduziert das gelernte
Gate den vollen Effekt der Maske bisher nur in einem Seed.
[Langkontextvergleich](benchmarks/learned-address-write-gate-long.tsv) ·
[Gateöffnungen](benchmarks/learned-address-write-gate-openings.tsv)

| Getrennte Projektionen bei 1.024 wechselnden Distraktoren | Einzelabrufe | Schreibpaare | NLL in Nats |
| --- | ---: | ---: | ---: |
| Festes Gate, wiederholte Fülltokens im Training | 768 / 2.880 | 0 / 768 | 2,183930 |
| Gelerntes Gate, wiederholte Fülltokens im Training | 864 / 2.880 | 0 / 768 | 2,469604 |
| Gelerntes Gate, gemischte Fülltokens im Training | 1.424 / 2.880 | 124 / 768 | 1,065118 |

Mit gemischten Fülltokens im Training verbesserte sich die
Einzelgenauigkeit nach 1.024 Positionen bei allen drei Seeds.
Bei 256 Positionen stieg sie von 864 auf 2.317 von 2.880.
Das gemischte Training stellt bei langen Störsequenzen
einen Teil des Abrufs wieder her. Eine vollständige
Stabilisierung über alle Seeds steht aus.
[Festes und gelerntes Gate](benchmarks/learned-address-write-gate-varied.tsv) ·
[Gemischte Trainingsdaten](benchmarks/learned-address-write-gate-curriculum.tsv)

Die nächste Probe verlängert in beiden Trainingsarmen
die zweite Fülllänge von 16 auf 64. Einer verwendet
ausschließlich wiederholte Fülltokens, der andere mischt
wechselnde Adresssymbole in sechs Epochen ein.
Trainingsfenster, Zielbudgets, Eingabelängen und Auswertung
sind zwischen diesen beiden Armen gleich.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate --long-recall-varied --extended-gate-training > repeated64.csv
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate-mixed-fillers --long-recall-varied --extended-gate-training > mixed64.csv
python3 docs/benchmarks/tools/address_token_source_report.py repeated64.csv --curriculum-control mixed64.csv
```

Der Lean-Beweis begrenzt das Produkt effektiver
Retentionsfaktoren durch `exp(-(1 - r) * sum(g))`,
wobei `sum(g)` die aufsummierte Gateöffnung bezeichnet.
Für orthogonale Schreibschlüssel begrenzt dieser Faktor
direkt den Anteil eines erhaltenen Lesewerts.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/b249dfe)

Die skalare Abrufprobe verwendet für unbewertete Präfixtokens
jetzt ausschließlich Backbone-Ausführung und Gedächtnisschreiben.
Sie überspringt dort die beiden Vokabularprojektionen und den
Gedächtnislesezugriff, deren Ergebnisse vor der ersten
bewerteten Position verworfen wurden. Ein Rust-Test vergleicht
den Verlust und die unmittelbar anschließende Vorhersage
bei ausgewählten Adresstoken-Schlüsseln exakt mit dem
vollständigen Ausführungspfad. Der Geschwindigkeitsgewinn
muss separat gemessen werden.

Der vollständige A/B-Lauf der skalaren Abrufprobe mit
Adresstoken-Eingriff reproduzierte alle Verlust-, Abruf-
und Geometriedaten in 117 Versuchsbedingungen exakt.
Die normale Suffixauswertung projizierter assoziativer
Sitzungen nutzt jetzt denselben Präfixpfad. Die deklarative
skalare Suffixauswertung führt weiterhin den vollständigen
Kontextplan aus und berechnet die Vokabularprojektion erst
an den bewerteten Positionen. Damit bleiben auch bei
verschachtelten Plänen alle Zustandsübergänge und
Profilereignisse erhalten.

Der Gate-Runner kann auch den Vergleich mit gemischten
Trainingsdistraktoren vollständig starten und auswerten.
`--curriculum` vergleicht zwei lernbare Gates.
`--extended` setzt für beide Arme die längere
Trainingsverzögerung auf 64. Das Auswertungsskript prüft dann
die Werte beider Gates gegen den zulässigen Bereich
und protokolliert sie je Seed. Ein weiterer Gradiententest
prüft per zentraler Differenz, dass der verschobene
Schreibschlüssel seine Merkmalsgradienten an das frühere
Token weitergibt und die Gradienten von Wert und Abfrage
beim aktuellen Token ankommen. Geprüft werden gemeinsame
und getrennte Projektionen.

```sh
python3 docs/benchmarks/tools/address_gate_study.py target/release/examples/key_value_recall "$NEW_OUTPUT" --varied --curriculum --extended
```

| Getrennte Projektionen bei 1.024 wechselnden Distraktoren | Einzelabrufe | Schreibpaare | NLL in Nats |
| --- | ---: | ---: | ---: |
| 64 Trainingspositionen, wiederholte Fülltokens | 832 / 2.880 | 0 / 768 | 2,648689 |
| 64 Trainingspositionen, gemischte Fülltokens | 964 / 2.880 | 0 / 768 | 1,216628 |
| 16 Trainingspositionen, gemischte Fülltokens | 1.424 / 2.880 | 124 / 768 | 1,065118 |

Bei 64 Trainingspositionen reduzierte die Mischung den Verlust
gegenüber der gleich langen Wiederholung deutlich. Der kürzere
gemischte Lauf war jedoch bei 256 und 1.024 Testpositionen besser.
Bei 256 wechselnden Distraktoren fielen die korrekten Abrufe
durch die Verlängerung des gemischten Trainings von 2.317 auf 1.589.
Die Lernraten und die Zahl bewerteter Zieltokens blieben
gleich. Längere Eingabesequenzen erhöhen den Rechenaufwand.
Der Vergleich liefert für diese Konfiguration keinen Vorteil
einer bloßen Verlängerung des Trainingsabstands.
[Vergleich bei 64 Trainingspositionen](benchmarks/learned-address-gate-extended.tsv) ·
[Vergleich der Trainingsabstände](benchmarks/learned-address-gate-training-delay.tsv)

Eine zusätzliche Probe prüft das kürzere gemischte Training
auf einer ungesehenen Abfolge der Adresssymbole. Der bisherige
zyklische Distraktor wird in jedem Viererblock mit festem Seed
neu permutiert. Beide Varianten sehen dieselben Symbole mit
denselben Häufigkeiten, haben eine für alle Nutzlasten gemeinsame
Distraktorfolge und dieselben Abfragen. Diese Probe misst
den Einfluss der Distraktorreihenfolge beim Abruf.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate-mixed-fillers --long-recall-shuffled > shuffled.csv
```

Der blockweise permutierte Distraktor verringerte bei
identischen Symbolhäufigkeiten die Abrufe mit getrennten
Projektionen nach 256 Positionen von 2.317 auf 1.510
und nach 1.024 Positionen von 1.424 auf 997 von 2.880.
Bei 1.024 Positionen fielen die korrekten Schreibpaare
von 124 auf 86 von 768. Alle 64-Token-Kontrollen und
kürzeren Bedingungen reproduzierten ihre bisherigen
Abruf- und Geometriedaten exakt. Der Befund gilt für
eine gemeinsame permutierte Distraktorfolge mit festem
Seed und zeigt, dass die Übertragung auch von der
Folge der Distraktorsymbole abhängt.
[Gepaarte Auswertung](benchmarks/learned-address-gate-shuffled.tsv)

Der Folgelauf variiert die Distraktorreihenfolge schon
im kurzen Training. In denselben sechs von zwölf
Epochen wie beim zyklisch gemischten Training
permutiert er jeden Viererblock. Jede dieser Epochen
verwendet einen eigenen reproduzierbaren Seed und der
Langkontexttest einen davon getrennten Seed. Pro Block
bleibt die Zahl jedes Adresssymbols gleich. Zwischen den
Vergleichsarmen ändern sich weder Sequenzlängen noch
Trainingsziele, Schreibpositionen oder Langkontexttest.
So lässt sich der Beitrag der Trainingsreihenfolge
gegen die bestehende zyklische Referenz prüfen.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate-shuffled-fillers --long-recall-shuffled > shuffled-training.csv
python3 docs/benchmarks/tools/address_token_source_report.py shuffled.csv --shuffle-training-control shuffled-training.csv
```

Bei neu gemischten Distraktorfolgen veränderte das permutierte
Training den 1.024-Token-Abruf mit getrennten Projektionen
von 997 auf 1.086 korrekte Einzelabfragen. Die Zahl korrekter
Schreibpaare fiel von 86 auf 82. Der Verlust sank von 1,262
auf 1,194 Nats. Die gemeinsame Projektion erzielte in diesem
Test mit beiden Trainingsreihenfolgen deutlich mehr Abrufe
als die getrennte (2.006 beziehungsweise 2.015 von 2.880)
und in beiden Fällen 512 von 768 korrekte Schreibpaare.
Der Vorteil getrennter Projektionen im Kurztest überträgt
sich damit nicht automatisch auf diesen Langzeittest mit
Störsequenzen.
[Gepaarte Auswertung](benchmarks/learned-address-gate-shuffled-training.tsv)

Die nächste Ablation verwendet das zyklisch gemischte
Training und setzt die Retention nur in der langen
Auswertung auf 1. Dadurch entfällt die direkte Abschwächung
durch den Retentionsfaktor. Die Delta-Korrekturen der
Schreibvorgänge bleiben aktiv und verwenden die geänderte
Retention. Die Probe ändert weder die Abfragen noch die
Gateparameter. Sie prüft, wie weit sich der beobachtete
Verlust durch das Entfernen der Abschwächung beheben lässt.

```sh
target/release/examples/key_value_recall --learned-addresses-normalized --train-learned-write-gate-mixed-fillers --long-recall-shuffled --unit-retention > unit.csv
python3 docs/benchmarks/tools/address_token_source_report.py shuffled.csv --retention-control unit.csv
```

Bei neu gemischten Distraktoren und 1.024 Fülltokens
steigerte Retention 1 die korrekten Abrufe mit getrennten
Projektionen von 997 auf 1.201 von 2.880 und die
korrekten Schreibpaare von 86 auf 118 von 768.
Mit gemeinsamer Projektion änderten sich die Einzelabrufe
von 2.006 auf 2.008 und die Schreibpaare blieben bei
512 von 768. Das Entfernen der direkten Abschwächung
hilft somit in diesem Versuch bei getrennter Adressierung,
während ein großer Teil der Abruffehler bestehen bleibt.
[Gepaarte Auswertung](benchmarks/learned-address-gate-unit-retention.tsv)
