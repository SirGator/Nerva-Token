# Architekturvergleich auf einer Zeichen-Kopieraufgabe

Der kontinuierliche NERVA-Backbone blieb bei nahezu gleicher Parameterzahl
in allen drei Seeds hinter dem kleinen Transformer zurück. Die Unterschiede
waren beim Kopierteil nach 400 Updates am größten.

| Updates | Modell | Parameter | Testverlust | Kopierverlust | Training in s | Testtokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 60 | NERVA zyklisch | 646 | 1,3241 | 1,2243 | 1,529 | 41.365 |
| 60 | Transformer | 644 | 1,0142 | 0,6200 | 0,026 | 2.265.008 |
| 400 | NERVA zyklisch | 646 | 1,3309 | 1,2071 | 10,754 | 40.328 |
| 400 | Transformer | 644 | 0,5764 | 0,0011 | 0,184 | 2.243.898 |

Die Tabelle zeigt Mittelwerte über die Seeds 7, 19 und 41. Der mit
Add-One geglättete Bigramm-Referenzwert beträgt 1,3436 auf dem Testsplit.
Die Einzelmessungen stehen in den [Daten für 60 Updates](architecture-copy.csv)
und den [Daten für 400 Updates](architecture-copy-long.csv).

## Versuchsaufbau

- Vier Zeichen aus `a`, `b`, `c` stehen vor dem Trenner `|`. Danach folgen
  dieselben vier Zeichen. Alle 81 Muster werden einmal erzeugt. Der feste
  Split mit Seed 20261220 enthält 60 Trainings- und 21 andere Testsequenzen.
- Beide Modelle minimieren die Kreuzentropie für jedes nächste Zeichen.
  Der Testverlust mittelt über alle Vorhersagen. Der Kopierverlust mittelt
  nur über die Positionen nach dem Trenner. Beide Größen verwenden
  Teacher Forcing und sind in Nats pro Zeichen angegeben.
- NERVA nutzt 44 Neuronen, vier interne Schritte, einen Fan-out von höchstens
  vier je Verbindungstyp und eine Tanh-Dynamik mit Memory-Faktor 0,3 vor dem
  Training. Die Kalibrierung verwendet einen externen Amplitudengrenzwert von
  0,9 und einen anfänglichen Gain-Grenzwert von 0,95. Die Basislernrate ist
  0,003 für den Backbone und 0,01 für Embedding und Readout.
- Der Transformer nutzt einen Pre-Norm-Block mit einem kausalen
  Attention-Head, RoPE, RMSNorm und einem ReLU-Feedforward-Netz.
  Die Zustandsbreite beträgt 8, die Feedforward-Breite 20. AdamW verwendet
  eine Lernrate von 0,003. Die Referenz verwendet die Tensoroperationen
  für Attention, Normalisierung und Positionierung aus dem Framework.
- Ein Update sieht bei beiden Modellen den kompletten Trainingssplit. Das
  Experiment verwendet feste Lernraten ohne Hyperparametersuche. Für den
  Testdurchsatz wird derselbe Testsplit zehnmal ausgewertet. Der
  Transformer wertet dabei alle Positionen einer Sequenz gemeinsam aus.
  NERVA verarbeitet die Zeichen nacheinander. Die Zeiten messen diese
  Implementierungen und schließen den Modellaufbau aus.
- Umgebung der Messung war Linux x86-64 auf einem AMD Ryzen 9 7900X mit
  Rust 1.100.1, Release-Build und CPU-Ausführung ohne parallele Batch-Worker.

## Reproduktion

~~~bash
cargo run --offline --locked --release --example compare -- 60
cargo run --offline --locked --release --example compare -- 400
cargo test --offline --locked --example compare
~~~

Die Referenz prüft Ableitungen für Embedding, Q/K/V, Attention-Projektion,
Feedforward-Schichten und Readout gegen finite Differenzen.

## Rückwärtslauf über die ganze Sequenz

Das Zusatzexperiment wechselt bei identischer Architektur,
Initialisierung, Kalibrierung, Datenteilung und Lernrate vom tokenweisen
Rückwärtslauf auf BPTT über die ganze Sequenz. Nach 400 Updates sinkt
der mittlere Testverlust von 1,3309 auf 1,1335 und der Kopierverlust von
1,2071 auf 1,1584. Alle drei Seeds zeigen dieselbe Richtung. Der
Transformer erreicht im gleichen Lauf 0,5764 beziehungsweise 0,0011.
Der längere Rückwärtspfad hilft bei der Testvorhersage, während ein
deutlicher Abstand beim Kopieren bestehen bleibt.

~~~bash
cargo run --offline --locked --release --example compare -- 400 sequence
~~~

Die [Einzelmessungen des Zusatzexperiments](architecture-copy-sequence-bptt.csv)
enthalten die vollständigen Trainings- und Testwerte.

## Drei Parameterbudgets

Ein weiterer Lauf verwendet `TokenModel::from_size_with_seed` mit vier
Schichten, Grad 8, vier internen Schritten und einem Kontext von neun
Zeichen. NERVA trainiert über ganze Sequenzen mit den Standardlernraten
0,0001 (Backbone) und 0,02 (Embedding und Readout). Der Transformer
verwendet wieder 0,003. Beide sehen denselben Split für je 60 Updates.
Die Lernraten wurden in diesem Versuch nicht abgestimmt.

| NERVA-Neuronen | Parameter NERVA / Transformer | Testverlust NERVA / Transformer | Kopierverlust NERVA / Transformer |
| ---: | ---: | ---: | ---: |
| 24 | 250 / 252 | 1,3336 / 1,3328 | 1,2288 / 1,2058 |
| 48 | 490 / 484 | 1,3271 / 1,1533 | 1,2289 / 0,8713 |
| 96 | 970 / 964 | 1,3291 / 0,8551 | 1,2323 / 0,2942 |

Über diese drei Größen bleibt der Kopierverlust von NERVA nahezu konstant,
während er beim Transformer sinkt. Die [CSV-Daten](architecture-copy-ladder.csv)
enthalten die Einzelmessungen aller drei Seeds.

~~~bash
cargo run --offline --locked --release --example compare -- 60 ladder
~~~

## Aussagebereich

Die Ergebnisse sprechen auf dieser Kopieraufgabe gegen einen Qualitäts-
oder Durchsatzvorteil der getesteten NERVA-Konfiguration. Alle Läufe verwenden denselben festen Split kurzer synthetischer Sequenzen.
Für Aussagen zur langfristigen Skalierung fehlen größere Sprachkorpora und
Vergleiche bei gleicher erreichter Qualität. Ein Vergleich zielführender Gedächtnisvarianten müsste
Gates und den langsamen Zustand auf einem separaten Validierungssplit
auswählen, bevor erneut auf den Testdaten gemessen wird.

## Abruf nach einer variablen Verzögerung

`delayed-copy` verwendet dieselben 60 Trainings- und 21 Testfolgen
wie der Kopierpilot. Zwischen vier Nutzzeichen und der Zielkopie
liegen das Trennzeichen und zusätzlich null, 16 oder 64 Schritte
mit demselben Symbol. Die zugrunde liegenden Nutzzeichen bleiben
zwischen den Verzögerungen und den Architekturen identisch.
Beide Modelle trainieren 60 Updates mit Verlust über alle
Positionen. Bei längeren Verzögerungen erhalten die leicht
vorhersagbaren Füllzeichen dadurch mehr Gewicht im Training.
Die Hauptmessgröße mittelt Testverlust über genau die vier
Zeichen der Kopie. Sie verwendet Teacher Forcing.

NERVA nutzt 96 Neuronen und vollständiges Sequenz-BPTT. Die
Transformer-Breite wird wie im bisherigen Pilot der Parameterzahl
angeglichen. Die Messung läuft auf einem logischen CPU-Kern.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for delay in 0 16 64
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 60 delayed-copy "$delay"
done
~~~

Mittelwerte aus drei Seeds. Pro Zelle stehen NERVA und Transformer in dieser Reihenfolge.

| Zusätzliche Verzögerung | Kopierverlust | Trainingszeit in s |
| ---: | ---: | ---: |
| 0 | 1,2323 / 0,2942 | 1,749 / 0,033 |
| 16 | 1,9398 / 1,9369 | 5,370 / 0,104 |
| 64 | 2,3121 / 2,4154 | 16,076 / 0,429 |

Der Kopierverlust stieg mit der Verzögerung bei beiden Modellen.
Bei Verzögerung 16 lagen die Mittelwerte nahe beieinander. Bei
Verzögerung 64 lagen beide über dem Verlust von rund 1,099 Nats,
den eine Gleichverteilung über die drei bekannten Nutzzeichen
erzielt. Der geringere NERVA-Mittelwert bei dieser Verzögerung
belegt daher keinen zuverlässigen Abruf. Die
[18 Einzelmessungen](architecture-delayed-copy.csv) enthalten
auch den Verlust über die gesamte Sequenz. Dieser umfasst die
leichten Füllzeichen und ist separat vom Kopierverlust zu lesen.

## Abruftraining mit Verlust nur auf der Kopie

`delayed-copy-suffix` hält Graphgröße, Transformer, Seed, Datensplit,
Lernraten und 60 Updates aus dem vorherigen Versuch fest. Der
Verlust wird beim Training nur für die vier Zeichen der Kopie
berechnet. Das Präfix einschließlich Füllzeichen bleibt im
Vorwärtskontext und kann über BPTT beziehungsweise Attention
Gradienten von den späteren Zielen erhalten. Die Testauswertung
bleibt identisch. Für beide Varianten ist der Verlust über alle
Zeichen in der CSV eine Auswertungsmessung. Die Hauptmessgröße
ist der Verlust auf den vier Kopierzeichen.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for delay in 16 64
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 60 delayed-copy-suffix "$delay"
done
~~~

Mittlerer Kopierverlust aus drei Seeds in Nats pro Zeichen.

| Zusätzliche Verzögerung | Modell | Alle Ziele | Nur Kopierziele |
| ---: | --- | ---: | ---: |
| 16 | NERVA | 1,9398 | 1,1240 |
| 16 | Transformer | 1,9369 | 0,7250 |
| 64 | NERVA | 2,3121 | 1,1240 |
| 64 | Transformer | 2,4154 | 0,9704 |

Die Begrenzung auf Kopierziele senkte den Kopierverlust in beiden
Modellen. Der Transformer unterschritt bei beiden Verzögerungen den
Gleichverteilungswert von rund 1,099 Nats. NERVA blieb mit rund
1,124 Nats leicht darüber. Der Versuch zeigt den Einfluss der
Gewichtung der Verlustterme bei gleicher Aufgabe und gleicher
Anzahl Updates. Die [zwölf Einzelmessungen](architecture-delayed-copy-suffix.csv)
enthalten die gepaarten Werte je Seed.

## Kausale Readout-Attention beim verzögerten Abruf

`delayed-copy-attention` nutzt dieselbe Aufgabe mit 64 zusätzlichen
Schritten und ausschließlich den Kopierzielen im Trainingsverlust.
Verglichen werden der bisherige Readout, kausale Readout-Attention
mit Fenster 72 und der kausale Transformer. Die Attention mischt
aktuelles Readout und Kontext zu gleichen Teilen und nutzt RoPE
mit Basis 10.000. NERVAs Attention ist parameterfrei. Das
Trainingsbudget beträgt je Seed 24 Updates. Der Kontext eines
Kopierzeichens enthält alle vorherigen Readouts einschließlich
der ursprünglichen Nutzzeichen. Die Transformer-Referenz ist
bei beiden Befehlen identisch.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for mode in delayed-copy-suffix delayed-copy-attention
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 24 "$mode" 64
done
~~~

Mittlerer Kopierverlust aus drei Seeds in Nats pro Zeichen.

| Variante | Kopierverlust |
| --- | ---: |
| NERVA ohne Attention | 1,119610 |
| Transformer | 1,119613 |
| NERVA mit Attention | 1,120016 |

Die Readout-Attention brachte in diesem Versuch keinen messbaren
Vorteil beim mittleren Kopierverlust. Alle drei Varianten lagen
nach 24 Updates nahe beieinander und oberhalb der Gleichverteilung
über die drei Nutzzeichen. Die Transformer-Resultate stimmten
in beiden Läufen auf sechs Dezimalstellen überein. Die
[zwölf Einzelmessungen](architecture-delayed-copy-attention.csv)
enthalten die vollständigen Verluste und Laufzeiten.

### Lernbare diagonale Readout-Projektionen

Der Folgeversuch verwendet denselben Split, dieselben drei Seeds,
24 Updates und dasselbe Attention-Fenster. Jede der 24
Readout-Dimensionen erhält einen lernbaren Faktor pro Query, Key
und Value. Alle 72 Faktoren starten bei 1. Für diese Modellgröße
wählt der Parameterabgleich einen Transformer mit Breite 10 und
Feedforward-Breite 28.

~~~bash
taskset -c 0 Nerva_Tokens/target/release/examples/compare 24 delayed-copy-learned-attention 64
~~~

| Variante | Parameter | Mittlerer Kopierverlust in Nats pro Zeichen |
| --- | ---: | ---: |
| NERVA ohne Attention | 970 | 1,119610 |
| NERVA mit parameterfreier Attention | 970 | 1,120016 |
| NERVA mit lernbaren diagonalen Projektionen | 1.042 | 1,120020 |
| Transformer mit angeglichener Parameterzahl | 1.044 | 1,120193 |

Die lernbaren Faktoren verbesserten den Kopierverlust nach 24
Updates nicht. Die [sechs Einzelmessungen](architecture-delayed-copy-learned-attention.csv)
dokumentieren den Lauf mit zusätzlicher Projektionskapazität.

### Längeres Training mit 96 Updates

Für alle drei NERVA-Varianten wurden der Kopiersplit mit Verzögerung
64, das Fenster 72 bei den Attention-Varianten und die Seeds 7, 19
und 41 beibehalten. Die drei Läufe verwendeten denselben Release-Build
und je einen logischen CPU-Kern eines Ryzen 9 7900X. Die Laufzeiten
sind unter gleichzeitiger Ausführung erhoben.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-suffix 64 &
taskset -c 2 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-attention 64 &
taskset -c 4 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-learned-attention 64 &
wait
~~~

| Variante | Parameter | Mittlerer Kopierverlust in Nats pro Zeichen |
| --- | ---: | ---: |
| NERVA ohne Attention | 970 | 1,131443 |
| NERVA mit parameterfreier Attention | 970 | 1,129115 |
| NERVA mit lernbaren diagonalen Projektionen | 1.042 | 1,129113 |
| Transformer zu den ersten beiden Varianten | 964 | 0,593706 |
| Transformer zur Variante mit lernbaren Projektionen | 1.044 | 0,555385 |

Beide Attention-Varianten lagen bei allen drei Seeds leicht unter
dem NERVA-Readout ohne Attention. Der zusätzliche Effekt der lernbaren
Faktoren war weiterhin praktisch null und wechselte je Seed das
Vorzeichen. Alle NERVA-Varianten lagen über dem
Gleichverteilungswert von `ln(3) ≈ 1,098612`. Beide Transformer
unterschritten diesen Wert bei jedem Seed. Die
[18 Einzelmessungen](architecture-delayed-copy-attention-96.csv)
zeigen auch die Streuung der Transformer-Ergebnisse.

### Lernbarer kausaler Abstandsbias

`delayed-copy-position-bias` wiederholt den Versuch mit Verzögerung
64, Fenster 72, drei Seeds und 96 Updates. Die Query-, Key- und
Value-Skalierungen sind deaktiviert. Stattdessen startet eine
Tabelle mit 72 Score-Biaswerten bei null. Die Variante hat damit
dieselbe Parameterzahl wie die Variante mit lernbaren diagonalen
Projektionen. Der Lauf verwendete einen logischen CPU-Kern und
lief separat von den drei vorigen Läufen.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-bias 64
~~~

| Variante | Parameter | Mittlerer Kopierverlust in Nats pro Zeichen |
| --- | ---: | ---: |
| NERVA mit parameterfreier Attention | 970 | 1,129115 |
| NERVA mit lernbaren diagonalen Projektionen | 1.042 | 1,129113 |
| NERVA mit lernbarem Abstandsbias | 1.042 | 1,129114 |
| Transformer zu den Varianten mit 1.042 Parametern | 1.044 | 0,555385 |

Der Abstandsbias änderte den Kopierverlust gegenüber der
parameterfreien Attention bei keinem Seed um mehr als
0,000006 Nats pro Zeichen. Der Transformer reproduzierte
die Verlustwerte aus dem Lauf mit diagonalen Projektionen.
Die [sechs Einzelmessungen](architecture-delayed-copy-position-bias-96.csv)
enthalten die vollständigen Resultate.

### Diagnose mit bekanntem Abrufabstand

`delayed-copy-position-prior` verwendet dieselbe Konfiguration
wie `delayed-copy-position-bias`, setzt aber vor dem ersten
Update den Bias bei Abstand 68 auf 12. Alle anderen Einträge
beginnen bei null. Die Vorhersage an Position `68 + i` soll
das Zeichen aus Präfixposition `i` kopieren. Der Bias begünstigt
damit gezielt diesen Readout. Die Starttabelle verwendet den
bekannten Aufgabenaufbau. Als Diagnose prüft der Lauf, welches
Kopiersignal die vorhandenen Readouts bei gezieltem Abruf liefern.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-prior 64
~~~

| Variante | Parameter | Mittlerer Kopierverlust in Nats pro Zeichen |
| --- | ---: | ---: |
| NERVA mit bei null initialisiertem Abstandsbias | 1.042 | 1,129114 |
| NERVA mit Bias zugunsten des bekannten Abrufabstands | 1.042 | 0,367064 |
| Transformer mit unveränderter Initialisierung | 1.044 | 0,555385 |

Mit gezieltem Zugriff auf das Präfix fiel der Kopierverlust bei
allen drei Seeds unter den Gleichverteilungswert. Im Versuch mit
Nullinitialisierung lagen alle drei Seeds darüber. Das zeigt,
dass der zyklische Backbone verwertbare Information über die
Nutzzeichen in den frühen Readouts bereitstellt. Ob das Modell
den Zugriff aus Kopierzielen ohne den vorgegebenen Abstand lernen
kann, bleibt offen. Der Transformer erhielt keine Information
über den Zielabstand bei der Initialisierung. Die
[sechs Einzelmessungen](architecture-delayed-copy-position-prior-96.csv)
zeigen die Resultate pro Seed.

### Separate Bias-Lernrate bei Nullinitialisierung

Die beiden folgenden Läufe behalten den Split, die drei Seeds,
Verzögerung 64, Fenster 72 und 96 Updates bei. Die Bias-Tabelle
startet bei null und erhält ausschließlich Gradienten aus den
Kopierzielen. Nur ihre SGD-Lernrate ändert sich. Die explorativen
Raten 100 und 1.000 prüfen, wie stark die kleinen Gradienten
verstärkt werden müssen, damit sich der Abruf messbar ändert.
Die Raten wurden vor dem Lauf gewählt.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-bias 64 100 &
taskset -c 2 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-bias 64 1000 &
wait
~~~

| Bias-Lernrate | Seed 7 | Seed 19 | Seed 41 | Mittel |
| ---: | ---: | ---: | ---: | ---: |
| Standard, Readout-Lernrate | 1,131717 | 1,129141 | 1,126485 | 1,129114 |
| 100 | 0,371917 | 0,374798 | 1,126830 | 0,624515 |
| 1.000 | 0,369367 | 1,127840 | 1,128839 | 0,875349 |

Die Werte sind Kopierverluste in Nats pro Zeichen. Bei Rate 100
unterschritten zwei Seeds den Gleichverteilungswert von
`ln(3) ≈ 1,098612`, bei Rate 1.000 einer. Die erfolgreichen
Läufe näherten sich dem mittleren Verlust von 0,367064 mit
vorgegebenem Abrufabstand. Der Effekt hängt damit stark von Seed
und Lernrate ab. Die Verlustwerte belegen Lernen aus den
Kopierzielen. Die konkret erlernten Bias-Einträge wurden in
diesen Läufen nicht aufgezeichnet. Der Transformer reproduzierte
seinen mittleren Kopierverlust von 0,555385.
[Einzelmessungen beider Lernraten](architecture-delayed-copy-bias-rates-96.csv)

### Gelernter Abstand und Ablation der Bias-Tabelle

Der Diagnosemodus schreibt nach dem Training den stärksten
Bias-Eintrag, den Bias am korrekten Abrufabstand und den größten
konkurrierenden Eintrag in eine separate CSV-Datei. Danach setzt
er die Bias-Tabelle einer geladenen Kopie des Modells auf null
und misst erneut den Kopierverlust. Die übrigen Modellparameter
stammen aus demselben Trainingscheckpoint. Beide Messungen
verwenden dieselben 21 Testsequenzen. Die Läufe mit Verzögerung
16 und 64 verwenden Rate 100, Nullinitialisierung und 96 Updates.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-bias 64 100 bias-diagnostics-64.csv &
taskset -c 2 Nerva_Tokens/target/release/examples/compare 96 delayed-copy-position-bias 16 100 bias-diagnostics-16.csv &
wait
~~~

| Verzögerung | Stärkster Bias am richtigen Abstand | Kopierverlust | Kopierverlust nach Nullsetzen |
| ---: | ---: | ---: | ---: |
| 16 | 3 von 3 Seeds | 0,373426 | 4,685462 |
| 64 | 2 von 3 Seeds | 0,624515 | 3,489137 |

Die Verluste sind Mittelwerte je Verzögerung in Nats pro Zeichen.
In allen fünf erfolgreichen Läufen stieg der Verlust nach dem
Nullsetzen auf über 4,58 Nats. Bei Verzögerung 64 bevorzugte
Seed 41 den aktuellen Token statt des korrekten Abstands 68.
Sein Verlust blieb mit und ohne Bias bei rund 1,13 Nats.
Die Ergebnisse für Verzögerung 64 reproduzierten die drei
ursprünglichen Verluste. Jeder Lauf trainierte auf einem festen
Abstand. Ein Modell, das mehrere Abrufabstände innerhalb
derselben Aufgabe unterscheiden kann, wurde hier nicht geprüft.
[Einzelmessungen und Bias-Werte](architecture-delayed-copy-bias-ablation-96.csv)

### Gemischte Abrufabstände im selben Modell

`mixed-copy-position-bias` trainiert je Seed ein Modell auf
Verzögerungen 16 und 64. Die vier Nutzzeichen erscheinen pro Split
an beiden Abrufabständen. Die kürzere Variante erhält links 48
Füllzeichen, sodass Sequenzlänge und Vorhersagepositionen
übereinstimmen. Der Trainingssplit enthält 120 Sequenzen, der
Testsplit 42. Die Nutzzeichenfolgen der beiden Splits sind
disjunkt. Ein Vergleichslauf hält die Bias-Tabelle während des
gesamten Trainings auf null. Der Transformer erhält dieselben
Trainingssequenzen und dieselben Kopierziele.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 96 mixed-copy-position-bias 64 100 learned.csv > learned-comparison.csv &
taskset -c 2 Nerva_Tokens/target/release/examples/compare 96 mixed-copy-position-bias 64 0 fixed.csv > fixed-comparison.csv &
wait
~~~

| Variante | Verzögerung 16 | Verzögerung 64 | Gesamt |
| --- | ---: | ---: | ---: |
| NERVA mit trainiertem Bias | 0,852909 | 0,828519 | 0,840714 |
| NERVA mit eingefrorenem Nullbias | 1,127941 | 1,128205 | 1,128073 |
| NERVA mit nachträglich auf null gesetztem Bias | 1,767255 | 1,828212 | 1,797734 |
| Transformer | | | 0,862554 |

Die Werte sind Kopierverluste in Nats pro Zeichen über drei Seeds.
Bei Seed 7 lernte die Tabelle beide Abrufabstände und der
Verlust lag bei beiden unter `ln(3)`. Bei Seed 19 gelang das
für Verzögerung 64, bei Seed 41 für Verzögerung 16. Der
Transformer-Vergleich umfasst dieselben drei Seeds und ähnlich
viele Parameter (1.044 gegenüber 1.042). Die Mittelwerte liegen
nahe beieinander bei starker Streuung zwischen Seeds. Die
[Bias-Werte und Ablationen pro Verzögerung](architecture-mixed-copy-diagnostics-96.csv)
und die [Vergleichsläufe beider Architekturen](architecture-mixed-copy-comparison-96.csv)
enthalten die Einzelmessungen.

### Paralleles Attention-Training

Die Worker-Variante bildet zuerst Gradienten je Sequenz und
reduziert sie dann in Eingabereihenfolge. Der folgende
Laufzeitvergleich verwendet für beide Workerzahlen denselben
Release-Build, dieselben vier freigegebenen CPU-Kerne, die
gemischten Verzögerungen und 24 Updates pro Seed. Die Läufe
starten nacheinander. Erfasst wird die Zeit der NERVA-Updates.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 8,9,10,11 Nerva_Tokens/target/release/examples/compare 24 mixed-copy-position-bias 64 100 diagnostics-1.csv 1
taskset -c 8,9,10,11 Nerva_Tokens/target/release/examples/compare 24 mixed-copy-position-bias 64 100 diagnostics-4.csv 4
~~~

| Worker | Mittlere Trainingszeit je Seed | Beschleunigung |
| ---: | ---: | ---: |
| 1 | 14,41 s | 1,00× |
| 4 | 4,99 s | 2,88× |

Die Trainings-, Test- und Kopierverluste waren bei beiden
Workerzahlen für jeden Seed auf sechs Dezimalstellen identisch.
[Einzelmessungen nach 24 Updates](architecture-mixed-copy-workers-24.csv)

Ein zusätzlicher Lauf mit vier Workern und 96 Updates erreichte
0,9630 Nats mittleren Kopierverlust. Die frühere Ausführung ohne
Worker-Reduktion akkumuliert Gradienten anders und erreichte
0,8407 Nats. Die geänderte Gruppierung von Gleitkomma-Additionen
kann bei diesem Versuch zu unterschiedlichen Lernverläufen
führen. Der kurze Laufzeitvergleich verwendet deshalb für beide
Workerzahlen dieselbe Reduktion.
[96-Update-Vergleich](architecture-mixed-copy-attention-workers4-96.csv),
[Bias-Messwerte](architecture-mixed-copy-attention-diagnostics-workers4-96.csv)
