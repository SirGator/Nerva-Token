# Architekturvergleich auf technischer Dokumentation

Dieser Pilot verwendet den Stand der Framework-README aus NERVA-Commit
`bb75c3c` als festen Quelltext. Die Normalisierung wandelt ASCII-Buchstaben
in Kleinbuchstaben um und fasst andere Zeichen als Worttrenner zusammen.
Das Alphabet hat 27 Symbole. Der Text enthält auch normalisierte
Überschriften und Befehlsbeispiele.

Der zusammenhängende Trainingsabschnitt enthält 3.072 normalisierte
Zeichen. Die unmittelbar folgenden 768 Zeichen bilden den Testabschnitt.
Beide werden in Blöcke von 48 Zeichen aufgeteilt. Die Modelle sehen je
Block dieselben 47 Zielzeichen. Die Zustände werden zwischen Blöcken
zurückgesetzt. Der Test umfasst 752 Zielzeichen. Die Bigramm-Referenz mit
Add-One-Glättung erzielt 2,5208 Nats pro Zeichen.

Wie im Kopierversuch nutzt NERVA vier Schichten, Grad 8, vier interne
Schritte und BPTT über den ganzen Block. Die Lernraten betragen 0,0001
für den Backbone und 0,02 für Embedding und Readout. Der kausale
Transformer nutzt die Lernrate 0,003. Die drei Seeds sind 7, 19 und 41.
Ein Update verarbeitet jeweils den gesamten Trainingsabschnitt.
Die Budgets gleichen Parameter und Update-Zahl an. Gemessene Laufzeiten
stehen separat in den CSV-Dateien.

Der Testverlust mittelt über alle Vorhersagen. Die CSV-Spalte
`test_tail_loss` schließt die ersten vier Vorhersagen pro Block aus.
Alle Messungen verwenden Teacher Forcing.

## Ergebnisse

| Updates | Parameter NERVA / Transformer | Testverlust | Trainingszeit in s |
| ---: | ---: | ---: | ---: |
| 16 | 572 / 567 | 2,9192 / 3,1956 | 1,050 / 0,050 |
| 16 | 1088 / 1083 | 2,7114 / 3,0637 | 2,081 / 0,066 |
| 16 | 2120 / 2115 | 2,6005 / 2,9537 | 4,186 / 0,100 |
| 60 | 572 / 567 | 2,5836 / 2,8663 | 3,822 / 0,189 |
| 60 | 1088 / 1083 | 2,5014 / 2,7153 | 7,508 / 0,248 |
| 60 | 2120 / 2115 | 2,4696 / 2,6161 | 14,869 / 0,355 |

Die Werte sind Mittelwerte aus drei Seeds. In allen sechs Vergleichen hat
NERVA nach derselben Zahl an Updates den niedrigeren mittleren Testverlust.
Der Transformer benötigt jeweils wesentlich weniger CPU-Zeit.
Die [Messwerte nach 16 Updates](architecture-prose.csv) und
[Messwerte nach 60 Updates](architecture-prose-long.csv) enthalten auch den
Durchsatz. Der folgende Zeitvergleich misst denselben Testsplit unter einem gemeinsamen Laufzeitbudget.

## Reproduktion

Vom gemeinsamen Arbeitsverzeichnis aus:

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-prose-bb75c3c.md
cargo run --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare -- 16 prose /tmp/nerva-prose-bb75c3c.md
cargo run --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare -- 60 prose /tmp/nerva-prose-bb75c3c.md
~~~

Die Läufe wurden auf einem AMD Ryzen 9 7900X mit Rust 1.100.1 im CPU-Release-Build
ausgeführt. Der Pilot vergleicht zwei Modellfamilien auf einem einzelnen
Dokument. Ein breiter Korpus sowie eine Validierung für die Wahl von
Lernraten und Modellvarianten bleiben offen.

## Vergleich bei gleicher Laufzeit

`prose-time` verwendet dieselben Modellgrößen, Seeds und Daten. Pro
Trainingslauf stehen 2.000 ms verstrichene Zeit auf einem logischen
CPU-Kern zur Verfügung. Beim Erreichen des Limits beginnt kein weiteres
Update. Das letzte laufende Update wird abgeschlossen. Die tatsächliche
Laufzeit und die Zahl abgeschlossener Updates stehen in der CSV-Datei.
Modellaufbau und Testauswertung liegen außerhalb des Zeitbudgets.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 2000 prose-time /tmp/nerva-prose-bb75c3c.md
~~~

| Parameter NERVA / Transformer | Updates | Laufzeit in s | Testverlust |
| ---: | ---: | ---: | ---: |
| 572 / 567 | 41,3 / 623,0 | 2,033 / 2,003 | 2,6517 / 2,6069 |
| 1088 / 1083 | 20,3 / 478,3 | 2,011 / 2,003 | 2,6421 / 2,5197 |
| 2120 / 2115 | 11,0 / 317,3 | 2,131 / 2,004 | 2,6789 / 2,6737 |

Die Mittelwerte stammen aus je drei Seeds. Bei diesem Laufzeitbudget
erzielt der Transformer in allen drei Parameterbudgets den niedrigeren
mittleren Testverlust. Innerhalb des Zeitbudgets schließt der Transformer deutlich mehr Updates ab.
Bei gleicher Update-Zahl lag der mittlere Verlust von NERVA niedriger. Die
[18 Einzelmessungen](architecture-prose-time.csv) zeigen Laufzeit,
Update-Zahl und Verlust pro Lauf.

## Laufzeit bis zur gemeinsamen Validierungsschwelle

`prose-quality` nimmt die letzten acht Blöcke des bisherigen
Trainingsabschnitts als Validierung. Die übrigen 56 Blöcke dienen zum
Training. Der ursprüngliche Testabschnitt bleibt getrennt. Das gemeinsame
Ziel ist der geglättete Validierungsverlust eines auf den 56 Blöcken
trainierten Unigramms, **2,8506 Nats pro Zeichen**.

Beide Modelle prüfen die Validierung alle fünf Updates und führen höchstens
120 Updates aus. Gemessen wird bis zur ersten Prüfung unter der Schwelle,
einschließlich der Validierungszeit. Die erreichten Verluste können wegen
des Prüfintervalls unter dem gemeinsamen Ziel liegen. Alle 18 Läufe
erreichten die Schwelle. Die Tabelle zeigt Mittelwerte über drei Seeds.

| Parameter NERVA / Transformer | Updates | Zeit in s | Validierungsverlust | Testverlust |
| ---: | ---: | ---: | ---: | ---: |
| 572 / 567 | 25,0 / 61,7 | 1,133 / 0,177 | 2,8013 / 2,8420 | 2,7854 / 2,8631 |
| 1088 / 1083 | 11,7 / 31,7 | 1,021 / 0,120 | 2,7842 / 2,8338 | 2,8090 / 2,8892 |
| 2120 / 2115 | 8,3 / 25,0 | 1,412 / 0,137 | 2,7560 / 2,8020 | 2,7545 / 2,8248 |

NERVA erreicht die Schwelle mit weniger Updates. Auf einem logischen
CPU-Kern erreicht der Transformer sie in weniger Zeit. Die
[18 Einzelmessungen](architecture-prose-quality.csv) enthalten auch die
erreichten Validierungs- und Testverluste.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 120 prose-quality /tmp/nerva-prose-bb75c3c.md
~~~

## Direkte Eingangssummen in der kontinuierlichen Runtime

Die kontinuierliche Runtime addiert die Beiträge direkt in einen
FP32-Akkumulator je Neuron. Sie behält dabei die Reihenfolge der
Synapsenbeiträge und der externen Eingaben bei. Der biologische Pfad
verwendet weiterhin seine flachen Eingabebatches.

Ein gepaarter CPU-Release-Vergleich nutzte dieselbe Dokumentation,
dieselben drei Seeds und ein Trainingsupdate. Pro Version und Größe
wurden neun Messwerte aufgenommen, verteilt auf drei abwechselnde Läufe
auf demselben logischen Kern. Angegeben sind die Mediane.

| Neuronen | Testtokens/s vorher | Testtokens/s nachher | Training vorher (ms) | Training nachher (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 111.416 | 228.467 | 62,29 | 48,06 |
| 48 | 54.154 | 115.934 | 124,13 | 94,53 |
| 96 | 27.372 | 59.426 | 243,30 | 181,55 |

Ein separater gepaarter Vergleich über 16 Updates lieferte dieselben
Verlust- und Perplexitätswerte auf sechs Dezimalstellen für alle
gemessenen Größen und Seeds.

## Lokales Lernen zusätzlich zu Sequenz-BPTT

`prose-hybrid` vergleicht reines Sequenz-BPTT mit zwei lokalen
Oja-Lernraten (0,001 und 0,01). Jede Variante startet je Größe und Seed
aus demselben Checkpoint und verarbeitet 30-mal dieselben 64
Trainingsblöcke. Der Testsplit entspricht dem ursprünglichen
Dokumentationspilot. Der Testverlust geht weder in Updates noch in
einen vorzeitigen Trainingsstopp ein. Die Trainingszeit umfasst die
Updates auf einem logischen Kern des AMD Ryzen 9 7900X. Die Varianten
laufen in aufsteigender Reihenfolge der lokalen Lernrate.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-hybrid-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 30 prose-hybrid /tmp/nerva-hybrid-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Neuronen | Testverlust BPTT / 0,001 / 0,01 | Trainingszeit in s BPTT / 0,001 / 0,01 |
| ---: | ---: | ---: |
| 24 | 2,747708 / 2,747619 / 2,746874 | 1,500382 / 1,685379 / 1,707452 |
| 48 | 2,557905 / 2,557910 / 2,558023 | 2,970833 / 3,191034 / 3,201840 |
| 96 | 2,509585 / 2,509703 / 2,510799 | 5,613035 / 6,110186 / 6,141325 |

Beide lokalen Lernraten senkten den Testverlust in jeweils drei von neun
gepaarten Vergleichen. Die mittlere Trainingszeit stieg je nach Größe
und Lernrate um rund 7 bis 14 Prozent. Die größte Abweichung im mittleren
Testverlust betrug 0,0013 Nats pro Zeichen. Der Pilot zeigt damit keinen
einheitlichen Qualitätsgewinn bei gleichem Update-Budget. Die Aussage
gilt für diesen Textsplit, diese Lernraten und 30 Updates. Die
[27 Einzelmessungen](architecture-prose-hybrid.csv) erlauben den Vergleich
je Seed und Größe.

## Einfluss der internen Iterationstiefe

`prose-depth` variiert die festen internen Schritte pro Zeichen zwischen
1, 2, 4 und 8. Alle Varianten eines Größen-Seed-Paars starten aus einem
für vier Schritte kalibrierten Checkpoint. Damit bleiben Graph,
Parameter, Skalierung und Optimizer-Zustand zu Beginn identisch.
Auch mit einem Schritt pro Zeichen wird der Zustand zwischen Zeichen
weitergegeben. Je Variante laufen 16 Updates mit Sequenz-BPTT auf
denselben 64 Trainingsblöcken. Der Testsplit bleibt unverändert.

Die gezählten Kantenbesuche entsprechen Synapsenanzahl mal interner
Iterationstiefe. Sie umfassen auch Kandidaten, die das Routing dämpft,
und erfassen ausschließlich die vorwärts gerichtete Aggregationsarbeit.
Die Trainingszeit wurde auf einem logischen Kern des AMD Ryzen 9 7900X
gemessen und umfasst Vorwärtslauf, Rückwärtslauf und Optimizer.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-depth-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-depth /tmp/nerva-depth-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Parameter | Testverlust bei K = 1 / 2 / 4 / 8 | Trainingszeit in s bei K = 1 / 2 / 4 / 8 |
| ---: | ---: | ---: |
| 572 | 2,9187 / 2,9010 / 2,9192 / 2,9208 | 0,226 / 0,424 / 0,806 / 1,596 |
| 1088 | 2,8627 / 2,7618 / 2,7114 / 2,7141 | 0,451 / 0,844 / 2,013 / 3,115 |
| 2120 | 2,8151 / 2,6632 / 2,6005 / 2,6034 | 0,812 / 1,521 / 2,923 / 5,853 |

Zwei Schritte lieferten beim kleinsten Modell den niedrigsten mittleren
Testverlust. Bei den beiden größeren Modellen lag das Minimum bei vier
Schritten. Acht Schritte brachten in diesem Versuch bei keiner Größe
einen weiteren mittleren Gewinn.

Bei 768 Kantenbesuchen pro Zeichen erzielte der Graph mit 1.088 Parametern
und zwei Schritten einen mittleren Testverlust von 2,7618. Der Graph mit
2.120 Parametern und einem Schritt erreichte 2,8151. Die Trainingszeiten
lagen bei 0,844 und 0,812 Sekunden. Dieser Vergleich gilt für den getesteten
Textsplit, die gemeinsame Vier-Schritt-Kalibrierung pro Größe und 16 Updates.
Die [36 Einzelmessungen](architecture-prose-depth.csv) enthalten alle
Verluste, Zeiten und Kantenbesuche.

## Adaptive Halteregeln

`prose-halting` vergleicht feste Tiefen von zwei und vier Schritten
mit drei Konvergenztoleranzen (0,02, 0,05 und 0,1). Die Konvergenzregel
prüft ab dem ersten Schritt die größte Zustandsänderung und begrenzt
jeden Tokenlauf auf vier Schritte. Die Regel gilt beim Training und
beim Test. Je Größe und Seed beginnen alle Varianten im selben für
vier Schritte kalibrierten Zustand. Jede Variante erhält 16 Updates
mit Sequenz-BPTT auf denselben 64 Trainingsblöcken.

Der CSV-Datensatz enthält Testverlust, mittlere tatsächlich ausgeführte
Schritte und den Anteil der Testtokens an der jeweiligen Obergrenze.
Die Trainingszeit umfasst die Updates. Der Testdurchsatz wird über
zehn Durchläufe desselben Testabschnitts gemessen. Alle Läufe verwenden
einen logischen Kern des AMD Ryzen 9 7900X.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-halting-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-halting /tmp/nerva-halting-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Parameter | Halteregel | Testverlust | Schritte pro Testtoken | Trainingszeit in s | Testtokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 572 | Fest 2 | 2,9010 | 2,000 | 0,442 | 443384 |
| 572 | Fest 4 | 2,9192 | 4,000 | 0,772 | 225757 |
| 572 | Toleranz 0,02 | 2,9193 | 3,970 | 0,769 | 221845 |
| 572 | Toleranz 0,05 | 2,9168 | 3,604 | 0,697 | 250320 |
| 572 | Toleranz 0,1 | 2,9092 | 2,969 | 0,578 | 298304 |
| 1088 | Fest 2 | 2,7618 | 2,000 | 0,782 | 218717 |
| 1088 | Fest 4 | 2,7114 | 4,000 | 1,495 | 118370 |
| 1088 | Toleranz 0,02 | 2,7115 | 3,984 | 1,474 | 118106 |
| 1088 | Toleranz 0,05 | 2,7141 | 3,805 | 1,435 | 118969 |
| 1088 | Toleranz 0,1 | 2,7109 | 2,992 | 1,137 | 151127 |
| 2120 | Fest 2 | 2,6632 | 2,000 | 1,548 | 112487 |
| 2120 | Fest 4 | 2,6005 | 4,000 | 2,950 | 59748 |
| 2120 | Toleranz 0,02 | 2,6006 | 3,984 | 2,993 | 59055 |
| 2120 | Toleranz 0,05 | 2,6027 | 3,919 | 2,984 | 58714 |
| 2120 | Toleranz 0,1 | 2,6006 | 2,989 | 2,291 | 74493 |

Mit Toleranz 0,1 sank die mittlere Tiefe gegenüber vier festen Schritten
um rund 25 Prozent. Der Testdurchsatz stieg je nach Größe um 25 bis
32 Prozent. Bei 1.088 und 2.120 Parametern betrug die absolute Änderung
des mittleren Testverlusts höchstens 0,0006 Nats pro Zeichen. Bei 572
Parametern erreichten zwei feste Schritte den geringsten mittleren
Testverlust und den höchsten Durchsatz. Die Ergebnisse gelten für
diesen Dokumentationssplit, die getesteten Toleranzen und 16 Updates.
Die [45 Einzelmessungen](architecture-prose-halting.csv) enthalten die
Vergleiche je Seed und Größe.

## Kausale Readout-Attention

`prose-attention` vergleicht Sequenz-BPTT mit dem bisherigen Readout,
Attention über acht Zeilen sowie Attention mit RoPE über acht oder 16
Zeilen. Die Fenster umfassen den aktuellen Token. Der Attention-Pfad
mischt den aktuellen Readout und die gewichtete Summe zu gleichen
Teilen. Die RoPE-Basis beträgt 10.000. Die Varianten haben dieselbe
Parameterzahl und verwenden je Größe und Seed denselben Ausgangscheckpoint.
Es folgen 16 Updates auf denselben 64 Trainingsblöcken. Jede Attention-
Variante verwendet ihre Fensterregel sowohl beim Training als auch
bei der Testinferenz.

Der Testverlust stammt aus dem bisherigen getrennten Dokumentationssplit.
Der Testdurchsatz mittelt die Arbeit über zehn Durchläufe. Gemessen
wurde auf einem logischen Kern des AMD Ryzen 9 7900X.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-attention-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-attention /tmp/nerva-attention-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Parameter | Readout | Testverlust | Trainingszeit in s | Testtokens/s |
| ---: | --- | ---: | ---: | ---: |
| 572 | Standard | 2,9192 | 0,799 | 204703 |
| 572 | Fenster 8 | 2,9022 | 0,852 | 214192 |
| 572 | Fenster 8 mit RoPE | 2,9019 | 0,839 | 203121 |
| 572 | Fenster 16 mit RoPE | 2,9012 | 0,837 | 205529 |
| 1088 | Standard | 2,7114 | 1,557 | 116028 |
| 1088 | Fenster 8 | 2,7243 | 1,582 | 110005 |
| 1088 | Fenster 8 mit RoPE | 2,7257 | 1,597 | 107015 |
| 1088 | Fenster 16 mit RoPE | 2,7271 | 1,603 | 105504 |
| 2120 | Standard | 2,6005 | 3,053 | 56111 |
| 2120 | Fenster 8 | 2,6058 | 3,135 | 54024 |
| 2120 | Fenster 8 mit RoPE | 2,6041 | 3,123 | 54152 |
| 2120 | Fenster 16 mit RoPE | 2,6081 | 3,119 | 53583 |

Beim kleinsten Modell senkten alle drei Attention-Varianten den mittleren
Testverlust um 0,0170 bis 0,0180 Nats pro Zeichen. Bei den beiden größeren
Modellen erhöhte sich der mittlere Verlust um 0,0036 bis 0,0157 Nats.
Die mittlere Trainingszeit lag 1,6 bis 6,7 Prozent über der jeweiligen
Referenz. Ein längeres Fenster oder RoPE lieferten über die getesteten
Größen hinweg keinen einheitlichen Vorteil. Die Aussage gilt für
diesen Split, das feste Mischgewicht und 16 Updates. Die
[36 Einzelmessungen](architecture-prose-attention.csv) zeigen die
gepaarten Ergebnisse je Seed und Größe.

## CPU und CUDA im Token-Pfad

`prose-device` misst den Standard-Readout und einen Readout mit
LayerNorm und kausaler RoPE-Attention. LayerNorm verwendet Epsilon
0,001. Das Attention-Fenster umfasst acht Tokens mit Mischgewicht
0,5 und RoPE-Basis 10.000. Je Größe und Seed starten CPU und CUDA aus
demselben Checkpoint. Beide verarbeiten drei Updates über die ersten
acht Trainingsblöcke und zehn Testdurchläufe über die ersten acht
Blöcke des getrennten Testabschnitts. Der Test umfasst damit je
Durchlauf 376 Zielzeichen. Der unbeobachtete Aufwärmdurchlauf
verwendet einen dieser Testblöcke ohne Parameterupdate.

CPU und Host-Teil laufen auf demselben logischen Kern des AMD Ryzen 9
7900X. Die GPU ist eine RTX 3060. Die Trainingszeit beginnt nach
Geräteinitialisierung und Aufwärmen. Sie umfasst Übertragungen,
Kernelstarts und Rückwärtsrechnung. Der Testdurchsatz ist ebenfalls
über den vollständigen Token-Pfad gemessen.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-device /tmp/nerva-device-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Je Zelle stehen CPU und CUDA in dieser Reihenfolge.

| Parameter | Readout | Trainingszeit in s | Testtokens/s |
| ---: | --- | ---: | ---: |
| 572 | Standard | 0,019 / 0,090 | 223163 / 14944 |
| 572 | LayerNorm und Attention | 0,022 / 0,282 | 196180 / 7092 |
| 2120 | Standard | 0,071 / 0,147 | 58115 / 12156 |
| 2120 | LayerNorm und Attention | 0,073 / 0,392 | 55266 / 5670 |

Die CPU war bei beiden Größen und beiden Readouts schneller. Beim
gemeinsamen LayerNorm- und Attention-Pfad dauerte das CUDA-Training
rund 5,4- bis 12,8-mal so lange wie das CPU-Training. Der mittlere
CUDA-Testdurchsatz lag bei rund 5.700 bis 7.100 Zeichen pro Sekunde.
Alle zwölf CPU/CUDA-Paare hatten denselben Testverlust auf sechs
Dezimalstellen. Der Vergleich erfasst kleine Modelle mit serieller
Sequenzverarbeitung. Die Daten erlauben keine Aussage über den
Durchsatz großer Batches. Die [24 Einzelmessungen](architecture-prose-device.csv)
enthalten die vollständigen Laufzeiten und Verluste.

## Gepackte CUDA-Sequenzen mit LayerNorm

`prose-packed` vergleicht serielle CPU- und CUDA-Ausführung mit
gepackter CUDA-Ausführung über zwei, vier und acht Sequenzen. Alle
Varianten verwenden LayerNorm mit Epsilon 0,001, vier interne Schritte
und BPTT über die internen Schritte eines Tokens. Die Trainingsupdates
verarbeiten je acht Sequenzen. Die Packgröße ändert daher die Anzahl
gleichzeitig berechneter Sequenzen bei gleicher Batchgröße. Drei
Updates und zehn Testdurchläufe verwenden dieselben Teilmengen wie
`prose-device`. Vor der Zeitmessung durchläuft jede Variante einmal
den Testsatz. Die Ausführungsreihenfolge rotiert mit dem Seed.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-packed-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-packed /tmp/nerva-packed-bb75c3c.md
~~~

Mittelwerte aus drei Seeds.

| Parameter | Gerät | Sequenzen gleichzeitig | Trainingszeit in s | Testtokens/s |
| ---: | --- | ---: | ---: | ---: |
| 572 | CPU | 1 | 0,019 | 213830 |
| 572 | CUDA | 1 | 0,203 | 9175 |
| 572 | CUDA | 2 | 0,135 | 15285 |
| 572 | CUDA | 4 | 0,066 | 28393 |
| 572 | CUDA | 8 | 0,049 | 47333 |
| 2120 | CPU | 1 | 0,072 | 58834 |
| 2120 | CUDA | 1 | 0,267 | 8325 |
| 2120 | CUDA | 2 | 0,175 | 13697 |
| 2120 | CUDA | 4 | 0,132 | 19924 |
| 2120 | CUDA | 8 | 0,115 | 25426 |

Gegenüber seriellem CUDA-Training verkürzte die Packgröße acht die
mittlere Trainingszeit um den Faktor 4,18 beim kleineren und 2,32
beim größeren Modell. Der mittlere Testdurchsatz stieg um den Faktor
5,16 beziehungsweise 3,05. Die serielle CPU-Referenz blieb bei beiden
Größen schneller. Der Testverlust wich gegenüber dieser Referenz um
höchstens eine Einheit in der sechsten Dezimalstelle ab. Die Messung
erfasst die gesamte Bündelung von Zellübergängen und Readout. Die
[30 Einzelmessungen](architecture-prose-packed.csv) zeigen die Ergebnisse
je Seed und Packgröße.

## Wiederverwendung der CUDA-Puffer für Zellübergänge

Zwei Release-Builds des `prose-packed`-Versuchs verwenden dieselben
Modelle, Seeds und Teilmengen. Der erste Build legt die Staging-Puffer
bei jedem kontinuierlichen Übergang neu an. Der zweite hält sie je
Backend-Stream vor und vergrößert sie bei Bedarf. Der GPU-Zustand bleibt
eine Kopie der vom Host übergebenen Werte. Gemessen wurde zuerst der
Build mit neuen Puffern, danach der Build mit wiederverwendeten Puffern.

| Neuronen | Packgröße | Trainingszeit in s vorher / nachher | Testtokens/s vorher / nachher |
| ---: | ---: | ---: | ---: |
| 24 | 1 | 0,187 / 0,163 | 9.501 / 11.664 |
| 24 | 2 | 0,110 / 0,095 | 17.362 / 21.071 |
| 24 | 4 | 0,065 / 0,059 | 31.619 / 37.439 |
| 24 | 8 | 0,044 / 0,040 | 53.307 / 61.712 |
| 96 | 1 | 0,265 / 0,247 | 8.264 / 9.735 |
| 96 | 2 | 0,179 / 0,166 | 13.600 / 15.579 |
| 96 | 4 | 0,134 / 0,122 | 19.557 / 23.023 |
| 96 | 8 | 0,111 / 0,102 | 27.290 / 29.575 |

Alle gepaarten Testverluste stimmen auf sechs Dezimalstellen überein.
Die Werte sind Mittel aus drei Seeds. Die
[60 Einzelmessungen](architecture-prose-cuda-buffers.csv) enthalten
auch die unveränderte CPU-Referenz beider Builds.

## Vergleich kontinuierlicher Zellvarianten

`prose-dynamics` startet pro Größe und Seed mit demselben Graphen,
denselben Synapsengewichten und derselben Ein- und Ausgabeskalierung.
Alle Varianten nutzen Tanh, vier interne Schritte und 16 Updates mit
Sequenz-BPTT auf denselben 64 Trainingsblöcken. Die Eingangs- und
Ausgabeskalierung wird bei der Auswahl der Dynamik beibehalten.

| Variante | Einstellung zu Beginn |
| --- | --- |
| N0 | Interner Aktivitätsfaktor 0, auch nach jedem Update |
| N1 | Aktivitätsfaktor 0,3 |
| N2 | N1 mit Update-Gate, Rekurrenz 0,1, Eingangskoeffizient 0,2 und Bias 1 |
| N3 | N1 mit gaußschem Rauschen und Anfangsstandardabweichung 0,02 |
| N4 | N1 mit langsamem Zustand, Retention 0,7, Eingangsfaktor 0,2 und Kopplung 0,2 |

N0 behält die zyklischen Verbindungen. Der eigene Aktivitätsfaktor
der Zelle wird nach jedem Update auf null gesetzt. Die zusätzlichen
Parameter der anderen Varianten werden mittrainiert. Die CSV zählt
die aktiven trainierbaren Parameter je Variante. Bei N3 mittelt der
Test zehn Durchläufe mit fortlaufendem Zufallsstrom. Auch die
deterministischen Varianten durchlaufen den Test zehnmal. Gemessen
wurde auf einem logischen Kern des AMD Ryzen 9 7900X.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-dynamics-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-dynamics /tmp/nerva-dynamics-bb75c3c.md
~~~

Mittlerer Testverlust aus drei Seeds in Nats pro Zeichen.

| Neuronen | N0 | N1 | N2 | N3 | N4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 2,9379 | 2,9192 | 2,9067 | 2,9459 | 2,9087 |
| 48 | 2,7618 | 2,7114 | 2,7201 | 2,7562 | 2,6956 |
| 96 | 2,6259 | 2,6005 | 2,6035 | 2,6331 | 2,5914 |

N2 erzielte beim kleinsten Graphen den niedrigsten mittleren
Testverlust. Bei den beiden größeren Graphen lag N4 vorn. Gegenüber
N1 senkte N4 den mittleren Verlust je nach Größe um 0,0091 bis 0,0158
Nats pro Zeichen. N0 und die getestete N3-Variante lagen in allen drei
Größen über N1. Das Ergebnis gilt für diese Initialisierungen,
den Dokumentationssplit und 16 Updates. Die
[45 Einzelmessungen](architecture-prose-dynamics.csv) enthalten
zusätzlich die Trainingszeiten und den Testdurchsatz.

## Biologische N5-Dynamik unter unterschiedlichem Eingangsdrive

`prose-spikes` vergleicht den biologischen Backbone derselben Größe
und desselben Seeds aus einem gemeinsamen Checkpoint. Die drei
Varianten verwenden die kalibrierte Embedding-Skala oder deren
acht- beziehungsweise sechzehnfachen Wert. Das Modell hat vier
Schichten mit je vier oder acht Neuronen sowie bis zu vier
ausgehende Verbindungen pro Verbindungsklasse und Quellneuron.
Alle Varianten verwenden LayerNorm mit Epsilon 0,001 und 16 Updates
auf denselben 64 Trainingsblöcken. Die Rückwärtsrechnung verwendet
die Straight-Through-Referenz des biologischen Framework-Pfads
über die vier internen Schritte eines Tokens.

Trainings- und Testspikes werden getrennt gezählt. Der Test umfasst
752 Zeichenprognosen je Lauf. Die Trainingszeit wurde auf einem
logischen Kern des AMD Ryzen 9 7900X gemessen. Die Messung untersucht
die Auswirkungen des Eingangsdrive innerhalb von N5. Der vorherige
N0–N4-Versuch hat eine andere Topologie und Rückwärtsrechnung.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-spike-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-spikes /tmp/nerva-spike-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Neuronen | Eingangsdrive | Testverlust | Testspikes |
| ---: | ---: | ---: | ---: |
| 16 | 1 | 2,9511 | 0,0 |
| 16 | 8 | 2,9233 | 32,0 |
| 16 | 16 | 2,9229 | 196,7 |
| 32 | 1 | 2,9173 | 0,0 |
| 32 | 8 | 2,9721 | 25,3 |
| 32 | 16 | 2,9575 | 219,7 |

Bei kalibrierter Skala blieben alle sechs Referenzläufe im Test ohne
Spikes. Acht- und sechzehnfacher Drive führten in beiden Größen im
Mittel zu Spikes. Der höhere Drive senkte den mittleren Testverlust
beim 16-Neuronen-Modell und erhöhte ihn beim 32-Neuronen-Modell.
Die Änderung der Eingabeskala beeinflusst auch die subthreshold
Aktivität und die Trainingsgradienten. Der Versuch isoliert daher
keinen kausalen Effekt des Spike-Ereignisses selbst. Die
[18 Einzelmessungen](architecture-prose-spikes.csv) enthalten die
Verluste, Spike-Zahlen und Trainingszeiten je Seed.

## Strukturentwicklung im Sprachtraining

`prose-structure` vergleicht feste Topologie, Gradienten-Neurogenese,
Pruning sowie beide zusammen. Jede Variante startet je Größe und
Seed mit demselben Graphen und denselben Parametern. Sie verarbeitet
16 Updates mit Sequenz-BPTT auf denselben 64 Trainingsblöcken.
Neurogenese kann je Batch ein Relais mit zwei Kanten der
Anfangsstärke 0,01 hinzufügen. Das Limit liegt acht Neuronen über
der Startgröße. Pruning entfernt je Batch bis zu zwei Kanten mit
Gewicht höchstens 0,1 und linear geschätzter Wichtigkeit
`abs(Gewicht * Gradient)` höchstens 0,0001.

Die CSV enthält die Anzahlen neu angelegter und entfernter Synapsen, die
Endgröße des Graphen, die Zahl der Modellparameter und die
Trainingszeit einschließlich der Erfassung der Strukturänderungen.
Gemessen wurde auf einem logischen Kern des AMD Ryzen 9 7900X.
Die Varianten haben dieselbe Startgröße und können sich in der
Endgröße und im Rechenaufwand unterscheiden.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-structure-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-structure /tmp/nerva-structure-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Der Testverlust ist in Nats pro Zeichen angegeben.

| Startneuronen | Strukturregel | Neuronen am Ende | Synapsen am Ende | Testverlust |
| ---: | --- | ---: | ---: | ---: |
| 24 | Fest | 24 | 192 | 2,919161 |
| 24 | Wachstum | 32 | 208 | 2,919031 |
| 24 | Pruning | 24 | 160 | 2,919674 |
| 24 | Wachstum und Pruning | 32 | 180 | 2,919447 |
| 96 | Fest | 96 | 768 | 2,600469 |
| 96 | Wachstum | 104 | 784 | 2,600568 |
| 96 | Pruning | 96 | 736 | 2,600612 |
| 96 | Wachstum und Pruning | 104 | 752 | 2,600575 |

Pruning entfernte in jedem Lauf 32 Synapsen. Mit Neurogenese
entstanden je Lauf 16 bis 22 Synapsen. In zwei kombinierten Läufen
wurden Relais nach ihrer Geburt wieder entfernt und durch spätere
Geburten ersetzt. Trotz der veränderten Topologie wich der mittlere
Testverlust höchstens um 0,000514 Nats pro Zeichen von der festen
Referenz ab. Der Pilot spricht für eine geringe Wirkung unter den
gewählten Regeln und in diesem kurzen Trainingsfenster. Die
[24 Einzelmessungen](architecture-prose-structure.csv) enthalten
zusätzlich die Trainingszeiten.

## Individuelle trainierbare Bias-Offsets

`prose-bias` vergleicht den gemeinsamen Bias mit individuellen
Offsets für die Readout-Neuronen oder für alle Neuronen. Alle
Varianten beginnen je Größe und Seed aus demselben Checkpoint.
Offsets starten bei null. Sobald sie aktiviert sind, bleibt der
gemeinsame Bias während des Trainings fest. Alle übrigen
Trainingsparameter folgen den gleichen Regeln. Es laufen 16
Updates mit Sequenz-BPTT auf denselben 64 Trainingsblöcken.
Die CSV zählt die trainierbaren Parameter und gibt die euklidische
Norm der gelernten Offsets an. Gemessen wurde auf einem logischen
Kern des AMD Ryzen 9 7900X.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-bias-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-bias /tmp/nerva-bias-bb75c3c.md
~~~

Mittlerer Testverlust aus drei Seeds in Nats pro Zeichen.

| Neuronen | Gemeinsamer Bias | Readout-Offsets | Offsets für alle Neuronen |
| ---: | ---: | ---: | ---: |
| 24 | 2,919161 | 2,903504 | 2,903402 |
| 96 | 2,600469 | 2,597107 | 2,597071 |

Beide Offset-Varianten senkten den Testverlust in allen sechs
gepaarten Vergleichen mit dem gemeinsamen Bias. Readout-Offsets
senkten den mittleren Verlust um 0,015657 beim kleinen und 0,003362
beim größeren Modell. Offsets für den ganzen Graphen brachten
gegenüber den Readout-Offsets höchstens 0,000103 zusätzlichen
mittleren Gewinn und trainierten 18 beziehungsweise 72 weitere
Werte. Der Versuch gilt für den Dokumentationssplit, 16 Updates und
die gemeinsame Lernrate der Zellparameter. Die
[18 Einzelmessungen](architecture-prose-bias.csv) enthalten auch
Trainingszeit und gelernte Offset-Norm.

## Individuelle trainierbare Zustandsfaktoren

`prose-memory` verwendet dieselben Rollen und Daten wie
`prose-bias`. Verglichen werden der trainierbare gemeinsame
Zustandsfaktor, additive Offsets an den Readout-Neuronen und
Offsets an allen Neuronen. Alle Offsets beginnen bei null.
In den Varianten mit Offsets bleibt der gemeinsame Zustandsfaktor
beim Training fest. Der Bias wird jeweils gemeinsam trainiert.
Die Läufe verwenden vier interne Schritte, Sequenz-BPTT und
16 Updates. Die CSV enthält zusätzlich die Kontraktionsschranke
des resultierenden Tanh-Graphen in reeller Arithmetik.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-memory-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-memory /tmp/nerva-memory-bb75c3c.md
~~~

Mittlere Werte aus drei Seeds. Der Verlust ist in Nats pro Zeichen angegeben.

| Neuronen | Auswahl | Testverlust | Kontraktionsschranke | Offset-Norm |
| ---: | --- | ---: | ---: | ---: |
| 24 | Gemeinsam | 2,919161 | 0,945980 | 0,000000000 |
| 24 | Readout | 2,919164 | 0,945859 | 0,000059971 |
| 24 | Alle | 2,919163 | 0,945873 | 0,000068551 |
| 96 | Gemeinsam | 2,600469 | 0,949713 | 0,000000000 |
| 96 | Readout | 2,600487 | 0,949533 | 0,000044223 |
| 96 | Alle | 2,600486 | 0,949533 | 0,000051484 |

Der mittlere Testverlust änderte sich bei beiden Modellgrößen um
höchstens 0,000018 Nats pro Zeichen. Kein Offset-Lauf senkte den
Verlust gegenüber seiner gepaarten Referenz auf sechs Dezimalstellen.
Die trainierten Offsets blieben mit einer mittleren Norm von
0,000044 bis 0,000069 klein. Alle resultierenden Modelle behielten
eine Kontraktionsschranke unter eins. Der Versuch gilt für die
gemeinsame Lernrate der Zellparameter, den Dokumentationssplit
und 16 Updates. Die [18 Einzelmessungen](architecture-prose-memory.csv)
enthalten die Einzelwerte je Seed.

## Gepacktes Sequenz-BPTT auf größeren Graphen

`prose-packed-bptt` verwendet dieselben Teilmengen und LayerNorm wie
`prose-packed`. Jede Variante führt jetzt BPTT über die gesamte
Zeichensequenz aus. Verglichen werden die serielle CPU, serielles
CUDA und gepacktes CUDA mit acht parallelen Sequenzen. Je Modellgröße
und Seed starten alle drei Varianten aus demselben Checkpoint und
verarbeiten drei Updates über jeweils acht Sequenzen. Der Testdurchsatz
umfasst zehn Testdurchläufe. Der Host-Teil ist auf einen logischen Kern
des AMD Ryzen 9 7900X begrenzt, die GPU ist eine RTX 3060.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-packed-bptt-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-packed-bptt /tmp/nerva-packed-bptt-bb75c3c.md
~~~

Mittelwerte aus drei Seeds. Pro Zelle stehen CPU seriell, CUDA seriell und CUDA gepackt in dieser Reihenfolge.

| Neuronen | Parameter | Trainingszeit in s | Testtokens/s |
| ---: | ---: | ---: | ---: |
| 96 | 2120 | 0,071 / 0,197 / 0,097 | 56359 / 11845 / 34182 |
| 384 | 8312 | 0,301 / 0,486 / 0,335 | 14077 / 5799 / 11008 |
| 1536 | 33080 | 1,152 / 1,633 / 1,312 | 3464 / 2046 / 2885 |

Gepacktes CUDA verkürzte die mittlere Trainingszeit gegenüber
seriellem CUDA je nach Größe um den Faktor 1,24 bis 2,03.
Die serielle CPU blieb bei allen drei Größen schneller.
Der kleinste Abstand lag bei 384 Neuronen mit 0,301 Sekunden
auf der CPU und 0,335 Sekunden bei gepacktem CUDA. Alle
gepaarten Testverluste stimmten auf sechs Dezimalstellen
überein. Das Ergebnis gilt für den gemessenen Host, die RTX 3060
und die verwendete Packgröße. Die
[27 Einzelmessungen](architecture-prose-packed-bptt.csv)
enthalten die Zeiten und Verluste je Seed.

## Gemeinsame Graphdaten gepackter Lanes

Der vorherige und der aktuelle Release-Build wurden nacheinander
mit `prose-packed-bptt` auf denselben Daten ausgeführt. Die Tabelle
zeigt CUDA mit Packgröße acht und Mittelwerten aus drei Seeds.
Die gepaarten Testverluste aller Modi stimmen auf sechs
Dezimalstellen überein.

| Neuronen | Trainingszeit in s vorher / nachher | Testtokens/s vorher / nachher |
| ---: | ---: | ---: |
| 96 | 0,106 / 0,092 | 31708 / 35005 |
| 384 | 0,354 / 0,324 | 10381 / 11717 |
| 1536 | 1,308 / 1,245 | 2888 / 3270 |

Der mittlere Testdurchsatz bei Packgröße acht stieg je nach Größe
um rund 10 bis 13 Prozent. Die Änderungsgröße umfasst das Anlegen
der Lanes und alle Übergänge im End-to-End-Pfad. Der Peak-Speicher
wurde nicht als Teil dieses Versuchs gemessen. Die
[54 Einzelmessungen](architecture-prose-shared-lanes.csv) enthalten
zusätzlich die seriellen Kontrollläufe beider Builds.

## Wiederverwendung der Schritt-Puffer in BPTT

Die Builds vor und nach der Umstellung auf `Tape::from_run` wurden
nacheinander mit `prose-packed-bptt` gemessen. Neben der Tape-Übergabe
teilt der zweite Build die Kantentabelle zwischen Ausführung und
Rückwärtskernel. Die Tabelle zeigt mittlere Trainingszeiten in
Sekunden aus drei Seeds je Modellgröße.

| Neuronen | CPU seriell vorher / nachher | CUDA seriell vorher / nachher | CUDA gepackt vorher / nachher |
| ---: | ---: | ---: | ---: |
| 96 | 0,082 / 0,073 | 0,257 / 0,203 | 0,107 / 0,093 |
| 384 | 0,302 / 0,283 | 0,520 / 0,486 | 0,356 / 0,325 |
| 1536 | 1,179 / 1,125 | 1,839 / 1,586 | 1,296 / 1,261 |

Die mittlere Trainingszeit lag bei gepacktem CUDA je nach Größe
rund 3 bis 13 Prozent unter dem vorherigen Build. Alle gepaarten
Testverluste stimmten auf sechs Dezimalstellen überein. Der per
`getrusage` erfasste Prozess-Spitzenspeicher des vollständigen
Benchmarklaufs lag bei 557.008 KiB vor und 555.032 KiB nach der
Änderung. Er umfasst auch Treiber, Graphen und vollständige
Sequenz-Tapes. Die [54 Einzelmessungen](architecture-prose-bptt-tapes.csv)
enthalten die Rohdaten der beiden Läufe.

## Begrenztes BPTT auf längeren Sequenzen

`prose-truncated` bündelt denselben zusammenhängenden
Dokumentationssplit in Sequenzen von bis zu 512 Zeichen. Alle
Läufe verwenden 384 Neuronen, vier interne Schritte und sechs
Updates. Die 3.072 Trainingszeichen bilden sechs Sequenzen mit
3.066 Zielzeichen pro Update. Die 768 Testzeichen bilden zwei
Sequenzen mit zusammen 766 Zielzeichen. Der Vergleich verwendet
vollständiges BPTT und Fenster von 64 und 16 Vorhersagen. Jede
Fenstergröße startet in einem separaten, auf CPU-Kern 0
begrenzten Prozess. Der Linux-Spitzenspeicher ist `ru_maxrss`
des Kindprozesses und umfasst die drei Seeds, den Graphen und
die Trainingspuffer.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-trunc-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for window in full 64 16
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 6 prose-truncated /tmp/nerva-trunc-bb75c3c.md "$window"
done
~~~

Mittlere Verluste und Trainingszeiten aus drei Seeds. Der Spitzenspeicher gilt je Prozess.

| Fenster | Prozessspitze in MiB | Testverlust | Trainingszeit in s |
| --- | ---: | ---: | ---: |
| full | 92,63 | 2,598867 | 4,983 |
| 64 | 17,73 | 2,598933 | 4,878 |
| 16 | 9,66 | 2,598828 | 4,865 |

Fenster von 64 und 16 Vorhersagen senkten den Prozess-Spitzenspeicher
um etwa 81 beziehungsweise 90 Prozent. Die mittlere Abweichung
im Testverlust betrug höchstens 0,000066 Nats pro Zeichen.
Die Messung verwendet einen CPU-Kern und sechs Updates auf einem
Dokumentationssplit. Die [neun Einzelmessungen](architecture-prose-truncated.csv)
enthalten die Seed-Werte und den einmal je Fenstergröße gemessenen
Prozess-Spitzenspeicher.

## Vollständiges BPTT mit segmentweiser Neuberechnung

`prose-replay` verwendet dieselben Sequenzen bis 512 Zeichen,
denselben Graphen mit 384 Neuronen und sechs Updates wie
`prose-truncated`. Verglichen werden vollständiges BPTT mit
durchgehendem Tape und vollständiges BPTT mit Neuberechnung in
Segmenten von 64 und 16 Vorhersagen. Die Rückwärtsrechnung trägt
in allen Varianten Gradienten über die gesamte Sequenz. Jede
Segmentgröße läuft in einem eigenen Release-Prozess auf CPU-Kern 0.
Der Prozess-Spitzenspeicher wird über Linux `wait4` als `ru_maxrss`
erfasst.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-replay-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for segment in full 64 16
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 6 prose-replay /tmp/nerva-replay-bb75c3c.md "$segment"
done
~~~

Mittlere Verluste und Trainingszeiten aus drei Seeds. Der Spitzenspeicher gilt je Prozess.

| Tape / Segmentgröße | Prozessspitze in MiB | Testverlust | Trainingszeit in s |
| --- | ---: | ---: | ---: |
| full | 92,60 | 2,598867 | 4,828 |
| 64 | 17,80 | 2,598867 | 7,011 |
| 16 | 9,68 | 2,598867 | 6,598 |

Die Neuberechnung senkte den Prozess-Spitzenspeicher um rund
81 Prozent bei Segmentgröße 64 und 90 Prozent bei Segmentgröße 16.
Die mittlere Trainingszeit stieg um 45 beziehungsweise 37 Prozent.
Der Testverlust stimmte für jeden Seed in allen drei Modi auf
sechs Dezimalstellen überein. Die Zeiten sind Ergebnisse dieses
CPU-Laufs. Die [neun Einzelmessungen](architecture-prose-replay.csv)
enthalten die Seed-Werte und die gemessene Prozessspitze je Modus.

## INT8 für Embedding und Readout

`prose-int8` trainiert pro Größe und Seed ein kontinuierliches
Modell drei Updates lang mit Sequenz-BPTT auf den ersten acht
Trainingsblöcken. Anschließend wird derselbe Stand in FP32 und nach
der INT8-Konvertierung auf allen 16 Testblöcken ausgewertet. Die
Messung erfasst Testverlust, Übereinstimmung der jeweils
höchstbewerteten Vorhersage und größte absolute Logit-Abweichung.
Der Durchsatz wird über zehn Durchläufe auf einem CPU-Kern gemessen.
Die Bytes zählen Embedding und Readout einschließlich der INT8-
Zeilenskalierung. Graph, Zustände und Readout-Bias bleiben in FP32.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-int8-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-int8 /tmp/nerva-int8-bb75c3c.md
~~~

Mittlere Verluste und Durchsätze aus drei Seeds. Top-1-Übereinstimmung über alle Testpositionen und Seeds.

| Neuronen | Matrixbytes FP32 / INT8 | Top-1 gleich | Testverlust FP32 / INT8 | Testtokens/s FP32 / INT8 |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 5292 / 1539 | 98,94 % | 3,052967 / 3,052905 | 52793 / 51806 |
| 384 | 20844 / 5427 | 99,91 % | 2,817667 / 2,817666 | 13024 / 13345 |
| 1536 | 83052 / 20979 | 99,56 % | 3,246677 / 3,246375 | 3304 / 3395 |

Die beiden quantisierten Matrizen brauchten 71 bis 75 Prozent
weniger Speicher. Die Top-1-Vorhersagen stimmten je Größe an
98,94 bis 99,91 Prozent der Testpositionen überein. Über die
neun Paare betrug der größte absolute Unterschied im Testverlust
0,001336 Nats pro Zeichen und die größte Logit-Abweichung
0,028093. Die kleinen Durchsatzunterschiede verliefen je nach
Modellgröße in beide Richtungen. Der Versuch gilt für drei
Trainingsupdates und diesen Dokumentationssplit. Die
[neun Einzelmessungen](architecture-prose-int8.csv) enthalten
die absoluten Abweichungen und Zeiten je Seed.

## Kontextlänge im Vergleich mit dem Transformer

`prose-context` vergleicht den zyklischen NERVA-Backbone mit dem
kausalen Transformer auf demselben fortlaufenden Text. Die
Trainings- und Testabschnitte bleiben fest. Die Zustandsgrenzen
liegen nach 48 oder 512 Zeichen. Beide Modelle verwenden je
Kontextlänge dieselben Blöcke und acht Updates. Bei Länge 48
fallen 3.008 Trainings- und 752 Testvorhersagen an. Bei Länge
512 sind es 3.066 Trainings- und 766 Testvorhersagen. Das
entspricht den wegfallenden Zielzeichen an den Blockgrenzen.

NERVA verwendet vier interne Schritte und vollständiges
Sequenz-BPTT. Die Transformer-Breite und die Breite seines
Feed-forward-Netzes werden je Graphgröße an die Zahl
trainierbarer Parameter von NERVA angeglichen. Zeiten wurden
auf einem CPU-Kern gemessen.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-context-bb75c3c.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
for context in 48 512
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 8 prose-context /tmp/nerva-context-bb75c3c.md "$context"
done
~~~

Mittelwerte aus drei Seeds. Pro Zelle stehen NERVA und Transformer in dieser Reihenfolge.

| Kontext | Parameter | Testverlust | Trainingszeit in s | Testtokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 2120 / 2115 | 2,7592 / 3,1247 | 1,633 / 0,049 | 53807 / 973642 |
| 48 | 8312 / 8315 | 2,5636 / 2,9485 | 6,471 / 0,150 | 12791 / 259080 |
| 512 | 2120 / 2115 | 2,7569 / 3,1179 | 1,772 / 0,186 | 51691 / 286200 |
| 512 | 8312 / 8315 | 2,5619 / 2,9413 | 6,664 / 0,410 | 13263 / 132312 |

Von Kontext 48 auf 512 stieg die mittlere Trainingszeit bei
NERVA um rund 3 bis 8 Prozent und beim Transformer um den
Faktor 2,73 bis 3,79. Der Transformer benötigte bei beiden
Kontextlängen weniger absolute CPU-Zeit. NERVA erzielte bei
gleicher Update-Zahl an allen vier Vergleichspunkten den
niedrigeren mittleren Testverlust. Die Kontextlängen ergeben
leicht unterschiedliche Zielmengen an den Blockgrenzen.
Dieser Versuch umfasst acht Updates und einen technischen
Textsplit. Die [24 Einzelmessungen](architecture-prose-context.csv)
enthalten die gepaarten Ergebnisse.

## Token-Training mit gemeinsamer CUDA-Attention

Die Wiederholungsmessung verwendet den oben beschriebenen
README-Split, dieselben drei Seeds, dieselben beiden Modellgrößen
und drei Updates je Variante. Für 48 Positionen bleiben auch
Trainingsblöcke, Testblöcke und Attention-Fenster gleich. Beim
zusätzlichen Versuch mit 512 Positionen werden die beiden Splits
jeweils separat neu geblockt. Alle sechs Trainingsblöcke und beide
Testblöcke gehen in die Messung ein. Das Fenster beträgt 72 und
der letzte Testblock enthält 256 Zeichen. Beide Fälle verwenden
LayerNorm und RoPE im Attention-Readout.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-device /tmp/nerva-device-reference-prose.md
taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-device /tmp/nerva-device-reference-prose.md 512 72
~~~

Mittelwerte der Trainingszeit in Sekunden. Je Zelle stehen CPU
und CUDA in dieser Reihenfolge.

| Kontext | Parameter | Standard | LayerNorm und Attention |
| ---: | ---: | ---: | ---: |
| 48 | 572 | 0,018 / 0,059 | 0,019 / 0,133 |
| 48 | 2.120 | 0,069 / 0,111 | 0,070 / 0,192 |
| 512 | 572 | 0,147 / 0,485 | 0,161 / 1,080 |
| 512 | 2.120 | 0,591 / 0,927 | 0,629 / 1,644 |

Bei 48 Positionen sank die CUDA-Trainingszeit mit LayerNorm
und Attention gegenüber der früheren Messung von 0,282 auf
0,133 s beim kleineren und von 0,392 auf 0,192 s beim größeren
Modell. Zwischen den Messungen änderten sich auch andere Teile
des CUDA-Pfads. Der Vergleich isoliert daher den Effekt einzelner
Kernels nicht. Im aktuellen Lauf bleibt die CPU beim vollständigen
Attention-Training bei allen vier Konfigurationen schneller.
Der Standard-Readout ohne Attention zeigt ebenfalls einen
CPU-Vorteil. Bei allen Attention-Paaren stimmte der Testverlust
auf sechs Dezimalstellen überein.
[48 Einzelmessungen](architecture-prose-device-sliding.csv)

## Gepackte CUDA-Backbone-Ausführung mit Attention

Der Vergleich verwendet denselben Release-Build für serielle
und gepackte CUDA-Ausführung. Bei Kontext 48 können alle acht
Trainingssequenzen gemeinsam ausgeführt werden. Bei Kontext 512
sind es sechs Sequenzen. Der gepackte Pfad bündelt die
Backbone-Übergänge der aktiven Sequenzen und hält je Sequenz ein
eigenes Attention-Fenster und einen eigenen BPTT-Verlauf. Die
Zeitmessung umfasst drei vollständige Updates. Die Auswertung des
Testverlusts verwendet in beiden Fällen die Streaming-Inferenz.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
for pair in "48 8" "512 72"
do
  read -r context window <<< "$pair"
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-device /tmp/nerva-device-reference-prose.md "$context" "$window"
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 3 prose-device /tmp/nerva-device-reference-prose.md "$context" "$window" 8
done
~~~

Mittelwerte aus drei Seeds für den Readout mit LayerNorm und
Attention. Die CPU-Spalte stammt aus dem seriellen Vergleichslauf.

| Kontext | Parameter | CPU | CUDA seriell | CUDA gepackt | CUDA-Beschleunigung |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 572 | 0,019 s | 0,152 s | 0,071 s | 2,14× |
| 48 | 2.120 | 0,072 s | 0,211 s | 0,135 s | 1,57× |
| 512 | 572 | 0,174 s | 1,258 s | 0,759 s | 1,66× |
| 512 | 2.120 | 0,654 s | 1,852 s | 1,281 s | 1,45× |

Die gepackte CUDA-Ausführung spart bei allen vier Formen
Trainingszeit. Die CPU bleibt bei diesen kleinen Modellen und
Batchgrößen schneller. Die Testverluste für LayerNorm und
Attention stimmen zwischen CPU, serieller und gepackter
CUDA-Ausführung auf sechs Dezimalstellen überein.
[Einzelmessungen einschließlich Standard-Readout](architecture-prose-device-packed-attention.csv)

## Sequenzweise gebündelte Readout-Normalisierung

Die obigen Kommandos wurden auf derselben Hardware nach der
Umstellung wiederholt. Pro Sequenz verarbeitet je ein Aufruf
die gesamte Readout-Normalisierung und ihre Rückwärtsrechnung.
Unbeaufsichtigte Positionen tragen weiterhin Keys und Values
bei. Die Projektion auf Logits findet nur an beaufsichtigten
Positionen statt. Die Zeiten umfassen unverändert jeweils
drei vollständige Updates und sind Mittelwerte aus drei Seeds.

| Kontext | Parameter | CUDA seriell vorher | CUDA seriell danach | CUDA gepackt vorher | CUDA gepackt danach | CPU im gepackten Vergleichslauf |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 572 | 0,152 s | 0,076 s | 0,071 s | 0,039 s | 0,019 s |
| 48 | 2.120 | 0,211 s | 0,128 s | 0,135 s | 0,091 s | 0,071 s |
| 512 | 572 | 1,258 s | 0,579 s | 0,759 s | 0,262 s | 0,160 s |
| 512 | 2.120 | 1,852 s | 1,025 s | 1,281 s | 0,745 s | 0,623 s |

Die gemessene Trainingszeit mit gepacktem CUDA-Backbone sank
um den Faktor 1,48 bis 2,89. Die CPU lag bei den vier
Konfigurationen weiterhin vorn. Die Testverluste stimmten
zwischen den Geräten in allen Attention-Vergleichen auf sechs
Dezimalstellen überein.
[Einzelmessungen einschließlich Standard-Readout](architecture-prose-device-batched-normalization.csv)

## Skalierung mit 96 bis 1.536 Neuronen

`prose-device-scale` misst den vollständigen Trainingspfad mit
LayerNorm, RoPE und Attention auf drei Größen. Der Backbone
verwendet vier Schichten, acht ausgehende Kanten pro Neuron und
vier interne Schritte pro Zeichen. Bei Kontext 128 umfasst jeder
Batch acht Trainingssequenzen und 1.016 Zielzeichen. Bei Kontext
512 sind es sechs Sequenzen und 3.066 Zielzeichen. Beide Varianten
verwenden Fenster 72, zwei Updates und dieselben drei Seeds wie
oben. CUDA bündelt bis zu acht Sequenzen. Die CPU und der Host-Teil
der CUDA-Messung laufen auf einem logischen Kern. Die Streaming-
Inferenz auf dem Testsplit bleibt seriell.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
for context in 128 512
do
  taskset -c 0 Nerva_Tokens/target/release/examples/compare 2 prose-device-scale /tmp/nerva-device-reference-prose.md "$context" 72 8
done
~~~

Die Tabelle enthält Mediane über drei Seeds. Die Trainingszeit
bezieht sich auf beide vollständigen Updates.

| Kontext | Neuronen | Parameter | CPU Training | CUDA Training | CPU Testzeichen/s | CUDA Testzeichen/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 96 | 2.120 | 0,170 s | 0,165 s | 44.735 | 7.479 |
| 128 | 384 | 8.312 | 0,542 s | 0,592 s | 12.343 | 4.046 |
| 128 | 1.536 | 33.080 | 2,095 s | 2,169 s | 3.125 | 1.343 |
| 512 | 96 | 2.120 | 0,449 s | 0,518 s | 46.801 | 7.676 |
| 512 | 384 | 8.312 | 1,674 s | 1,769 s | 12.234 | 3.873 |
| 512 | 1.536 | 33.080 | 6,472 s | 6,512 s | 3.082 | 1.321 |

Bei 1.536 Neuronen und Kontext 512 lagen die Trainingsmediane
weniger als ein Prozent auseinander. Der Abstand änderte bei
dieser Form je nach Seed das Vorzeichen. Der mit der Größe
wachsende Trainingsvorteil für eines der Geräte ist mit diesen
Messungen nicht belegt. Bei serieller Testinferenz erreichte
die CPU je nach Form den 2,33- bis 6,10-fachen Durchsatz.
Die CPU- und CUDA-Testverluste waren in allen 18 Paaren auf
sechs Dezimalstellen gleich. Zwei Updates reichen für
Laufzeit- und Konsistenzmessungen. Die Modellqualität nach
längerem Training wurde in diesem Versuch nicht bewertet.
[36 Einzelmessungen](architecture-prose-device-scale.csv)

## Checkpoint-Replay mit Attention

`prose-attention-replay` vergleicht das vollständige
Backbone-Protokoll mit Replay in Segmenten von 32 Token-Positionen.
Bei sechs Trainingssequenzen mit je 512 Zeichen verwendet der
Versuch 384 Neuronen, LayerNorm, RoPE und Attention-Fenster 72.
Beide Varianten trainieren zwei Updates pro Seed. Die
Readout- und Attention-Gradienten umfassen die ganze Sequenz.
Nur das Backbone-Schrittprotokoll wird neu berechnet.

Die Speicherkennzahl ist der maximale RSS des gesamten
Benchmarkprozesses unter Linux. Er enthält auch Modellaufbau,
Attention-Puffer, Optimierer und Testinferenz. Die Trainingszeit
wird separat für die zwei Updates gemessen. Beide Varianten
verwenden je einen logischen CPU-Kern und dieselben ersten
3.840 normalisierten Zeichen aus dem festgeschriebenen README-Split.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
for segment in full 32
do
  python3 - "$segment" <<'PY'
import resource
import subprocess
import sys

subprocess.run(
    ["taskset", "-c", "0", "Nerva_Tokens/target/release/examples/compare",
     "2", "prose-attention-replay", "/tmp/nerva-device-reference-prose.md", sys.argv[1]],
    check=True,
)
print("peak_rss_kib", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
PY
done
~~~

| Backbone-Protokoll | Maximaler RSS pro Prozess | Trainingszeit im Median |
| --- | ---: | ---: |
| Volle Sequenz | 94,86 MiB | 1,602 s |
| Replay mit 32 Positionen | 12,89 MiB | 2,097 s |

Replay senkte den maximalen RSS in diesem Lauf um 86,4 Prozent.
Die Trainingszeit erhöhte sich um 30,9 Prozent. Die Testverluste
stimmten bei allen drei Seeds auf sechs Dezimalstellen überein.
Der RSS-Wert gehört zum gesamten Prozesslauf und wird in der CSV
bei jedem Seed desselben Laufs wiederholt.
[Einzelmessungen](architecture-prose-attention-replay.csv)

### Begrenzte Attention-Aufzeichnung beim Replay

Bei 511 Vorhersagepositionen, Fenster 72 und Segmentlänge 32
sinkt das obere Limit für gleichzeitig aufgezeichnete
Attention-Wahrscheinlichkeiten von 36.792 auf 2.304. Das Limit
gibt die Zahl der Slots an. Der CPU-Pfad hält für kürzere
Randfenster entsprechend weniger Einträge vor.

Im wiederholten Prozessbenchmark mit Segmentlänge 32 lag der
maximale RSS bei 12,80 MiB gegenüber 12,89 MiB vor der Änderung.
Der Median für zwei Updates lag bei 2,217 statt 2,097 Sekunden.
Bei dieser Konfiguration ist der Unterschied im Gesamt-RSS
klein. Die Testverluste stimmten pro Seed auf sechs
Dezimalstellen überein. Das Blocken gruppiert die Summation
der Gradienten anders. Die Regressionsprüfung verwendet einen
numerischen Vergleich und prüft den Zufallszustand weiterhin
exakt. [Einzelmessungen mit Query-Blöcken](architecture-prose-attention-blocks.csv)

## INT8-Rundung der Synapsenmagnituden

`prose-synapses-int8` trainiert drei Modellgrößen über acht
Updates auf den ersten acht Trainingsblöcken desselben
README-Splits. Danach vergleicht der Benchmark die FP32-Referenz
mit einer Inferenzkopie, deren Synapsenmagnituden über INT8
gerundet wurden. Jede nichtleere Eingangszeile verwendet ihre
eigene Skala. Embedding und Readout bleiben in diesem Versuch
bei FP32. Beide Kopien verarbeiten alle 752 Vorhersagen des
Testabschnitts. Der Vergleich läuft auf einem logischen CPU-Kern.

Die INT8-Bytezahl beschreibt die theoretische Kodierung der
Magnituden mit je einem Byte und vier Bytes pro nichtleerer
Eingangszeile. Der Laufzeitgraph speichert die rekonstruierten
Magnituden weiterhin in FP32. Topologie und Archiv-Overhead
sind in beiden Bytezahlen ausgeklammert.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 8 prose-synapses-int8 /tmp/nerva-device-reference-prose.md
~~~

| Neuronen | FP32 / INT8 Magnitudenbytes | Gleiche Top-1-Vorhersagen | Größte absolute Testverluständerung |
| ---: | ---: | ---: | ---: |
| 96 | 3.072 / 1.152 | 99,96 % | 0,000112 Nats |
| 384 | 12.288 / 4.608 | 99,51 % | 0,000253 Nats |
| 1.536 | 49.152 / 18.432 | 99,60 % | 0,000683 Nats |

Top-1 ist über alle drei Seeds je Größe gemittelt. Die größte
Logit-Abweichung über alle Läufe betrug 0,014669. Die Ergebnisse
zeigen geringe Auswirkungen der Rundung in diesem Prosa-Split.
Sie messen die Qualität einer rekonstruierten FP32-Ausführung
mit gerundeten Gewichten. Ein komprimierter Laufzeitgraph und
seine Geschwindigkeit wurden hier nicht gemessen.
[Neun Einzelmessungen](architecture-prose-synapses-int8.csv)

### Dateigröße mit komprimiertem Synapsenblock

Im CLI-Beispiel wurde dasselbe Modell nach zwei Updates in vier
Varianten exportiert. Die Dateigrößen umfassen Topologie,
Vokabular und Format-Overhead.

| Export | Dateigröße |
| --- | ---: |
| FP32-Referenz | 96.611 Byte |
| INT8-Synapsenblock | 91.996 Byte |
| INT8-Embedding und Readout | 95.630 Byte |
| Alle drei in INT8 | 91.015 Byte |

Der komprimierte Synapsenblock sparte in diesem Export
4.615 Byte. Die Topologie wird weiterhin im bestehenden
Format gespeichert. Der kombinierte Export ließ sich mit
`generate` laden. Die Roundtrip-Tests vergleichen die
Logits mit der gerundeten FP32-Referenz.

### Durchsatz mit kompaktem Laufzeitpuffer

`prose-compact-synapses` trainiert das Modell wie im
INT8-Rundungsversuch und lädt es anschließend aus Archivversion 9.
Der dichte Vergleich verwendet dieselben über INT8 gerundeten
Magnituden in FP32. Vor der Zeitmessung vergleicht der Benchmark
sämtliche Testvorhersagen beider Pfade. Beide Ausführungen
verarbeiten zehn Durchläufe zu je 752 Vorhersagen. Angegeben
sind die Bytes des Kantenamplitudenpuffers ohne die gemeinsame
Topologie und den FP32-Netzwerkgraphen.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features checkpoint
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
archive_dir=$(mktemp -d)
taskset -c 0 Nerva_Tokens/target/release/examples/compare 8 prose-compact-synapses /tmp/nerva-device-reference-prose.md "$archive_dir"
~~~

| Neuronen | Amplitudenpuffer dicht / kompakt | Testzeichen/s dicht / kompakt | Durchsatzverlust |
| ---: | ---: | ---: | ---: |
| 96 | 3.072 / 1.152 Byte | 36.124 / 31.936 | 11,6 % |
| 384 | 12.288 / 4.608 Byte | 14.110 / 12.198 | 13,6 % |
| 1.536 | 49.152 / 18.432 Byte | 3.495 / 2.962 | 15,3 % |

Die Durchsätze sind Mediane aus drei Seeds. Der kompakte Puffer
belegte in allen drei Größen 62,5 Prozent weniger Speicher.
Bei der Aggregation wird die Skala einmal je Zielzeile gelesen
und für deren eingehende Kanten wiederverwendet. Alle Testlogits
stimmten exakt mit der dicht gespeicherten, gerundeten Referenz
überein. Gemessen wurde der CPU-Durchsatz, einschließlich
Backbone und Readout.
[Neun Einzelmessungen](architecture-prose-compact-synapses.csv)

### Vorzeichen im INT8-Laufzeitpuffer

Der Laufzeitpuffer übernimmt die Polarität bereits in die
gespeicherten Codes. Bei Graphen ohne wirksame räumliche Dämpfung
entfällt damit pro Kante die separate Multiplikation mit dem
Polaritätsfaktor. Die oben beschriebenen Messungen wurden mit
demselben Prosa-Split und denselben Modellgrößen wiederholt.

| Neuronen | Testzeichen/s dicht / kompakt | Durchsatzverlust |
| ---: | ---: | ---: |
| 96 | 54.521 / 48.414 | 11,2 % |
| 384 | 13.771 / 12.031 | 12,6 % |
| 1.536 | 3.432 / 2.994 | 12,8 % |

Die Logits stimmten erneut exakt überein. Der Speicherbedarf des
Puffers blieb gleich. Die Differenz zum dichten Puffer fiel im
Wiederholungslauf je nach Größe um 0,4 bis 2,5 Prozentpunkte
kleiner aus. Die Messläufe erfolgten zu unterschiedlichen Zeiten.
[Neun Einzelmessungen](architecture-prose-compact-synapses-signed.csv)

### INT8-Synapsenaggregation auf CUDA

Der optionale Modus vergleicht dasselbe geladene INT8-Archiv
auf zwei CUDA-Ausführungspfaden. Beide verwenden CUDA für
neuronale Übergänge. Die Referenz aggregiert Synapsen auf
dem Host, der zweite Pfad auf dem Gerät. Die Laufzeit lädt
statische Kantenpuffer einmal hoch. Pro Schritt werden
Aktivitäten und Routing-Gates zum Gerät übertragen sowie
Summen und Kantenanzahlen zurückgelesen. Gemessen wurden drei
Testdurchläufe pro Seed nach zwei CPU-Trainingsupdates.

~~~bash
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features checkpoint,cuda
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
archive_dir=$(mktemp -d)
taskset -c 0 Nerva_Tokens/target/release/examples/compare 2 prose-compact-synapses /tmp/nerva-device-reference-prose.md "$archive_dir" cuda
~~~

| Neuronen | Host-Aggregation, Zeichen/s | CUDA-Aggregation, Zeichen/s |
| ---: | ---: | ---: |
| 96 | 15.681 | 6.060 |
| 384 | 7.520 | 4.691 |
| 1.536 | 2.402 | 1.922 |

Die Mediane stammen aus drei Seeds. Alle geprüften Logits
waren exakt gleich. Die zusätzlichen Geräteaufrufe und
Übertragungen entfallen bei der Host-Aggregation. Diese war in
allen drei gemessenen Formen schneller und bleibt der Standard.
Die CSV-Bytes beziehen sich in beiden Fällen auf den kompakten
Host-Puffer. Der zusätzliche Gerätespeicher ist ausgeklammert.
[Neun Einzelmessungen](architecture-prose-compact-cuda-aggregation.csv)

### Gemeinsamer CUDA-Kernel für Aggregation und Zellübergang

Die Wiederholung verwendet dieselben Modellgrößen, Seeds und
Trainingsupdates wie der vorherige CUDA-Aggregationsversuch.
Der neue Gerätepfad führt die INT8-Aggregation, die Addition
externer Eingaben und den kontinuierlichen Zellübergang in
einem Kernel aus. Routing und Zufallszahlen bleiben auf dem
Host. Die Zwischensumme muss vor dem Zellübergang nicht mehr
zum Host und anschließend wieder zum Gerät übertragen werden.

| Neuronen | Host-Aggregation, Zeichen/s | Zwei CUDA-Kernels, Zeichen/s | Gemeinsamer Kernel, Zeichen/s |
| ---: | ---: | ---: | ---: |
| 96 | 15.169 | 6.060 | 7.212 |
| 384 | 7.374 | 4.691 | 5.279 |
| 1.536 | 2.421 | 1.922 | 2.175 |

Die Host-Werte stammen aus der Wiederholungsmessung. Die Werte
für zwei CUDA-Kernels stammen aus dem vorherigen Durchlauf.
Alle Testlogits stimmen exakt mit der Host-Aggregation überein.
Bei 1.536 Neuronen steigt der CUDA-Gerätedurchsatz um rund
13 Prozent. Die Host-Aggregation bleibt bei allen drei
getesteten Formen schneller.
[Einzelmessungen des gemeinsamen Kernels](architecture-prose-compact-cuda-fused.csv)

### Logit-Abstand bei INT8-Synapsenmagnituden

Der Wiederholungslauf nutzt die Konfiguration aus
`prose-synapses-int8`. Für jede Vorhersage wird die größte
absolute Koordinatenänderung der Readout-Features zwischen
FP32- und INT8-Rundung gemessen. Multipliziert mit der
L¹-Norm einer Kopfzeile ergibt sie ein reelles Fehlerbudget
für das entsprechende Logit. Die f64-Diagnose zählt eine
Vorhersage, wenn der Abstand des Gewinners zu jedem
Konkurrenten größer ist als deren gemeinsame Fehlerbudgets.

| Neuronen | Abstandstest erfüllt | Top-1 tatsächlich gleich | Vorhersagen |
| ---: | ---: | ---: | ---: |
| 96 | 2.131 (94,46 %) | 2.255 (99,96 %) | 2.256 |
| 384 | 1.527 (67,69 %) | 2.245 (99,51 %) | 2.256 |
| 1.536 | 1.109 (49,16 %) | 2.247 (99,60 %) | 2.256 |

Keine der durch den Abstandstest erfassten Vorhersagen wich im
FP32-Vergleich ab. Die größte gemessene Feature-Abweichung lag
je nach Modellgröße zwischen 0,01126 und 0,01170. Die einheitliche
Koordinatenschranke erfasst bei den größeren Köpfen einen
kleineren Anteil der tatsächlich stabilen Vorhersagen.
Die Messung verwendet die beobachteten Features beider Läufe.
Das formale Ergebnis gilt für reelle Arithmetik. Die Diagnose
vergleicht ihre Aussage zusätzlich mit dem gemessenen FP32-Top-1.
[Neun Einzelmessungen](architecture-prose-synapses-margin.csv)

### Paarweise Logit-Abstände

Der Wiederholungslauf nutzt die Abweichung jeder einzelnen
Readout-Koordinate. Das Fehlerbudget für den Abstand zwischen
zwei Logits ist das Skalarprodukt aus den absoluten Differenzen
ihrer beiden Gewichtszeilen und den Koordinatenbudgets.
Das Ausgabe-Bias bleibt unverändert. Damit fällt der gemeinsame
Teil der Gewichtszeilen vor der Abschätzung weg.

| Neuronen | Uniformer Abstandstest | Paarweiser Abstandstest | Top-1 tatsächlich gleich |
| ---: | ---: | ---: | ---: |
| 96 | 94,46 % | 97,74 % | 99,96 % |
| 384 | 67,69 % | 96,05 % | 99,51 % |
| 1.536 | 49,16 % | 89,80 % | 99,60 % |

Pro Zeile wurden 2.256 Vorhersagen ausgewertet. Für jede vom
paarweisen Test erfasste Vorhersage blieb der gemessene FP32-Top-1
gleich. Die Prüfung verwendet weiterhin Features aus beiden
Läufen. Sie liefert eine nachträgliche Diagnose in f64 auf
Grundlage der Lean-Schranke für reelle Arithmetik.
[Einzelmessungen](architecture-prose-synapses-pairwise-margin.csv)

### Fehlerbudget aus den Gewichten vor dem INT8-Lauf

Die Runtime berechnet eine Schranke für die Aktivitätsabweichung
aus der größten Zeilensumme der absoluten Amplitudenänderungen
und dem Gain der FP32-Referenz. Die Sequenzen starten bei
gleichem Zustand. Beide Läufe nutzen dieselben Eingaben,
denselben Zufallsstrom und eine feste Iterationstiefe.
Mit jedem internen Schritt wird das Budget fortgeschrieben.
Der INT8-Readout geht erst in die anschließende Validierung
ein. Die Tabelle enthält jeweils den Bereich über drei Seeds.

| Neuronen | Geschätzter Referenz-Gain | Maximaler Aktivitätsfehler laut Budget | Maximaler gemessener Aktivitätsfehler |
| ---: | ---: | ---: | ---: |
| 96 | 0,9494–0,9503 | 0,03126–0,03426 | 0,000327–0,000372 |
| 384 | 0,9501–0,9502 | 0,03205–0,03690 | 0,000367–0,000440 |
| 1.536 | 0,9482–0,9489 | 0,03252–0,03398 | 0,000383–0,000419 |

Alle beobachteten Abweichungen lagen innerhalb der Schätzung.
Die globale Schranke setzt für die synaptischen Beiträge
Aktivitäten bis eins an. Die gemessenen Abweichungen waren
wesentlich kleiner. Nach der Umrechnung durch die zentrierte
Auslese bestätigte das globale Budget in diesem Versuch
keine Top-1-Vorhersage. Die Rechnung modelliert reelle
Arithmetik und wird gegen den FP32-Lauf geprüft.
[Neun Einzelmessungen](architecture-prose-synapses-backbone-budget.csv)

### Fehlerbudget entlang der FP32-Trajektorie

Die Wiederholung verwendet den gleichen Lauf wie der globale
Backbone-Versuch. Pro Schritt berechnet die Diagnose die
signierte Differenz der synaptischen Beiträge mit den
Aktivitäten und Gates des FP32-Referenzlaufs. Auch die
INT8-Gewichte sind bekannt. Die tatsächlichen Aktivitäten
des INT8-Modells dienen ausschließlich der anschließenden
Validierung. Als Gain für den Abstand zwischen den Trajektorien
verwendet die Rechnung die Schranke des gerundeten Backbones.
Für die Top-1-Diagnose wird das Aktivitätsbudget über die
Zentrierung und einen Vergleich der Kopfzeilen übertragen.

| Neuronen | Maximales Aktivitätsbudget je Seed | Top-1-Abstandstest bestanden | Vorhersagen |
| ---: | ---: | ---: | ---: |
| 96 | 0,004065–0,004389 | 732 (32,45 %) | 2.256 |
| 384 | 0,004270–0,004891 | 24 (1,06 %) | 2.256 |
| 1.536 | 0,004422–0,004696 | 18 (0,80 %) | 2.256 |

Gegenüber dem globalen Budget sank die maximale Schranke je
Lauf um den Faktor 7,09 bis 8,64. Alle beobachteten Abweichungen
blieben darunter. Bei keiner der vom Abstandstest erfassten
Vorhersagen änderte sich der gemessene FP32-Top-1. Die
Rechnung setzt dieselben Eingaben, denselben Zufallsstrom
und eine feste Iterationstiefe voraus. Sie modelliert die
Übergänge in reeller Arithmetik.
[Neun Einzelmessungen](architecture-prose-synapses-trajectory-budget.csv)

### Fehlerbudget pro Neuron

Auf denselben Testsequenzen schreibt die Diagnose pro Neuron
separate Fehlerschranken für Aktivität und langsamen Zustand fort.
Sie verwendet die Referenzaktivität, die Referenz-Gates und die
gerundeten Gewichte. Bei einem Readout mit `d` Koordinaten wirkt
der Fehler der eigenen Koordinate mit dem Faktor `1 - 1/d`.
Die übrigen Koordinaten tragen je `1/d` bei. Anschließend wird
durch die kalibrierte Readout-Skala geteilt.

| Neuronen | Gemeinsames Aktivitätsbudget | Koordinatenweises Aktivitätsbudget | Vorhersagen |
| ---: | ---: | ---: | ---: |
| 96 | 732 (32,45 %) | 2.072 (91,84 %) | 2.256 |
| 384 | 24 (1,06 %) | 1.480 (65,60 %) | 2.256 |
| 1.536 | 18 (0,80 %) | 1.181 (52,35 %) | 2.256 |

Die Tabelle zählt bestandene Top-1-Abstandstests. Bei allen
bestandenen Tests stimmten die gemessenen Top-1-Vorhersagen
überein. Die beobachteten Abweichungen der Readout-Features
lagen innerhalb des berechneten Budgets zuzüglich der
numerischen Prüftoleranz von `1e-5`. Die Rechnung verwendet
stetiges Routing, feste Iterationstiefe und denselben Zufallsstrom
bei gleichen Eingaben. Sie modelliert Übergänge in reeller
Arithmetik. [Neun Einzelmessungen](architecture-prose-synapses-coordinate-budget.csv)

### Gemeinsame Mittelwertkorrektur im Logit-Abstand

Für jeden Konkurrenten zieht die Diagnose den Mittelwert von
der Differenz der beiden Kopfzeilen ab. Erst dann summiert sie
die absoluten Koeffizienten, gewichtet mit den Fehlerradien der
rohen Aktivitäten und geteilt durch die Readout-Skala. So bleibt
die gemeinsame Mittelwertkorrektur der Features in der Rechnung
erhalten. Lean beweist diese Umformung und die Fehlerschranke
in reeller Arithmetik.

| Neuronen | Abstandstest nach Feature-Zentrierung | Abstandstest direkt aus Aktivitäten | Vorhersagen |
| ---: | ---: | ---: | ---: |
| 96 | 2.072 (91,84 %) | 2.155 (95,52 %) | 2.256 |
| 384 | 1.480 (65,60 %) | 1.903 (84,35 %) | 2.256 |
| 1.536 | 1.181 (52,35 %) | 1.640 (72,70 %) | 2.256 |

Alle bestandenen Tests stimmten mit den gemessenen
Top-1-Ergebnissen beider Läufe überein.
[Neun Einzelmessungen](architecture-prose-synapses-centered-activity.csv)

### Referenz-Gates im Aktivitätsbudget

Die Diagnose gewichtet den Fehler der Quellaktivität mit
`min(1, Referenz-Gate + Gate-Fehler)`, der Obergrenze für
das Gate des gerundeten Modells. Der Gate-Fehler selbst wird
mit dem Betrag der FP32-Quellaktivität gewichtet. Lean
bestätigt die lokale Schranke in reeller Arithmetik.

| Neuronen | Bisheriger Abstandstest | Mit lokaler Gate-Obergrenze | Vorhersagen |
| ---: | ---: | ---: | ---: |
| 96 | 2.155 (95,52 %) | 2.187 (96,94 %) | 2.256 |
| 384 | 1.903 (84,35 %) | 2.083 (92,33 %) | 2.256 |
| 1.536 | 1.640 (72,70 %) | 1.948 (86,35 %) | 2.256 |

Bei allen bestandenen Tests stimmten die gemessenen
Top-1-Ergebnisse überein. [Neun Einzelmessungen](architecture-prose-synapses-gate-bound.csv)

### INT8 mit Top-4-Routing

`prose-synapses-top-k` verwendet dieselbe Datenteilung und
dieselben Modellgrößen wie `prose-synapses-int8`. Der Modus
übernimmt den kalibrierten Graphen, initialisiert die
Token-Parameter über den Graphimport und trainiert acht
Updates mit einem Budget von vier Kanten pro Zielneuron.
Beide Inferenzläufe verwenden jeweils vier interne Schritte.
Die Messung zählt eine geänderte Auswahl, wenn sich die
positiven Kanten nach einer Token-Position unterscheiden.
Die Auswahl für frühere interne Schritte geht nicht in
diesen Zähler ein. Die Diagnose prüft nach jeder Position
alle Aktivitäts- und Readout-Abweichungen mit numerischer
Toleranz `1e-5`.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 8 prose-synapses-top-k /tmp/nerva-device-reference-prose.md
~~~

| Neuronen | Positionen mit anderer Kantenauswahl | Gleiche Top-1-Vorhersagen | Bestandene Abstandstests |
| ---: | ---: | ---: | ---: |
| 96 | 823 (36,48 %) | 2.247 (99,60 %) | 15 (0,66 %) |
| 384 | 1.874 (83,07 %) | 2.228 (98,76 %) | 0 (0,00 %) |
| 1.536 | 2.252 (99,82 %) | 2.240 (99,29 %) | 0 (0,00 %) |

Jede Zeile fasst 2.256 Positionen aus drei Seeds zusammen.
Die größte beobachtete Aktivitätsabweichung betrug 0,00931408.
Alle beobachteten Abweichungen lagen innerhalb der jeweiligen
Schranken zuzüglich Prüftoleranz. Die Fehlerschranke für das
Readout erreichte dagegen bis zu 13,27327766. Bei den größeren
Graphen reicht der Logit-Abstand in diesem Versuch für keinen
Nachweis aus. Alle 15 bestandenen Tests bei 96 Neuronen stimmten
mit den gemessenen Top-1-Ergebnissen überein.
[Neun Einzelmessungen](architecture-prose-synapses-top-k.csv)

#### Rangschranken pro Kante

Die Diagnose vergleicht jede Kante mit dem best- und
schlechtestmöglichen Rang ihrer Konkurrenten und nutzt
dieselbe Tie-Break-Regel wie die Runtime. Bei einem
positiven Roh-Gate-Fehler erweitert die numerische
Diagnose das Intervall um achtmal `f32::EPSILON`.
Damit berücksichtigt sie den Einfluss kleiner
Rundungsabweichungen auf die diskrete Auswahl im
Benchmark. Eine vollständige FP32-Rundungsanalyse bleibt offen.

| Neuronen | Bestandene Abstandstests mit zeilenweiser Prüfung | Mit Rangschranken pro Kante |
| ---: | ---: | ---: |
| 96 | 15 (0,66 %) | 1.329 (58,91 %) |
| 384 | 0 (0,00 %) | 373 (16,53 %) |
| 1.536 | 0 (0,00 %) | 377 (16,71 %) |

Jede Zeile umfasst 2.256 Vorhersagen. Die größte
Readout-Schranke über alle neun Läufe sank von 13,2733
auf 1,7098. Die gemessenen Abweichungen lagen innerhalb
der Schranken zuzüglich Prüftoleranz. Bei allen bestandenen
Abstandstests stimmten die gemessenen Top-1-Ergebnisse überein.
[Neun Einzelmessungen](architecture-prose-synapses-top-k-ranked.csv)

#### Zeilenschranken mit freien Eingangsplätzen

Die Diagnose summiert zunächst die Intervalle der sicher
ausgewählten Beiträge. Für die freien Plätze addiert sie die
kleinsten möglichen negativen beziehungsweise die größten
möglichen positiven Beiträge. Damit berücksichtigt sie die
Obergrenze für gleichzeitig aktive Kanten. Die Runtime
verwendet die engere der Zeilenschranke und der bisherigen
Summe einzelner Kantenfehler.

| Neuronen | Rangschranken pro Kante | Zusätzlich begrenzte Eingangsplätze |
| ---: | ---: | ---: |
| 96 | 1.329 (58,91 %) | 1.906 (84,49 %) |
| 384 | 373 (16,53 %) | 1.443 (63,96 %) |
| 1.536 | 377 (16,71 %) | 1.465 (64,94 %) |

Jede Zeile umfasst 2.256 Vorhersagen. Die größte
Readout-Schranke sank über alle neun Läufe von 1,7098
auf 0,7200. Die beobachteten Abweichungen lagen innerhalb
der Schranken zuzüglich Prüftoleranz. Bei allen bestandenen
Abstandstests stimmten die gemessenen Top-1-Ergebnisse überein.
[Neun Einzelmessungen](architecture-prose-synapses-top-k-slots.csv)

#### Garantierte Mindestbelegung

Die Zahl der strikt positiven Gate-Untergrenzen bestimmt,
wie viele Plätze mindestens belegt sind. Für die freien
Plätze zwischen dieser Mindestzahl und dem Top-4-Limit
berücksichtigt die Zeilenschranke weiterhin die Möglichkeit
eines Nullbeitrags. Beiträge innerhalb der garantierten
Mindestbelegung behalten ihr Vorzeichen. Dadurch fließen
auch die Beiträge ein, die den jeweiligen Extremwert
begrenzen.

| Neuronen | Mit Obergrenze für freie Plätze | Zusätzlich mit Mindestbelegung |
| ---: | ---: | ---: |
| 96 | 1.906 (84,49 %) | 2.058 (91,22 %) |
| 384 | 1.443 (63,96 %) | 1.694 (75,09 %) |
| 1.536 | 1.465 (64,94 %) | 1.708 (75,71 %) |

Jede Zeile umfasst 2.256 Vorhersagen. Die größte
Readout-Schranke über alle neun Läufe sank von 0,7200 auf 0,5551.
Alle gemessenen Abweichungen lagen innerhalb der Schranken
zuzüglich Prüftoleranz. Bei allen bestandenen Abstandstests
stimmten die gemessenen Top-1-Ergebnisse überein.
[Neun Einzelmessungen](architecture-prose-synapses-top-k-min-slots.csv)

## CUDA-Streaming-Inferenz über den vollständigen Token-Pfad

`prose-device-inference` trainiert pro Größe und Seed ein
Modell auf der CPU. Die Messung lädt für CPU und CUDA denselben
Checkpoint und verarbeitet die Testsequenzen im Inferenzmodus.
Der Readout verwendet ein kausales Fenster mit RoPE-Basis
10.000, Mischgewicht 0,5, erlernten diagonalen Projektionen
und acht erlernten Abstandsbins. Zwei Trainingsupdates
verwenden jeweils die ersten zwei Trainingsblöcke. Der Test
umfasst 766 vorhergesagte Zeichen aus zwei getrennten Blöcken.
Nach einem Aufwärmdurchlauf misst der Benchmark den Median
aus fünf vollständigen Testdurchläufen, einschließlich
Backbone, Attention, Ausgabeprojektion und Verlustauswertung.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare --features cuda
taskset -c 0 Nerva_Tokens/target/release/examples/compare 2 prose-device-inference /tmp/nerva-device-reference-prose.md 512 512
~~~

Für die CUDA-Referenz wurde in einer separaten Kopie derselben
Quellen nur die Vorberechnung der Key-Scores deaktiviert.
Dazu wurde in `NERVA/src/compute/cuda/attention.rs`
`scores_ready` im Gerätesitzungspfad auf `0` gesetzt.
Beide Builds verwendeten den geräteresidenten Cache und liefen
nacheinander auf derselben RTX 3060 mit auf Kern 0 gebundenem
Host-Prozess.

| Neuronen | CPU Zeichen/s | CUDA vorher Zeichen/s | CUDA mit parallelen Scores Zeichen/s | CUDA-Zuwachs |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 38.165 | 9.510 | 10.292 | 8,2 % |
| 384 | 9.807 | 4.318 | 4.887 | 13,2 % |
| 1.536 | 2.446 | 1.308 | 1.580 | 20,8 % |

Die Tabelle zeigt den Median über drei Seeds. CPU-Werte
stammen aus dem Build mit parallelen Scores. Die beiden
CUDA-Builds meldeten für jeden Seed denselben Testverlust
auf acht Nachkommastellen. Der größte Unterschied zwischen
CPU und CUDA betrug rund `3e-8` Nats pro Zeichen.
Die CPU erreichte in allen drei Größen den höheren
absoluten Durchsatz. [Referenzläufe](architecture-prose-device-inference-single-warp.csv)
[Optimierte Läufe](architecture-prose-device-inference-current.csv)

## Neuronenwiederverwendung bei gleichem Kantenbudget

`prose-edge-budget` misst zwei feste NERVA-Budgets mit
3.072 oder 12.288 Kantenbesuchen je Token. Bei jedem Budget
verändert der Versuch Neuronenzahl oder Verbindungsgrad
und gleicht die Differenz über die Iterationstiefe aus.
Ein zweiter Vergleichspunkt ist ein kausaler Transformer
mit möglichst gleicher Parameterzahl wie die NERVA-Variante
mit vier Iterationen. Der Transformer wird nach Parametern
zugeordnet. Die Kantenbesuche sind nur ein Maß für den
NERVA-Backbone. Zellübergänge, Projektionen und tatsächliche
Trainingszeit werden getrennt betrachtet.

Jede Variante trainiert 16 Updates über dieselben ersten
acht Trainingsblöcke. Der Test umfasst 752 Vorhersagen des
gehaltenen README-Abschnitts. Drei Seeds laufen auf
einem logischen Kern. Die NERVA-Varianten werden vor dem
Training jeweils für ihre eigene Topologie und Tiefe
kalibriert.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 16 prose-edge-budget /tmp/nerva-device-reference-prose.md
~~~

| NERVA-Budget | Architektur | Neuronen | Grad | Schritte | Parameter | Testverlust | Training in s | Testzeichen/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.072 | NERVA | 48 | 8 | 8 | 1.088 | 2,8346 | 0,3621 | 56.199 |
| 3.072 | NERVA | 96 | 4 | 8 | 1.736 | 2,7142 | 0,4187 | 45.260 |
| 3.072 | NERVA | 96 | 8 | 4 | 2.120 | 2,7876 | 0,3557 | 57.185 |
| 3.072 | NERVA | 96 | 16 | 2 | 2.888 | 2,8656 | 0,3304 | 66.034 |
| 3.072 | NERVA | 192 | 8 | 2 | 4.184 | 2,9997 | 0,3738 | 55.898 |
| 3.072 | Transformer | | | | 2.115 | 2,9715 | 0,0121 | 966.316 |
| 12.288 | NERVA | 192 | 8 | 8 | 4.184 | 2,8526 | 1,3888 | 14.566 |
| 12.288 | NERVA | 384 | 4 | 8 | 6.776 | 3,0633 | 1,6532 | 11.167 |
| 12.288 | NERVA | 384 | 8 | 4 | 8.312 | 3,0667 | 1,4217 | 14.264 |
| 12.288 | NERVA | 384 | 16 | 2 | 11.384 | 3,2988 | 1,3197 | 15.964 |
| 12.288 | NERVA | 768 | 8 | 2 | 16.568 | 3,5878 | 1,4848 | 14.040 |
| 12.288 | Transformer | | | | 8.315 | 2,8432 | 0,0351 | 300.328 |

Die Tabelle zeigt Mediane aus drei Seeds. Bei 12.288
Kantenbesuchen lieferten 192 Neuronen mit acht Schritten
in allen drei Seeds einen niedrigeren Testverlust als
384 Neuronen mit vier Schritten. Die Parameterzahl sank
von 8.312 auf 4.184. Bei 3.072 Kantenbesuchen schnitt
hingegen innerhalb von NERVA die Variante mit 96 Neuronen,
Grad vier und acht Schritten im Median am besten ab.
Beim größeren Budget erzielte der Transformer den
niedrigsten Medianverlust und benötigte für dieselbe Zahl
von Updates deutlich weniger Zeit. Die Ergebnisse vergleichen
einen festen Trainingshorizont auf diesem Split. Gleiche
Kantenbesuche gleichen die Kosten der Zellupdates und der
Ausgabeprojektion nicht an.
[36 Einzelmessungen](architecture-prose-edge-budget.csv)

### Gleiche CPU-Trainingszeit

`prose-edge-budget-time` verwendet dieselben Modellvarianten,
Seeds, Trainingsblöcke und Testsequenzen. Jede Variante trainiert
für 1.500 Millisekunden. Das letzte begonnene Batchupdate wird
vollständig ausgeführt. Die CSV erfasst die tatsächliche
Trainingszeit und die Zahl abgeschlossener Updates.
Modellaufbau, Kalibrierung, Auswertung und Aufwärmen der
Durchsatzmessung liegen außerhalb des Zeitbudgets.

~~~bash
git -C NERVA show bb75c3c:README.md > /tmp/nerva-device-reference-prose.md
cargo build --manifest-path Nerva_Tokens/Cargo.toml --offline --locked --release --example compare
taskset -c 0 Nerva_Tokens/target/release/examples/compare 1500 prose-edge-budget-time /tmp/nerva-device-reference-prose.md
~~~

### Checkpoint-Auswahl bei gleichem Zeitbudget

`prose-edge-budget-validated` verwendet dieselben acht
Trainingsblöcke und hält zusätzlich die nächsten acht
Blöcke des Trainingsabschnitts für die Validierung zurück.
Die Auswahl prüft die Initialisierung, jedes fünfte Update
und das letzte vollständig ausgeführte Update beim Erreichen
des Zeitlimits. Aktualisierung des Modells, Validierung und
Speicherung des besten Checkpoints zählen zur Vorgabe von
1.500 Millisekunden. Der separate Testabschnitt wird erst
nach Wiederherstellung des gewählten Checkpoints ausgewertet.

~~~bash
taskset -c 0 Nerva_Tokens/target/release/examples/compare 1500 prose-edge-budget-validated /tmp/nerva-device-reference-prose.md
~~~

| Kantenbudget | Modell | Updates am Zeitlimit¹ | Testverlust am Zeitlimit | Gewähltes Update | Testverlust mit Auswahl |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3072 | NERVA 48 / 8 / 8 | 59 | 2,7705 | 30 | 2,7079 |
| 3072 | NERVA 96 / 4 / 8 | 57 | 2,9507 | 15 | 2,7205 |
| 3072 | NERVA 96 / 8 / 4 | 67 | 3,0936 | 20 | 2,7675 |
| 3072 | NERVA 96 / 16 / 2 | 72 | 3,2682 | 10 | 2,8977 |
| 3072 | NERVA 192 / 8 / 2 | 63 | 3,7992 | 5 | 2,8674 |
| 3072 | Transformer | 1928 | 41,3426 | 35 | 2,8567 |
| 12288 | NERVA 192 / 8 / 8 | 17 | 2,8526 | 10 | 2,8266 |
| 12288 | NERVA 384 / 4 / 8 | 15 | 3,0328 | 5 | 2,8117 |
| 12288 | NERVA 384 / 8 / 4 | 17 | 3,0667 | 5 | 2,7887 |
| 12288 | NERVA 384 / 16 / 2 | 18 | 3,3409 | 5 | 2,9693 |
| 12288 | NERVA 768 / 8 / 2 | 16 | 3,5878 | 5 | 3,2428 |
| 12288 | Transformer | 669 | 24,2680 | 20 | 2,8298 |

¹ Der Lauf ohne Checkpoint-Auswahl. Alle Werte sind Mediane über drei Seeds.

Die NERVA-Zahlen im Modellnamen geben Neuronen, Grad und
interne Schritte an. Beim kleineren Budget erreicht die
Variante mit 48 Neuronen und acht Schritten den niedrigsten
Medianverlust mit Validierung. Beim größeren Budget liegt
die Variante mit 384 Neuronen und vier Schritten vorn.
Damit kehrt sich dort die Reihenfolge gegenüber dem
Vergleich der Endstände nach 16 Updates um. Die hohen
Transformer-Endverluste beim Ausschöpfen der Zeit gehen
mit mehr Updates einher. Mit separater Validierung liegen
die ausgewählten Transformer-Checkpoints deutlich früher.
Das längste Training einschließlich Validierung dauerte
1,612 Sekunden.

[36 Endstände](architecture-prose-edge-budget-time.csv)
[36 validierte Vergleiche](architecture-prose-edge-budget-validated.csv)
