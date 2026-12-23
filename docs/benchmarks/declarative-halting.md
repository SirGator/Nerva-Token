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

## Top-1-Attention mit und ohne Positionshinweis

```sh
cargo run --release --locked --example halting_copy -- --attention > halting-copy-attention.csv
cargo run --release --locked --example halting_copy -- --attention-prior > halting-copy-attention-prior.csv
```

Beide Modi ersetzen den diagonalen Speicher durch kausale Top-1-Attention
mit Mischgewicht 1. Sie verwenden dieselben drei Seeds, Datensplits,
120 Trainingsupdates und den gleichen Auswahltest für die Halteregel.
Die Bias-Tabelle startet entweder bei null oder erhält am bekannten
Kopierabstand einen Logit-Bias von 8. Der Hinweis ergibt sich aus der
Position des Trenners und der Aufgabenstruktur. Er enthält keine
Nutzsymbole. Die Bias-Tabelle und die diagonalen Projektionen sind in
beiden Varianten trainierbar. In allen vier Vergleichen wählt die
Validierung die Toleranz 0,1.
[Rohdaten ohne Positionshinweis](halting-copy-attention.csv)
[Rohdaten mit Positionshinweis](halting-copy-attention-prior.csv)

| Verzögerung | Positionshinweis | Regel | Mittlerer Testverlust | Testtreffer | Mediane Laufzeit |
| ---: | --- | --- | ---: | ---: | ---: |
| 4 | Aus | Fest | 1,1115 | 51/180 | 791 µs |
| 4 | Aus | Adaptiv | 1,1073 | 53/180 | 483 µs |
| 16 | Aus | Fest | 1,1115 | 51/180 | 1.608 µs |
| 16 | Aus | Adaptiv | 1,1069 | 53/180 | 795 µs |
| 4 | An | Fest | 0,0855 | 176/180 | 780 µs |
| 4 | An | Adaptiv | 0,0373 | 180/180 | 496 µs |
| 16 | An | Fest | 0,0855 | 176/180 | 1.574 µs |
| 16 | An | Adaptiv | 0,0373 | 180/180 | 805 µs |

Mit dem Positionshinweis lernt das Modell die vorgegebene Auswahl
in Zieltoken umzusetzen. Die Ablation bleibt unter der Zufallsreferenz.
Der Befund zur Halteregel gilt für diesen positionsgestützten
Abruf bei den getesteten Längen. Eine Generalisierung auf unbekannte
Abrufabstände wurde nicht geprüft.

## Freie Generierung auf dem Testsplit

Die drei obigen Aufrufe liefern jetzt zusätzlich `generated_exact`
und `generated_correct`. Nach Auswahl der Halteregel endet der
Prompt direkt nach dem letzten Trennzeichen. Der Greedy-Decoder
erzeugt vier Nutzsymbole, wobei jeder Schritt die vorherige
Modellausgabe verwendet. `generated_exact` zählt vollständig
korrekte Folgen und `generated_correct` zählt korrekte Positionen.
Die bisherigen Verluste und Treffer aus Teacher Forcing werden
unverändert zusätzlich gemeldet. Die ausgewiesene Laufzeit bezieht
sich weiterhin auf die gepackte Auswertung mit Teacher Forcing.

Die Zahlen sind für beide getesteten Verzögerungen gleich und
summieren je Verzögerung über die drei Seeds und 15 Testfolgen.

| Readout | Exakte Folgen fest | Exakte Folgen adaptiv | Korrekte Positionen fest | Korrekte Positionen adaptiv |
| --- | ---: | ---: | ---: | ---: |
| Mehrskalig | 0/45 | 0/45 | 63/180 | 63/180 |
| Top-1 ohne Positionshinweis | 0/45 | 0/45 | 70/180 | 70/180 |
| Top-1 mit Positionshinweis | 41/45 | 45/45 | 174/180 | 180/180 |

Die vollständigen Folgen zeigen, dass positionsweise Treffer bei
den Kontrollvarianten keine erfolgreiche Kopie ergeben.
[Mehrskalige Rohdaten](halting-copy-generated-multiscale.csv)
[Top-1 ohne Hinweis](halting-copy-generated-attention.csv)
[Top-1 mit Hinweis](halting-copy-generated-attention-prior.csv)

## Score-Abstände am richtigen Kopier-Key

Die Aufrufe für Top-1-Attention liefern zusätzlich minimale
Score-Abstände für den richtigen Kopier-Key. Pro Verzögerung und
Halteregel werden über die drei Seeds 180 beaufsichtigte
Testabfragen im Host-KV-Fenster untersucht. Die Diagnose verwendet
dieselben vorberechneten Query- und Key-Vektoren sowie dieselbe
Distanzzuordnung für den Bias wie das eigentliche Attention-Scoring.
Sie läuft außerhalb der ausgewiesenen Zeitmessung. Der
Biasspielraum ist die kleinste Biasdifferenz zu einem Rivalen
abzüglich des doppelten maximalen Betrags der Inhaltsscores.
Der tatsächliche Abstand enthält die konkreten Inhaltsscores.

| Positionshinweis | Verzögerung | Regel | Minimaler Biasspielraum | Minimaler tatsächlicher Abstand |
| --- | ---: | --- | ---: | ---: |
| Aus | 4 | Fest | −15,5392 | −4,2614 |
| Aus | 4 | Adaptiv | −14,9846 | −3,6781 |
| Aus | 16 | Fest | −15,5392 | −4,2614 |
| Aus | 16 | Adaptiv | −14,9846 | −3,6703 |
| An | 4 | Fest | −8,5924 | −0,7433 |
| An | 4 | Adaptiv | −8,0054 | 0,1936 |
| An | 16 | Fest | −8,5924 | −0,7433 |
| An | 16 | Adaptiv | −8,0051 | 0,1925 |

Der pauschale Biasspielraum bleibt in allen Konfigurationen negativ.
Mit Positionshinweis und adaptiver Halteregel gewinnt der richtige
Key dennoch bei sämtlichen gemessenen Abfragen strikt.
[Rohdaten ohne Hinweis](halting-copy-margin-attention.csv)
[Rohdaten mit Hinweis](halting-copy-margin-attention-prior.csv)

## Kontrolle mit konstanter verkürzter Tiefe

```sh
cargo run --release --locked --example halting_copy -- --attention-prior --depth-ablation > halting-copy-constant-depth.csv
```

Der Zusatzlauf verwendet dieselben trainierten Positionshinweis-Modelle
und ergänzt konstante Tiefen von eins bis drei. Der Budget-Halter
stoppt nach dem konfigurierten Minimum bei Updatebudget null. Damit
bleibt das Modelllimit vier erhalten, während die ausgeführte Tiefe
konstant ist. Auf der Validierung wird die kürzeste feste Tiefe nach
demselben Qualitätskriterium wie beim adaptiven Kandidaten gewählt.
Die Tiefen eins und zwei verfehlen das Kriterium bei beiden
Verzögerungen. Die Iterationszahlen stammen aus der separaten
seriellen Host-Diagnose und zählen auch den Prompt.

| Verzögerung | Regel | Mittlerer Testverlust | Exakte freie Kopien | Interne Schritte |
| ---: | --- | ---: | ---: | ---: |
| 4 | Konstant vier | 0,0855 | 41/45 | 2.160 |
| 4 | Konstant drei | 0,0382 | 45/45 | 1.620 |
| 4 | Adaptiv | 0,0373 | 45/45 | 1.193 |
| 16 | Konstant vier | 0,0855 | 41/45 | 4.320 |
| 16 | Konstant drei | 0,0382 | 45/45 | 3.240 |
| 16 | Adaptiv | 0,0373 | 45/45 | 1.733 |

Die konstant verkürzte Tiefe erreicht dieselbe Anzahl vollständiger
Kopien wie die adaptive Regel. Die adaptive Regel benötigt gegenüber
drei Schritten pro Token rund 26 % beziehungsweise 47 % weniger
interne Schritte. Der Vergleich gilt für positionsgestützten
Abruf und diese beiden Testverzögerungen.
[Rohdaten](halting-copy-constant-depth.csv)

## Transfer auf ungesehene Verzögerungen

```sh
cargo run --release --locked --example halting_copy -- --attention-prior --delay-transfer > halting-copy-delay-transfer.csv
```

Die drei Modelle für Verzögerung 16 werden nach Training und
Regelauswahl unverändert auf Verzögerungen 0, 8, 12 und 18 geprüft.
Alle Testfolgen stammen aus den 15 vom Training getrennten Payloads.
Für jede neue Verzögerung folgt eine gezielte Intervention: Der
gelernte Biaswert an der ursprünglichen Position wird mit dem Wert
an der neuen Zielposition vertauscht. Das Experiment gibt dem Modell
somit den neuen Abrufabstand explizit vor. Alle übrigen Parameter und
die Fensterbreite bleiben für beide Varianten gleich.

| Verzögerung | Eingefroren fest | Eingefroren adaptiv | Bias verschoben fest | Bias verschoben adaptiv |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0/45 | 0/45 | 41/45 | 45/45 |
| 8 | 0/45 | 0/45 | 41/45 | 45/45 |
| 12 | 0/45 | 0/45 | 41/45 | 45/45 |
| 18 | 0/45 | 0/45 | 41/45 | 45/45 |

Die Tabelle zählt vollständig korrekte frei generierte Kopien über
drei Seeds. Eingefrorene Parameter zeigen bei keinem neuen Abstand
eine vollständige Kopie. Nach Verschieben des Bias generalisiert der
Abruf auf die geprüften Abstände, sofern der Abstand vorgegeben wird.
Ein Wiederholungslauf reproduzierte alle Werte außer der Laufzeit.
[Rohdaten](halting-copy-delay-transfer.csv)

## Gemeinsames Training auf zwei Abrufabständen

```sh
cargo run --release --locked --example halting_copy -- --attention --mixed-delays
cargo run --release --locked --example halting_copy -- --attention-prior --mixed-delays
```

Je Seed trainiert ein gemeinsames Top-1-Modell auf den Verzögerungen
4 und 16. Jede Epoche enthält sechs Updates je Verzögerung, insgesamt
also 240 Updates. Zu beiden Abständen gehören dieselben 54 Trainings-
Payloads, zwölf Validierungs-Payloads und 15 Test-Payloads. Auf den
zusätzlichen Testabständen 0, 8, 12 und 18 werden nur die 15
Test-Payloads verwendet. Die Validierung aggregiert beide
Trainingsabstände und wählt in beiden Biasvarianten Toleranz 0,1.
In der Vorwissensvariante starten beide korrekten Bias-Bins bei 8,
in der Kontrolle alle Bins bei null. Alle Testauswertungen behalten
die trainierte Bias-Tabelle unverändert bei.

| Testverzögerung | Ohne Hinweis fest | Ohne Hinweis adaptiv | Zwei Bias-Bins fest | Zwei Bias-Bins adaptiv |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0/45 | 1/45 | 0/45 | 0/45 |
| 4 | 0/45 | 0/45 | 36/45 | 43/45 |
| 8 | 0/45 | 0/45 | 0/45 | 0/45 |
| 12 | 0/45 | 0/45 | 0/45 | 0/45 |
| 16 | 0/45 | 0/45 | 0/45 | 3/45 |
| 18 | 0/45 | 0/45 | 0/45 | 0/45 |

Die Tabelle zählt vollständig korrekte frei generierte Kopien über
drei Seeds. Das Modell mit Positionshinweis ist bei Verzögerung 4
deutlich erfolgreicher als bei 16, obwohl beide Abstände in Training
und Positionsbias vertreten sind. Die Resultate zeigen in diesem
Versuch keine zuverlässige Übertragung auf ungesehene Abstände.
[Rohdaten ohne Hinweis](halting-copy-mixed-attention.csv)
[Rohdaten mit zwei Bias-Bins](halting-copy-mixed-attention-prior.csv)

## Konvergenzbasierte Tiefe auf Buchtext

Die CPU-Probe verwendet zwei eingefrorene NERVA-Medium-Exporte
von Update 4.096 mit 5.001.712 Parametern, BPE mit 4.096 Tokens
und zwei internen Schritten als harter Modellgrenze. Gegen die
feste Tiefe zwei und einen festen frühen Stopp nach Schritt eins
prüft sie, ob der vorhandene Konvergenzhalter bei unveränderten
Gewichten interne Schritte mit geringem Qualitätsverlust spart.
Je Buch bewertet sie die ersten 1.024 Zielübergänge in vier
unabhängig zurückgesetzten Fenstern. Die Zeitmessung umfasst
die serielle Vorhersage. Ein separater deterministischer Durchlauf
zählt die ausgeführten Schritte. Die Zähler messen keine FLOPs.

Die Validierung verwendet Buch 514. Eine adaptive Regel kommt
infrage, wenn ihr Verlust in jedem Seed höchstens 0,01 Nats
pro Token über der vollen Tiefe liegt und mindestens zwei Prozent
der Tokens je Tiefe ausführt. Unter zulässigen Regeln entscheidet
die niedrigste gemeinsame Schrittzahl, bei Gleichstand die
niedrigere Toleranz. Der erste Validierungslauf reichte bis
Toleranz `1,0`. Ein zweites Raster reichte bis `2,0` und wurde
vor der Testauswertung ergänzt.

| Regel | Verlust Seed 37 | Schritte Seed 37 | Verlust Seed 91 | Schritte Seed 91 |
| --- | ---: | ---: | ---: | ---: |
| Feste Tiefe 2 | 5,803930 | 2.048 | 5,860061 | 2.048 |
| Feste Tiefe 1 | 9,521544 | 1.024 | 9,536417 | 1.024 |
| Konvergenz 1,05 bis 1,20 | 5,804917 | 2.044 | 5,863359 | 2.044 |
| Konvergenz 1,35 | 6,711792 | 1.796 | 6,895630 | 1.777 |

Bei Toleranz `1,35` spart der Halter 12,3 bis 13,2 Prozent der
internen Schritte und erhöht den Verlust um 0,91 bis 1,04 Nats
pro Token. Die Einstellungen mit Verlust innerhalb des Budgets
sparen höchstens vier Schritte je 1.024 Zieltokens. Damit erfüllt
keine getestete Regel beide Validierungskriterien. Auf den
Testbüchern 55 und 16 lag der Verlust bei fester Tiefe zwei
zwischen 5,473 und 5,521. Bei fester Tiefe eins lag er
zwischen 9,481 und 9,535 Nats pro Token.

```sh
cargo build --offline --locked --release --features checkpoint --example train_text
target/release/examples/train_text --score-halting "$MODEL" 256 1024 sweep "$CORPUS/pg514.txt"
target/release/examples/train_text --score-halting "$MODEL" 256 1024 sweep-large "$CORPUS/pg514.txt"
target/release/examples/train_text --score-halting "$MODEL" 256 1024 fixed "$CORPUS/pg55.txt" "$CORPUS/pg16.txt"
```

`MODEL` verweist auf `validation-4096/model.nt` für Seed 37 oder 91
aus dem Medium-Training. Laufzeiten stammen von einem Ryzen 9 7900X
mit konkurrierenden Hintergrundprozessen. Der lokale Laufordner
`medium-prose-halting-HPLYGhxf` enthält die Eingabefingerabdrücke
und die aufgezeichnete Validierungsauswahl.
[Rohdaten](medium-prose-halting.csv)

## Tiefenwechsel beim Nachtraining auf Buchtext

Drei vorhandene BPE-128-Checkpoints werden auf PG11, PG12 und
PG76 mit identischen Fenstern nachtrainiert. Pro Seed und Arm
werden 64 Updates mit je 96 Zieltokens ausgeführt. Die
Kontrolle verwendet durchgehend zwei interne Schritte.
Die zweite Variante wechselt updateweise zwischen einem
und zwei Schritten. Der Export setzt die Regel wieder
auf volle Tiefe. Gewichte und Topologie bleiben in der
anschließenden Bewertung fest.

Die Validierung auf PG514 verwendet dasselbe Toleranzraster
wie die Medium-Probe und dieselbe Schranke von 0,01 Nats
pro Token bei mindestens zwei Prozent der Tokens pro Tiefe.
Nur für die wechselnd trainierte Variante erfüllt Toleranz
1,05 die Bedingungen über alle drei Seeds. Der Test auf
PG55 und PG16 wertet nur diese gewählte Toleranz und die
festen Tiefen aus. Je Buch werden 1.024 Zieltokens in
48er-Kontextfenstern bewertet.

| Nachtraining / Inferenz | Testverlust Seed 17 | Seed 37 | Seed 91 |
| --- | ---: | ---: | ---: |
| Volle Tiefe / Tiefe 2 | 3,655131 | 3,673377 | 3,655858 |
| Volle Tiefe / Tiefe 1 | 6,746567 | 6,760707 | 6,688538 |
| Wechselnde Tiefe / Tiefe 2 | 3,928726 | 3,976147 | 4,050725 |
| Wechselnde Tiefe / Tiefe 1 | 5,171347 | 5,153471 | 5,281189 |
| Wechselnde Tiefe / Konvergenz 1,05 | 3,941203 | 3,990273 | 4,055361 |

Die gewählte Konvergenzregel spart 60, 64 und 61 Schritte
von jeweils 4.096 möglichen Schritten auf beiden Testbüchern
pro Seed. Das sind zusammen 1,51 % der internen Schritte der
wechselnd trainierten Modelle bei voller Tiefe. Die relative
Verlustgrenze wird im Test in zwei Seeds überschritten.
Das wechselnde Nachtraining verbessert die feste Tiefe eins
und verschlechtert die feste Tiefe zwei. Aus den Messzeiten
dieses Piloten folgt kein reproduzierbarer Laufzeitgewinn.
[Validierung, Testverlust und ausgeführte Schritte](text-pilot-halting-depth-fit.tsv)

```sh
cargo build --offline --locked --release --features checkpoint --example train_text
python3 docs/benchmarks/tools/halting_depth_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT"
```

## Ausgeführte Arbeit bei gepackter adaptiver Inferenz

Die gepackte Auswertung zählt die tatsächlich gemeldeten
Schritte jeder Sequenz und die höchste Schrittzahl pro
gemeinsam berechnetem Token. Sobald eine Sequenz anhält,
bearbeitet der Backend-Aufruf ihre Neuronen für weitere
Schritte nicht mehr. Die übrigen Sequenzen bestimmen, ob
die Gruppe einen weiteren Schritt benötigt.

Die CPU-Wiederholung verwendet die drei wechselnd trainierten
Archive, PG55 und PG16 sowie dieselbe auf PG514 gewählte
Toleranz 1,05. Fünf Wiederholungen wechseln die Reihenfolge
von serieller und gepackter Bewertung mit bis zu acht
Sequenzen. Je Buch werden 1.024 Zieltokens bewertet. Die
automatische Prüfung bestätigt gleiche Gesamtschrittzahlen
und Verluste innerhalb von 0,00001 Nats pro Token.

| Regel | Schritte aller Sequenzen | Gepackte Schritte | Neuronenupdates |
| --- | ---: | ---: | ---: |
| Feste Tiefe 2 | 12.288 | 1.728 | 16.048.128 |
| Feste Tiefe 1 | 6.144 | 864 | 8.024.064 |
| Konvergenz 1,05 | 12.103 | 1.710 | 15.806.518 |

Die Summen zählen beide Bücher und alle drei Seeds für eine
Wiederholung. Konvergenz spart 1,51 % der Neuronenupdates
und 1,04 % der gepackten Schritte. Die gepaarten CPU-Zeiten
lagen im Median 1,05 % unter voller gepackter Tiefe, mit
Abweichungen von −8,60 % bis +5,91 %. Die verbesserte
Schrittzahl liefert unter diesen Bedingungen keinen stabilen
Laufzeitgewinn. Die knappere feste Tiefe spart mehr Arbeit
und hat den zuvor gemessenen deutlich höheren Testverlust.
[Zeit, Verlust und tatsächliche Arbeit pro Wiederholung](text-pilot-halting-packing.tsv)

```sh
python3 docs/benchmarks/tools/halting_packing.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_REPORT"
```

### Wiederholung auf der RTX 3060

Die CUDA-Wiederholung ergänzt den seriellen und den gepackten
CPU-Lauf um gepackte CUDA-Ausführung mit bis zu acht Sequenzen.
Alle 270 Messzeilen verwenden dieselben drei Archive, Bücher,
Fenster und Regeln wie die CPU-Probe. Die Reihenfolge der
drei Ausführungsvarianten wechselt zwischen Wiederholungen.

CUDA und CPU lieferten in jeder gepaarten Messung genau
dieselben Schritt- und Neuronenupdatezahlen. Der größte
Unterschied im Verlust gegenüber der seriellen CPU-Ausführung
betrug 0,000000134 Nats pro Token. Die gepaarten CUDA-Zeiten
für Konvergenz lagen im Median 0,75 % unter der festen Tiefe
zwei und schwankten von 28,58 % schneller bis 50,37 %
langsamer. Auf der gleichzeitig genutzten RTX 3060 lässt
sich daraus kein stabiler Laufzeitvorteil ableiten. Die
Messung erfasst kleine BPE-128-Modelle.
[CUDA- und CPU-Messwerte](text-pilot-halting-cuda.tsv)

```sh
cargo build --offline --locked --release --features checkpoint,cuda --example train_text
python3 docs/benchmarks/tools/halting_packing.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_REPORT" --cuda-device 0
```

### Lokaler Nutzen des zweiten Schritts

Die Probe vergleicht pro Token die Verluste nach einem und zwei
Schritten aus demselben rekurrenten Ausgangszustand. Für den
nächsten Token läuft immer die volle Referenzspur weiter.
Die Schwelle für den Abstand der beiden höchsten Logits nach
Schritt eins wird auf PG514 gewählt. Sie maximiert die Anzahl
früher Stopps unter einer lokalen Verlustgrenze von 0,01 Nats
pro Zieltoken in jedem Seed. Ausgewertet werden je 1.024
Zielübergänge auf PG55 und PG16 bei Kontext 48.

| Nachtraining | Seed 17 | Seed 37 | Seed 91 |
| --- | ---: | ---: | ---: |
| Volle Tiefe, ein Schritt lokal gleich gut oder besser | 261/2.048 | 271/2.048 | 271/2.048 |
| Wechselnde Tiefe, ein Schritt lokal gleich gut oder besser | 371/2.048 | 392/2.048 | 414/2.048 |
| Wechselnde Tiefe, durch Logitabstand gewählte frühe Stopps | 14/2.048 | 14/2.048 | 2/2.048 |
| Lokaler Verlustanstieg der gewählten Stopps | +0,020600 | +0,016082 | +0,003291 |

Bei den durchgehend mit voller Tiefe trainierten Modellen wählt
die Schwelle im Test keinen frühen Stopp. Eine retrospektive
Auswahl der günstigsten zehn Prozent senkt den lokalen Verlust
bei beiden Trainingsarten. Sie verwendet die Zieltoken und
dient als diagnostische Referenz. Die Probe erfasst weder die
Folgen früher Stopps auf spätere Zustände noch ihre reale
Laufzeit. Ein großer Logitabstand nach Schritt eins war in
diesem Versuch kein brauchbarer Ersatz für die retrospektive
Auswahl.
[Messwerte](text-pilot-halting-depth-probe.tsv)

```sh
python3 docs/benchmarks/tools/halting_depth_probe.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_OUTPUT"
```

### Folgen eines einzelnen frühen Stopps

Die Probe lässt je Vergleich genau den zweiten Schritt einer
Vorhersage aus und führt anschließend acht Schritte auf Tokenebene
mit voller interner Tiefe aus. Die Referenz bleibt auf voller
Tiefe. Beide Spuren erhalten dieselben tatsächlichen Eingabetokens.
Vergleiche, denen am Fensterrand weniger als acht Folgetokens zur
Verfügung stehen, zählen bei der Folgebewertung nicht mit.

| Nachtraining | Lokaler Verlust gleich oder niedriger | Vorteil nach acht Folgetokens verloren |
| --- | ---: | ---: |
| Volle Tiefe | 662 | 43 |
| Wechselnde Tiefe | 967 | 47 |

Jede Trainingsart umfasst 5.088 Positionen mit vollständigem
Folgehorizont auf PG55 und PG16 über die drei Seeds. In 90 von
1.629 lokal günstigen Fällen dreht sich das Vorzeichen, wenn der
Verlust am Eingriff und an den acht Folgepositionen addiert wird.
Die unmittelbaren Messwerte aus der bisherigen Probe wurden
unverändert reproduziert. Der Versuch isoliert einen Eingriff
pro Vergleich und misst Eingaben aus dem Buchtext. Mehrere
aufeinanderfolgende Stopps und frei generierte Fortsetzungen
sind darin nicht enthalten.
[Messwerte](text-pilot-halting-followup.tsv)

```sh
python3 docs/benchmarks/tools/halting_depth_probe.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_OUTPUT" --followup 8
```

### Frühe Stopps anhand der Eingabetoken-ID

Die Auswahl verwendet PG514. Eine Eingabetoken-ID wird für
Tiefe eins freigegeben, wenn mindestens acht vollständige
Folgeproben vorliegen und der mittlere Verlustanstieg am
Eingriff plus acht Folgetokens höchstens null ist. Die
gewählte Liste wird je Modell fixiert. Der anschließende
Test auf PG55 und PG16 lässt den tatsächlich verkürzten
Zustand weiterlaufen. Die Entscheidung verwendet ausschließlich
die Eingabetoken-ID und benötigt keine zusätzliche Projektion.

| Wechselndes Nachtraining | Frühe Stopps auf 2.048 Testtokens | Mittlere Testverluständerung |
| --- | ---: | ---: |
| Seed 17 | 36 | +0,004391 |
| Seed 37 | 0 | 0 |
| Seed 91 | 36 | +0,003095 |

In Seed 17 und 91 wurde dieselbe Token-ID 10 gewählt.
Für Seed 37 und für alle drei mit voller Tiefe trainierten
Modelle blieb die Liste leer. In den beiden Seeds mit
frühen Stopps sanken die internen Schritte um je 0,88 %,
über alle drei wechselnd trainierten Modelle um 0,59 %.
Der Pilot zeigt, dass eine sehr kleine Eingabetokenliste
frühe Stopps mit geringem Verlustanstieg ermöglichen kann.
Die Quote blieb gering und ein Laufzeitgewinn wurde
hier nicht gemessen.
[Gemessene Schritte und Verluste](text-pilot-token-halting-policy.tsv)

```sh
python3 docs/benchmarks/tools/token_halting_policy.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_OUTPUT"
```

### Freie Generierung mit tokenabhängigen Stopps

Die auf PG514 festgelegte Tokenliste wird ohne erneute Auswahl
in der Greedy-Generierung verwendet. Pro Seed erhalten beide
Varianten acht Prompts je Testbuch mit 48 Tokens und erzeugen
jeweils 64 weitere Tokens. Die Fortsetzung verwendet die
eigenen Ausgaben als nächste Eingabe. Gezählt werden alle
Schritte für Prompt und Fortsetzung einschließlich der
Verarbeitung des letzten erzeugten Tokens.

| Seed | Gesparte Schritte von 3.584 | Identische Fortsetzungen von 16 |
| ---: | ---: | ---: |
| 17 | 18 | 13 |
| 37 | 0 | 16 |
| 91 | 12 | 16 |

Über alle 48 Prompts wurden 30 von 10.752 Schritten eingespart
(0,28 %). In Seed 17 unterschieden sich drei Fortsetzungen,
in einer davon bereits ab dem dritten erzeugten Token.
Seed 37 hat eine leere Stoppliste und reproduzierte alle
Fortsetzungen als Kontrolle. Der Vergleich misst
Ausgabegleichheit und ausgeführte Arbeit. Er enthält keine
Bewertung der Sprachqualität oder der Latenz.
[Messwerte](text-pilot-token-halting-generation.tsv)

```sh
python3 docs/benchmarks/tools/halting_generation.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$POLICIES" "$NEW_OUTPUT"
```

### Halten anhand der Aktivität nach dem ersten Schritt

Der Scorer verwendet die mittlere quadrierte Neuronenaktivität
nach Schritt eins. Er berechnet keine zusätzlichen
Vokabularlogits. Die Entscheidung läuft innerhalb der
iterativen Ausführung, und die harte Grenze bleibt bei zwei
Schritten. Der Zustand nach der Entscheidung wird beim
nächsten Token weiterverwendet.

Pro Modell werden bis zu zehn Schwellen aus den oberen und
unteren Anteilen der Aktivitätsverteilung auf PG514 gebildet.
Die Auswahl verwendet die tatsächlich ausgeführte rekurrente
Spur und maximiert frühe Stopps bei höchstens 0,01 Nats
zusätzlichem Verlust pro Token. Die beiden Testbücher werden
anschließend mit der fixierten Schwelle ausgewertet.

| Wechselndes Nachtraining | Frühe Stopps auf 2.048 Testtokens | Mittlere Testverluständerung |
| ---: | ---: | ---: |
| 17 | 14 | +0,006565 |
| 37 | 21 | +0,013604 |
| 91 | 45 | +0,016165 |

Für die drei mit durchgehend voller Tiefe trainierten Modelle
bestand keine Regel die Validierung. Die wechselnd trainierten
Modelle stoppten bei niedriger mittlerer Aktivität insgesamt
80 Mal früh und sparten 0,65 % der Schritte. Die
Verlustgrenze wurde in zwei Seeds auf den Testbüchern
überschritten. Der Scorer wurde seriell geprüft und die
Latenz wurde in diesem Versuch nicht gemessen.
[Validierungsschwellen und Testwerte](text-pilot-activity-halting.tsv)

```sh
python3 docs/benchmarks/tools/activity_halting_policy.py \
  target/release/examples/train_text "$CORPUS" "$FITS" "$NEW_OUTPUT"
```

## Eingehendes Routingbudget bei fünf Millionen Parametern

Die CPU-Probe verwendet die unveränderten Medium-Exporte von
Update 4.096 für Seed 37 und 91. Auf PG514 werden je Regel
256 Zieltokens bei Kontext 256 und fester Tiefe zwei bewertet.
Der Router behält je Ziel höchstens die vorgegebene Anzahl
positiver Amplitudengates. Der Zeitlauf verwendet reguläre
Inferenz. Eine getrennte deterministische Wiederholung zählt
die tatsächlich in die neuronalen Eingaben summierten
Synapsenamplituden.

| Eingehende Kanten pro Ziel | Aggregationen je Seed | Validierungsverlust Seed 37 / 91 | CPU-Sekunden Seed 37 / 91 |
| --- | ---: | ---: | ---: |
| Archiv | 29.614.080 | 5,894619 / 5,958886 | 0,408 / 0,413 |
| 2 | 2.467.840 | 6,633090 / 6,658635 | 0,600 / 0,601 |
| 4 | 4.935.680 | 6,060514 / 6,147458 | 0,604 / 0,607 |
| 8 | 9.871.360 | 6,556987 / 6,451604 | 0,634 / 0,633 |
| 32 | 29.614.080 | 5,894619 / 5,958886 | 0,410 / 0,408 |

Das Budget vier spart 83,3 % der Aggregationen bei
unveränderter Zahl interner Schritte. Der Verlust steigt
um 0,166 beziehungsweise 0,189 Nats pro Token. Die
Zeitläufe mit Budget vier sind rund 47 bis 48 % langsamer.
Der Zähler erfasst Summationen. Die Gates und die
Auswahl eingehender Kanten werden weiterhin berechnet.
Unter der Validierungsgrenze von 0,01 Nats pro Token in
beiden Seeds qualifizierte sich keine Regel mit
Einsparung. Die automatische Testauswertung blieb daher
bei den archivierten Einstellungen.
[Alle Budgets und Testwerte](medium-routing-budget.tsv)

```sh
python3 docs/benchmarks/tools/routing_budget_audit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$MODEL_37" "seed91=$MODEL_91"
```

### Direkte Auswahl bei Budget eins

Für Budget eins bestimmt das Framework die beste positive
Kante in einem Durchlauf über die eingehenden Kanten eines
Zielneurons. Bei Gleichstand gewinnt weiterhin die niedrigere
Synapsenidentität. Die Variante benötigt keine Kandidatenliste
und keinen Partitionsschritt.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/2036976)

Fünf A/B-Paare pro Medium-Archiv bewerten dieselben 256
Zieltokens auf PG514. Die Reihenfolge beider Binaries
wechselt pro Paar. Bei identischem Budget stimmten
aggregierte Kanten, interne Schritte und gemeldeter Verlust
in allen 30 Paaren überein.

| Seed | Archiv, neuer Build | Budget 1, Basis / direkt | Budget 4, Basis / direkt |
| ---: | ---: | ---: | ---: |
| 37 | 0,412 s | 0,595 / 0,442 s | 0,604 / 0,614 s |
| 91 | 0,413 s | 0,593 / 0,442 s | 0,612 / 0,612 s |

Bei Budget eins sank die gepaarte CPU-Zeit im Median um
25,7 % und 25,4 %. Die reguläre Archivausführung blieb
schneller und erreichte den niedrigeren Validierungsverlust.
Die Messung betrifft die Auswahlroutine im CPU-Pfad und
enthält keine Qualitätsänderung oder CUDA-Messung.
[Messwerte](medium-routing-top1.tsv)

```sh
python3 docs/benchmarks/tools/routing_budget_audit.py \
  "$CANDIDATE" "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$MODEL_37" "seed91=$MODEL_91" --paired-baseline "$BASELINE"
```

### Feste Auswahlliste bei Budget vier

Bei Budget vier hält die CPU-Auswahl vier Kandidaten in
einem Array. Die Rangfolge bleibt nach Gate und
Synapsenidentität bestimmt. Die übrigen Budgets verwenden
ihre bisherigen Auswahlpfade.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/c7bae4c)

Der A/B-Lauf wiederholt die Medium-Probe mit denselben
Checkpoints, 256 Zieltokens auf PG514 und fünf Paaren pro Seed.
Archiv und Budget eins dienen als Kontrollen. Verlust,
Schritte und Aggregationen stimmen in allen 30 Paaren
zwischen den Binaries überein.

| Seed | Budget 4 zuvor / feste Liste | Archiv im neuen Build | Gepaarte Zeitersparnis bei Budget 4 |
| ---: | ---: | ---: | ---: |
| 37 | 0,607 / 0,517 s | 0,414 s | 15,0 % |
| 91 | 0,609 / 0,517 s | 0,410 s | 15,3 % |

Die Zeiten sind Mediane der CPU-Auswertung. Das Budget vier
bleibt langsamer als die archivierte Ausführung. Der Versuch
ändert die Auswahlimplementierung und behält die zuvor
gemessene Qualitätsdifferenz bei.
[Messwerte](medium-routing-top4.tsv)

### Nachtraining mit festem Kantenbudget

Die beiden Medium-Checkpoints von Update 4.096 werden je
32 Updates bei fester Tiefe zwei nachtrainiert. Pro Seed
verwenden beide Arme dieselben Fenster aus PG11, PG12
und PG76 und 3.072 Zieltokens. Die Kontrolle behält die
archivierte Routingkonfiguration. Der zweite Arm setzt
schon beim Nachtraining ein Maximum von vier eingehenden
Kanten je Ziel. Das Limit bleibt nach jedem Update und
im geladenen Inferenzexport erhalten.

| Nachtraining / Auswertung | Testverlust Seed 37 | Seed 91 |
| --- | ---: | ---: |
| Archiv / Archiv | 5,507426 | 5,454538 |
| Archiv / Budget 4 | 5,752103 | 5,680962 |
| Budget 4 / Budget 4 | 5,677129 | 5,635753 |

Die Werte sind Mittel aus PG55 und PG16 mit je 256
Zieltokens. Nachtraining unter demselben Budget senkt
dessen Testverlust um 0,075 beziehungsweise 0,045 Nats
pro Token gegenüber dem nachträglichen Limit. Zur
unbegrenzten Nachtrainingskontrolle bleiben Abstände
von 0,170 beziehungsweise 0,181 Nats. Das Limit
reduziert die Aggregationen weiterhin um 83,3 % und
ist bei dieser CPU-Auswertung langsamer. Der kurze
Versuch vergleicht Fortsetzungen bestehender Modelle.
[Messwerte](medium-routing-budget-fit.tsv)

```sh
python3 docs/benchmarks/tools/routing_budget_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$CHECKPOINT_37" "seed91=$CHECKPOINT_91"
```

### Stufenweise Absenkung des Kantenbudgets

Ein weiterer Lauf verwendet dieselben Medium-Checkpoints,
Fenster und 3.072 Zieltokens wie das direkte Nachtraining
mit Budget vier. Das Training verwendet Budget 16 für die
ersten elf Updates, Budget acht für die nächsten elf und
Budget vier für die letzten zehn. Optimizer-Zustände bleiben
beim Wechsel erhalten. Der Audit prüft die drei
Stufenübergänge und das Endbudget im exportierten Modell.

| Seed | Validierung fest / stufenweise | Test fest / stufenweise |
| ---: | ---: | ---: |
| 37 | 6,071330 / 6,073887 | 5,677129 / 5,693335 |
| 91 | 6,173734 / 6,190128 | 5,635753 / 5,660410 |

In beiden Seeds war der Testverlust beim Stufenplan höher
als bei sofortigem Budget vier. Beide Varianten führten bei
der Auswertung 4.935.680 Aggregationen je Buch und Seed aus.
Dieser Vergleich hält das gesamte Zieltokenbudget konstant.
Der Stufenplan verbringt dadurch weniger Updates beim
späteren Inferenzbudget. Andere Zeitaufteilungen wurden hier
nicht geprüft.
[Messwerte](medium-routing-curriculum.tsv)

```sh
python3 docs/benchmarks/tools/routing_budget_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$CHECKPOINT_37" "seed91=$CHECKPOINT_91" --curriculum 16,8,4
```

### Kompakter Graph aus häufig ausgewählten Kanten

Die statischen Kandidaten behalten je Ziel vier eingehende
Amplitudenkanten. Ein Kandidat priorisiert die mittlere
Auswahlhäufigkeit im dynamischen Budget-4-Routing auf
768 Übergängen aus PG11, PG12 und PG76. Der Kontrollkandidat
ordnet nach Betrag der wirksamen Amplitude. Beide verwenden
denselben Framework-Topologieplan zum Entfernen übriger
Kanten. Die verbleibenden Identitäten, Gewichte und
Optimizer-Einträge bleiben erhalten. Die statischen Archive
verwenden kein nachgeschaltetes Kantenlimit.

| Seed | Original, Testverlust / Zeit | Dynamisch 4 | Statisch nach Amplitude | Statisch nach Nutzung |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 5,3504 / 0,410 s | 5,7111 / 0,512 s | 7,8435 / 0,373 s | 6,1190 / 0,372 s |
| 91 | 5,3188 / 0,403 s | 5,6820 / 0,515 s | 7,7893 / 0,373 s | 6,1700 / 0,369 s |

Die Werte mitteln die beiden Testbücher mit je 256
Zieltokens. Die statischen Graphen haben 9.640 statt
57.840 Synapsen. Sie aggregieren je Buch dieselben
4.935.680 Beiträge wie dynamisches Budget vier.
Die Auswahl nach Nutzung senkt den Verlust gegenüber
Amplitudenpruning deutlich, bleibt jedoch hinter dem
dynamischen Routing. Die statische Variante war auf
der CPU rund 27–28 % schneller als dynamisches Budget
vier und rund 9 % schneller als das Original. Die
Messung erfasst direkte Topologieübertragung ohne
anschließendes Fine-Tuning und je einen Zeitlauf pro
Buch und Modell.
[Messwerte](medium-static-routing.tsv)

```sh
python3 docs/benchmarks/tools/static_routing_probe.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$CHECKPOINT_37" "seed91=$CHECKPOINT_91"
```

### Fine-Tuning der kompakten Graphen

Der automatisierte Runner setzt beide statischen Topologien je Seed
für 32 Updates mit insgesamt 3.072 Zieltokens fort. Er verwendet
dieselben Trainingsfenster wie die dynamischen Kontrollen und prüft
pro Auswertung, dass Zieltokens, interne Schritte und aggregierte
Kantenbeiträge gegenüber dem Startarchiv gleich bleiben.

| Seed | Amplitude vorher → nachher | Nutzung vorher → nachher | Dynamisch 4, trainiert | Vollgraph, trainiert |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 7,8435 → 7,6005 | 6,1190 → 5,8219 | 5,6771 | 5,5074 |
| 91 | 7,7893 → 7,5670 | 6,1700 → 5,8972 | 5,6358 | 5,4545 |

Die Werte mitteln die beiden Testbücher mit je 256 Zieltokens.
Das Fine-Tuning verbessert beide kompakten Graphen auf beiden
Seeds. Die nach Nutzung ausgewählte Topologie erreicht den
geringeren Verlust unter den statischen Varianten. Die dynamische
Kontrolle behält im selben kurzen Trainingsbudget einen
Qualitätsvorsprung. Längeres Fine-Tuning bleibt offen.
[Messwerte](medium-static-routing-fit.tsv)

```sh
python3 docs/benchmarks/tools/static_routing_fit.py \
  target/release/examples/train_text "$CORPUS" "$STATIC_OUTPUT" \
  "$NEW_OUTPUT" seed37 seed91
```

Der Vergleichsreport prüft die Vollständigkeit beider Läufe sowie
übereinstimmende Dokumente, Trainingsupdates, Zieltokenzahlen und
interne Schritte. Er gibt Verluste und aggregierte Kantenbeiträge
je Seed, Split und Topologie aus.

```sh
python3 docs/benchmarks/tools/routing_fit_report.py \
  "$STATIC_FIT_OUTPUT/summary.tsv" "$DYNAMIC_FIT_OUTPUT/summary.tsv"
```

### Längeres Fine-Tuning der statischen Graphen

Der zweite Lauf beginnt wieder bei denselben kompakten
Startarchiven und verwendet 128 Updates mit 12.288 Zieltokens.
Je Buch bleiben 256 Auswertungsziele, 512 interne Schritte und
4.935.680 aggregierte Kantenbeiträge erhalten.

| Seed | Amplitude, Test 32 → 128 | Nutzung, Validierung 32 → 128 | Nutzung, Test 32 → 128 |
| ---: | ---: | ---: | ---: |
| 37 | 7,6005 → 7,5450 | 6,3450 → 6,3788 | 5,8219 → 5,9007 |
| 91 | 7,5670 → 7,5173 | 6,3654 → 6,3922 | 5,8972 → 5,8845 |

Bei Auswahl nach Nutzung steigt der Validierungsverlust mit dem
längeren Budget auf beiden Seeds. Auf den beiden Testbüchern
verschlechtert sich Seed 37 und Seed 91 verbessert sich leicht.
Dieser Vergleich liefert damit keinen reproduzierbaren
Qualitätsgewinn durch 128 Updates für die stärkere statische
Variante. Bei Auswahl nach Amplitude sinkt der Testverlust auf
beiden Seeds, bleibt aber deutlich höher.
[Messwerte](medium-static-routing-fit-128.tsv)

```sh
python3 docs/benchmarks/tools/static_routing_fit.py \
  target/release/examples/train_text "$CORPUS" "$STATIC_OUTPUT" \
  "$NEW_OUTPUT" --updates 128 seed37 seed91
```

Die trainierten Kontrollen mit demselben 128-Update-Budget
bestätigen den Qualitätsabstand auf beiden Seeds.

| Seed | Vollgraph | Dynamisch 4 | Statisch nach Nutzung |
| ---: | ---: | ---: | ---: |
| 37 | 5,6565 | 5,7041 | 5,9007 |
| 91 | 5,5935 | 5,6524 | 5,8845 |

Der automatische Report bestätigt übereinstimmende Trainingsbudgets,
Auswertungsdokumente, Zieltokens und Schrittzahlen. Die beiden
Budget-4-Varianten aggregieren je Testbuch gleich viele Kantenbeiträge.
Ihre tatsächlichen Laufzeiten unterscheiden sich durch die dynamische
Auswahl und die Größe des zugrunde liegenden Graphen. Auch die
beiden Kontrollen erzielen nach 128 Updates auf der Validierung
höhere Verluste als nach 32 Updates. Das längere Trainingsbudget
allein verbessert damit unter diesem Fortsetzungsprotokoll
keinen der drei priorisierten Ansätze auf der Validierung.
[Messwerte](medium-routing-budget-fit-128.tsv)

### Zeitpunkt einer gradientengesteuerten Relaisbildung

Der Strukturlauf vergleicht eine frühe Geburt nach Update 1
mit einer verzögerten Geburt nach Update 16. Beide Arme
starten beim selben gespeicherten Trainingsstand und verwenden
dieselben 32 Updates mit je 96 Zieltokens. Die Relaisbildung
verwendet den gemeinsamen Framework-Plan. Sie fügt einmal
genau ein Neuron und zwei Kanten hinzu. Danach läuft die
Gewichtsoptimierung mit fester Topologie weiter.

Der Runner prüft das Ereignis sowie gleiche Schritt- und
Kantenbeitragszahlen bei der Auswertung. Der frühe Arm nutzt
das Relais für 31 Trainingsupdates, der verzögerte für 16.
Der Vergleich hält das Endbudget und die Trainingszieltokenzahl
konstant. Die Pfadauswahl und der Trainingsaufwand können sich
durch den unterschiedlichen Zeitpunkt unterscheiden.

```sh
python3 docs/benchmarks/tools/relay_growth_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$CHECKPOINT_37" "seed91=$CHECKPOINT_91"
```

| Seed | Ohne Relais | Geburt nach Update 1 | Geburt nach Update 16 |
| ---: | ---: | ---: | ---: |
| 37 | 5,507426 | 5,507426 | 5,507455 |
| 91 | 5,454538 | 5,454546 | 5,454526 |

Der Testverlust mittelt zwei Bücher mit je 256 Zieltokens.
Die Relaisarme aggregieren pro Buch 29.615.104 Kantenbeiträge.
Das sind 1.024 Beiträge zusätzlich zur unvergrößerten Kontrolle.
Der größte absolute Unterschied zur unvergrößerten Kontrolle
beträgt weniger als 0,00003 Nats pro Token. Die Richtung des
Effekts hängt vom Seed und Zeitpunkt ab. Der Kurzlauf liefert
keinen messbaren Qualitätsvorteil für ein einzelnes Relais.
Die unvergrößerte Kontrolle stammt aus dem früheren 32-Update-Lauf
mit denselben Checkpoints und Trainingsfenstern. Sie hat zwei
Synapsen weniger als die Relaisarme.
[Messwerte](medium-relay-growth.tsv)

### Zeitpunkt der gradientengesteuerten Konsolidierung

Derselbe Runner kann Synapsen einmalig nach Update 1 oder 16
entfernen und die verbleibende Topologie bis Update 32
weitertrainieren. Die Framework-Regel priorisiert Synapsen
mit kleinem Betrag von Gewicht mal Gewichtsgradient. Der Lauf
fordert die exakte Anzahl entfernter Synapsen und dieselbe
Neuronenzahl in beiden Armen. Bei der Auswertung müssen
Schritte und aggregierte Kantenbeiträge übereinstimmen.
Vor dem Pruning unterscheiden sich die Trainingskosten je
nach Anzahl der Updates auf dem ursprünglichen Graphen.

```sh
python3 docs/benchmarks/tools/relay_growth_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" --prune 5784 \
  "seed37=$CHECKPOINT_37" "seed91=$CHECKPOINT_91"
```

| Seed | Ohne Pruning | Pruning nach Update 1 | Pruning nach Update 16 |
| ---: | ---: | ---: | ---: |
| 37 | 5,507426 | 5,506544 | 5,507232 |
| 91 | 5,454538 | 5,455669 | 5,454104 |

Beide Zeitpläne entfernen exakt 5.784 von 57.840 Kanten
und behalten alle Neuronen. Pro Testbuch sinkt die Zahl
aggregierter Kantenbeiträge von 29.614.080 auf 26.652.672.
Der mittlere Testverlust über beide Bücher weicht in allen
Fällen um höchstens 0,0012 Nats pro Token vom Vollgraphen ab.
Der günstigere Zeitpunkt hängt vom Seed ab. Die einzelnen
CPU-Zeitmessungen unterscheiden sich zu wenig für eine
belastbare Aussage zur Beschleunigung.
[Messwerte](medium-gradient-pruning-10pct.tsv)

Mit 14.460 entfernten Synapsen sinken die aggregierten
Kantenbeiträge pro Testbuch um 25 % auf 22.210.560.

| Seed | Ohne Pruning | 25 % nach Update 1 | 25 % nach Update 16 |
| ---: | ---: | ---: | ---: |
| 37 | 5,507426 | 5,508468 | 5,507849 |
| 91 | 5,454538 | 5,454750 | 5,453133 |

Der Testverlust weicht um weniger als 0,0015 Nats pro Token
von der Vollgraph-Kontrolle ab. Die mittlere Auswertungszeit
der beiden Testbücher liegt je nach Seed und Arm zwischen
0,400 und 0,406 Sekunden, beim Vollgraphen zwischen 0,411
und 0,416 Sekunden. Pro Buch und Modell liegt ein Zeitlauf
vor. Wiederholte Zeitmessungen und eine unabhängige
Datenquelle stehen aus.
[Messwerte](medium-gradient-pruning-25pct.tsv)

Neue Strukturläufe protokollieren zusätzlich die Zeit für
die Update-Schleife und die Summe aus Kantenzahl vor dem
Update mal Zieltokens mal fester Schrittzahl. Diese
Kantensumme bildet die unterschiedliche Graphgröße pro
Trainingsphase ab. Sie ist eine Obergrenze für mögliche
Kantenbeiträge im Vorwärtspfad und enthält keine Kosten
für Backpropagation, Routing-Auswahl oder Optimizer.

### Wiederholte CPU-Zeitmessung nach 25 % Pruning

Für die Zeitmessung wurde der vorher festgelegte Zeitplan
mit Pruning nach Update 16 verwendet. Fünf serielle Runden
je Seed wechseln die Reihenfolge der beiden Archive.
Jede Messung umfasst beide Testbücher mit je 256
Zieltokens. Targets, Schritte, Verlust und Kantenbeiträge
waren pro Archiv über die Wiederholungen identisch.

| Seed | Median Pruning / Vollgraph | Spannweite der Verhältnisse |
| ---: | ---: | ---: |
| 37 | 0,972 | 0,969–0,979 |
| 91 | 0,981 | 0,966–0,985 |

Die 25 % weniger Kantenbeiträge sparen in dieser CPU-Messung
im Median 2,8 % beziehungsweise 1,9 % Auswertungszeit.
Gemessen wird der Auswertungspfad mit geladenem Archiv.
Modellladezeit und GPU-Laufzeit sind nicht enthalten.
[Messwerte](medium-gradient-pruning-latency.tsv)

```sh
python3 docs/benchmarks/tools/pruning_latency.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed37=$FULL_37,$PRUNED_37" "seed91=$FULL_91,$PRUNED_91"
```

### Pruning auf technischer Dokumentation

Außerhalb des Buchkorpus wurden dieselben eingefrorenen
Archive auf `FAQ` und `POSIX` aus der lokal installierten
GNU-Bash-Dokumentation 5.3.20 ausgewertet. Für beide Texte
wurde `normalize` aus `examples/train_text/prepare_gutenberg.py`
angewandt und das Resultat ohne abschließenden Zeilenumbruch
als ASCII gespeichert. Diese Vorverarbeitung entspricht dem
Zeichenvorrat des Buch-Tokenizers. Pro Dokument wurden
256 Zieltokens gemessen. Die fünf Runden dienen der
Laufzeitmessung und wiederholen dieselben Dokumentabschnitte.

| Seed | Verlust Vollgraph | Verlust nach Pruning | Median Zeitverhältnis |
| ---: | ---: | ---: | ---: |
| 37 | 6,32057 | 6,32032 | 0,970 |
| 91 | 6,36494 | 6,36441 | 0,975 |

Die vorverarbeiteten Dateien haben folgende SHA-256-Werte.

- `FAQ` — `6e9ab7487d565d935e2f05ceee316d7f23bd82a62b754173e1ad977c7c65dc55`
- `POSIX` — `dfee65800d76c7796de5ca5f9a1b87876d82c12ac59bc81a7040a856bdd7c03c`

Die 25 % geringere Zahl aggregierter Kantenbeiträge ging
auch hier mit ähnlich hohem Verlust und geringerer CPU-Zeit
einher. Gemessen wurden zwei kurze, normalisierte
Dokumentabschnitte derselben Softwaredistribution.
[Messwerte](medium-gradient-pruning-bash-docs.tsv)

```sh
python3 docs/benchmarks/tools/pruning_latency.py \
  target/release/examples/train_text "$NORMALIZED_BASH_DOCS" "$NEW_OUTPUT" \
  --document FAQ --document POSIX \
  "seed37=$FULL_37,$PRUNED_37" "seed91=$FULL_91,$PRUNED_91"
```

### Pruning von 50 % der Synapsen

Auch bei 28.920 entfernten Synapsen blieben alle Neuronen
erhalten. Pro Testbuch halbierten sich die aggregierten
Kantenbeiträge auf 14.807.040.

| Seed | Test Vollgraph | Pruning nach Update 1 | Pruning nach Update 16 | Training früh / spät |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 5,507426 | 5,512424 | 5,508826 | 14,93 / 15,75 s |
| 91 | 5,454538 | 5,457231 | 5,447459 | 14,49 / 15,49 s |

Der mittlere Verlust über zwei Testbücher verschlechterte
sich bei frühem Pruning in beiden Seeds. Beim späteren
Zeitpunkt fiel die Änderung je Seed unterschiedlich aus.
Frühes Pruning reduzierte die mögliche Zahl der
Kantenbeiträge im Trainingsvorwärtspfad um 31,25 %
gegenüber spätem Pruning. Die Zeitwerte stammen aus je
einem Lauf pro Arm. Sie erfassen die gesamte Update-Schleife
einschließlich Gradienten, Graphumbau und Optimizer.
[Messwerte](medium-gradient-pruning-50pct.tsv)

### Dynamisches Routing nach 50 % Pruning

Die nach Update 16 konsolidierten Graphen wurden mit demselben
Routing-Raster wie die Vollgraphen ausgewertet. Das Auswahlkriterium
fordert auf beiden Seeds weniger Kantenbeiträge und höchstens
0,01 Nats pro Token zusätzlichen Validierungsverlust. Kein
Eingangsbudget im Raster erfüllte beide Bedingungen. Die
Testauswertung verwendet daher die archivierte Routing-Einstellung.
Eine gemeinsame Optimierung von Topologie und dynamischem Routing
wurde in dieser Probe nicht getestet.
[Messwerte](medium-half-pruned-routing.tsv)

Der anschließende Versuch mit 75 % Pruning erfüllte bei beiden
Seeds und beiden Zeitplänen die gemeinsame Bedingung aus exakt
43.380 entfernten Synapsen und unveränderter Neuronenzahl nicht.
Der Runner beendete diese Arme vor dem Export. Damit liegen für
diese Stufe keine vergleichbaren Testverluste vor.

### Obere getestete Pruning-Stufe mit gleicher Neuronenzahl

Bei 62,5 % Pruning blieben alle Neuronen erhalten. Die
36.150 entfernten Synapsen reduzierten die aggregierten
Kantenbeiträge auf 11.105.280 pro Testbuch.

| Seed | Test Vollgraph | Pruning nach Update 1 | Pruning nach Update 16 |
| ---: | ---: | ---: | ---: |
| 37 | 5,507426 | 5,516945 | 5,513483 |
| 91 | 5,454538 | 5,455619 | 5,454605 |

Der Testverlust stieg in allen vier Armen. Der größte
Anstieg betrug 0,00952 Nats pro Token. Das kürzere Training
auf dem Vollgraphen reduzierte die mögliche Zahl der
Kantenbeiträge im Trainingsvorwärtspfad um 42,6 % gegenüber
Pruning nach Update 16. Diese Werte betreffen das
32-Update-Protokoll und zwei Testbücher.
[Messwerte](medium-gradient-pruning-62_5pct.tsv)

Die Diagnose bei 75 % bestätigt, dass die Regel in allen
vier Armen exakt 43.380 Synapsen zur Entfernung auswählte.
Der Plan isolierte zusätzlich 4 beziehungsweise 3 Neuronen
nach Update 1 und 7 beziehungsweise 2 nach Update 16
(Seeds 37 und 91). Das erklärt die abgebrochenen Exporte.

### Übertragung auf die 20-Millionen-Stufe

Die Large-Probe setzt für Seeds 17 und 37 jeweils
`validation-4096/training.nt` aus dem gepaarten Large-Lauf
fort. Auf beiden Startarchiven wurden bei 512 internen
Schritten je 231.600 Kantenbeiträge pro Schritt gezählt.
Der Strukturlauf fordert daher 115.800 Entfernungen und
prüft weiterhin, dass alle Neuronen erhalten bleiben.
Mit `--control include` läuft zusätzlich ein Vollgrapharm
aus demselben Startarchiv mit denselben Trainingsfenstern.
`--control only` führt diese Kontrolle separat aus.
Im TSV bezeichnet Update 0 den Kontrollarm ohne Pruning.

```sh
python3 docs/benchmarks/tools/relay_growth_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  --prune 115800 --control include \
  "seed17=$LARGE_CHECKPOINT_17" "seed37=$LARGE_CHECKPOINT_37"
```

| Seed | Test Vollgraph | Pruning nach Update 1 | Pruning nach Update 16 |
| ---: | ---: | ---: | ---: |
| 17 | 5,822046 | 5,835439 | 5,834787 |
| 37 | 5,830780 | 5,830758 | 5,831520 |

Der automatische Vergleich bestätigt gleiche 3.072
Trainingszieltokens, Testdokumente, Auswertungsziele und
interne Schritte. Beide Pruning-Zeitpläne halbieren die
aggregierten Kantenbeiträge pro Testbuch von 118.579.200
auf 59.289.600. Der deutlichere Verlustanstieg bei Seed
17 zeigt, dass die geringe Qualitätseinbuße aus der
Medium-Probe nicht für jeden Large-Startstand gilt.
Die einzelne gemessene CPU-Update-Schleife war je nach
Arm rund 10–17 % kürzer. Die Läufe überlappten zeitlich.
Wiederholte, isolierte Zeitmessungen stehen aus.
[Messwerte](large-gradient-pruning-50pct.tsv)

```sh
python3 docs/benchmarks/tools/structure_fit_report.py \
  "$CONTROL_OUTPUT/summary.tsv" "$PRUNING_OUTPUT/summary.tsv"
```

### Freie Fortsetzungen nach Large-Pruning

Die Generierungsprobe verwendet die Vollgraphkontrollen
und die Archive mit 50 % Pruning nach Update 16.
Je Modellseed werden 20 feste Prompts aus den beiden
Testbüchern und zwei gemeinsame Sampling-Seeds verwendet.
Der Runner speichert 128 Zeichen je Fortsetzung und
vergleicht Wiederholungen und bekannten Wortschatz.
Diese automatischen Maße erfassen keine Kohärenzbewertung.

```sh
cargo build --release --features checkpoint --example compare_decoding
python3 docs/benchmarks/tools/pruning_generation.py \
  target/release/examples/compare_decoding "$CORPUS" "$NEW_OUTPUT" \
  "seed17=$FULL_17,$PRUNED_17" "seed37=$FULL_37,$PRUNED_37"
```

| Modellseed | Wiederholte Zeichen-4-Gramme von 5.000, Vollgraph → Pruning | Bekannte vollständige Wörter, Vollgraph → Pruning |
| ---: | ---: | ---: |
| 17 | 231 → 231 | 861/970 → 849/956 |
| 37 | 204 → 185 | 847/962 → 868/973 |

Alle 80 Paare haben unterschiedliche Fortsetzungen.
Die Wiederholungs- und Wortschatzmetriken ergeben über
beide Modellseeds keinen einheitlichen Vorteil für Pruning.
Die verblindete Prüftabelle ordnet beide Seiten je Paar
zufällig und insgesamt gleich häufig an. Lesbarkeit und
Zusammenhang sind noch nicht bewertet.
[Fortsetzungen und Rohmetriken](large-pruning-generation.tsv)

```sh
python3 docs/benchmarks/tools/pruning_review.py \
  "$GENERATION_OUTPUT/continuations.tsv" "$REVIEW_TSV" --seed 421
```

### Verblindete Stichprobe zur Sprachqualität

Für eine erste Sichtung wurde je Testbuch, Modellseed und
Sampling-Seed ein Paar gezogen, insgesamt acht Paare.
Der Assistent bewertete die anonymisierten Seiten vor der
Zuordnung zu den Modellarmen. Bei Lesbarkeit steht 0
für überwiegend fragmentarischen Text, 1 für einzelne
verständliche Teilsätze und 2 für überwiegend verständlichen
Text. Beim Zusammenhang steht 0 für keinen über mehrere
Teilsätze erkennbaren Anschluss, 1 für einen teilweisen
und 2 für einen durchgehenden Anschluss an den Prompt.

Bei Lesbarkeit lag Pruning viermal vorne, der Vollgraph
zweimal. Zwei Fälle waren gleichauf. Beim Zusammenhang
erhielten beide Varianten in allen acht Fällen 0 Punkte.
Die kleine Stichprobe eines einzelnen automatisierten
Bewerters reicht für eine belastbare Rangfolge nicht aus.
Sie zeigt, dass die knapp beieinanderliegenden Testverluste
mit schwachen freien Fortsetzungen vereinbar sind.
[Bewertungen](large-pruning-blind-pilot.tsv)

```sh
python3 docs/benchmarks/tools/pruning_review.py \
  docs/benchmarks/large-pruning-generation.tsv \
  docs/benchmarks/large-pruning-blind-pilot.tsv \
  --seed 421 --sample-per-stratum 1 --score
```

### Kontextnutzung nach Large-Pruning

Die Kontextprobe vergleicht dieselben Vollgraph- und
Pruning-Archive wie die Generierungsprobe. Für jedes
Testfenster werden 16 Tokens bewertet. Die tatsächliche
Vorgeschichte von 64, 256 oder 1.024 Tokens wird gegen
einen gleich langen Präfix aus einem disjunkten Fenster
desselben Buchs verglichen. Die letzten 16 Kontexttokens
bleiben identisch. Der Runner prüft, dass alle Archive
dieselben Zielpositionen bewerten. Eine positive Marge
bedeutet geringeren Verlust mit dem tatsächlichen Präfix.

```sh
python3 docs/benchmarks/tools/pruning_history.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  "seed17=$FULL_17,$PRUNED_17" "seed37=$FULL_37,$PRUNED_37"
```

Der Vergleichsreport prüft die Zielpositionen erneut und
gewichtet die Verlustdifferenzen nach der Zahl tatsächlich
bewerteter Tokens pro Fenster. Zusätzlich zählt er die Fenster,
in denen der tatsächliche Präfix weniger Verlust verursacht.

```sh
python3 docs/benchmarks/tools/pruning_history_report.py "$HISTORY_OUTPUT" seed17 seed37
```

Bei beiden Seeds waren die Verluste mit tatsächlichem
und vertauschtem Präfix in jedem der 72 Fenster je Archiv
bei der ausgegebenen Präzision identisch. Das gilt für den
Vollgraphen und für 50 % Pruning über alle drei Kontextlängen.
Die Probe liefert damit keine messbare Nutzung von
Informationen vor den letzten 16 Tokens. Aus diesem
Gleichstand lässt sich kein Erhalt einer zuvor nachgewiesenen
Langkontextfähigkeit ableiten.
[Messwerte](large-pruning-history.tsv)

Die Formel für mögliche Kantenbeiträge im Trainingsvorwärtspfad
ist separat formalisiert. Wird das Pruning bei gleichem
Gesamtbudget um 15 Updates verschoben, kommen im Large-Lauf
333.504.000 mögliche Kantenbeiträge hinzu. Die Aussage folgt
aus der Zahl der entfernten Synapsen, der Zieltokens je Update
und der festen Tiefe.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/6a3bf1e)

Eine zusätzliche Kontrollmessung verwendet
`pruning_history.py --shared-tail 1`. Sie hält nur den
unmittelbar vorausgehenden Token fest und erlaubt dadurch
eine Prüfung auf kürzere Kontextabhängigkeiten. Die
Zielpositionen und Präfixlängen bleiben dieselben wie
bei 16 gemeinsamen Tokens. Die geteilte Länge steht
in der automatisch erzeugten `summary.tsv`.

### Assoziativer Readout auf dem Large-Checkpoint

Für die Gedächtnisprobe akzeptiert der bestehende Runner
explizite Training-Checkpoints. Der Large-Pilot verwendet
Normalized Delta mit Lesen vor Schreiben, 32 Updates und
eingefrorenem Backbone. Die anschließende Präfixprobe
soll den gespeicherten Readout gegen denselben exportierten
Sprachkopf mit deaktiviertem Speicher vergleichen.

```sh
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  --rule normalized-delta --read-before-write --updates 32 \
  --model "17=$LARGE_CHECKPOINT_17" --model "37=$LARGE_CHECKPOINT_37"
```

Der gleiche Kontextbenchmark kann den gespeicherten
Readout gegen den Backbone desselben Archivs prüfen.
Beide Arme verwenden dieselben Gewichte und Zielpositionen.
Nur der aktive Readout ändert sich.

```sh
python3 docs/benchmarks/tools/pruning_history.py \
  target/release/examples/train_text "$CORPUS" "$HISTORY_OUTPUT" \
  --readout-ablation "seed17=$MEMORY_17" "seed37=$MEMORY_37"
python3 docs/benchmarks/tools/pruning_history_report.py \
  "$HISTORY_OUTPUT" seed17 seed37 --readout-ablation
```

Mit einem gemeinsamen Token verändert der vertauschte
Präfix den Verlust auf beiden Seeds und in beiden
Modellarmen. Der tatsächliche Präfix hilft im Mittel
bei PG55 und schadet im Mittel bei PG16. Die größten
absoluten Margen liegen bei rund 0,0112 Nats pro
Token. Für jedes Buch, jeden Seed und jeden Arm sind
die Margen bei 64, 256 und 1.024 Kontexttokens bis
zur ausgegebenen Präzision gleich. Zusammen mit dem
Nullbefund bei 16 gemeinsamen Tokens zeigt diese
Kontrolle eine messbare lokale Kontextabhängigkeit
ohne zusätzlichen gemessenen Nutzen der längeren
Vorgeschichte.
[Messwerte](large-pruning-history-tail1.tsv)

Der End-to-End-Kurzlauf der Readout-Ablation auf einem
vorhandenen kleineren Archiv bestätigte, dass der
Benchmark bei aktivem assoziativem Speicher von null
verschiedene Margen erfassen kann. Das Vorzeichen
wechselte zwischen den beiden Büchern. Die Large-Probe
wird separat ausgewertet.

Die optionale Einstellung `--key-block 64` fasst beim
assoziativen Readout mehr Eingabemerkmale pro Schlüssel
zusammen. Bei 2.413 Merkmalen sinkt die Schlüsselbreite
von 151 auf 38. Die FP32-Assoziationsmatrix beansprucht
dadurch pro Sitzung 366.776 statt 1.457.452 Bytes.
Diese berechneten Größen meldet der Trainer für jeden
Lauf. Sie enthalten keine Trainings-Tapes oder temporären
Kopien. Der Vergleich hält Checkpoints, Trainingsfenster,
Schreibregel und Anzahl Zieltokens konstant.

Der Schlüsselbreiten-Report prüft die Trainingskommandos
bis auf Ausgabepfad und Blockgröße sowie die bewerteten
Zieltokenzahlen. Danach gibt er Matrixgröße, Trainingszeit
und Verlustdifferenz je Dokument aus.

```sh
python3 docs/benchmarks/tools/associative_width_report.py \
  "$BLOCK16_OUTPUT" "$BLOCK64_OUTPUT" 17-normalized-delta 37-normalized-delta
```

Der erste Large-Kontextvergleich mit Blockgröße 16 ist
für Seed 17 abgeschlossen. Ohne Speicher blieb die Marge
bei null. Mit Speicher war sie für PG55 positiv und für
PG16 negativ. Bei 1.024 Kontexttokens betrug sie
+0,000624 beziehungsweise −0,000177 Nats pro Token.
Die Marge bei 1.024 Tokens war jeweils nahezu gleich
wie bei 256 Tokens. Der Speicher erzeugt damit eine
messbare Präfixabhängigkeit. Ein reproduzierbarer Vorteil
des richtigen langen Präfixes über beide Bücher bleibt
offen.
[Messwerte](large-associative-history-seed17.tsv)

Für Seed 17 mit Blockgröße 64 betrug die Marge bei
1.024 Kontexttokens +0,001656 Nats pro Token auf PG55
und +0,000014 auf PG16. Bei beiden Büchern stimmten
die Margen für 256 und 1.024 Tokens nahezu überein.
Der Sprachkopf ohne Speicher blieb in allen Fenstern
bei null. Die kleinere Matrix erhält damit eine
messbare Präfixabhängigkeit in diesem Modellseed.
Die gelernte Retention unterscheidet sich zwischen
den Blockgrößen. Eine isolierte Wirkung des
Schlüsselrasters lässt sich daraus nicht ableiten.
[Messwerte](large-associative-history-block64-seed17.tsv)

Der Report weist außerdem den absoluten Verlust mit
tatsächlicher Vorgeschichte aus. Für Seed 17 und 1.024
Tokens verbesserte der Speicher bei beiden Blockgrößen
den Verlust auf PG16 um rund 0,055–0,057 Nats pro Token.
Auf PG55 stieg der Verlust dagegen um rund 0,024–0,032.
Damit kann eine positive Präfixmarge auch dort auftreten,
wo der Speicher den absoluten Vorhersageverlust erhöht.
Die Margen und die Abweichungen zur Speicherkontrolle
werden deshalb gemeinsam bewertet.

### Retention bei Normalized Delta

Für identische nachfolgende Schlüssel und Werte begrenzt
Lean den quadrierten Abstand zweier reellwertiger
Assoziationszeilen nach (n) Schreibschritten durch
(r^{2n}) mal den Anfangsabstand. Der Satz verwendet
die vollständige Normalized-Delta-Aktualisierung mit dem
Divisor (max(1,lVert kVert^2)). Die gemeinsamen
Schreibsignale sind eine Annahme. Der Satz erfasst
keine Unterschiede im Backbone und keine FP32-Rundung.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/6f9f1f5)

Die Kontrollrunde für das Schlüsselraster hält die
Retention bei `0.95`, dem Startwert der lernbaren
Variante. Sie führt für beide Large-Seeds dieselben
32 Updates durch. Die Reihenfolge der Blockgrößen
16 und 64 wird zwischen den beiden Seeds gewechselt.
Die Parameter für die Kontrolle sind
`--fixed-retention 0.95 --key-block 16` beziehungsweise
`--fixed-retention 0.95 --key-block 64`.

Bei Blockgröße 16 bestätigt Seed 37 das Muster beim
absoluten Verlust aus Seed 17. Mit 1.024 Kontexttokens
senkt der Speicher den Verlust auf PG16 um 0,032250
Nats pro Token. Auf PG55 steigt er um 0,021624.
Die tatsächliche Vorgeschichte ist bei Seed 37 auf
beiden Büchern günstiger als die vertauschte. Die
Margen ändern sich zwischen 256 und 1.024 Tokens um
weniger als 0,000001 Nats pro Token.
[Messwerte](large-associative-history-seed37.tsv)

### Matrixkopie beim assoziativen Schreiben

Das Framework teilt die fertig berechnete Matrix über
ihren ursprünglichen Vektor. Beim Übergang entfällt
dadurch eine Kopie der Matrix. Auf dem Large-Archiv
für Seed 17 mit Blockgröße 16 lieferten beide Builds
in fünf abwechselnden Runden exakt dieselbe Ausgabe
für die 12 Fenster aus PG55 mit 64 Kontexttokens.
Das mediane Verhältnis der Prozesslaufzeiten nach
und vor der Änderung betrug 0,998, bei einer Spannweite
von 0,994 bis 1,025. Damit ist in diesem Versuch keine
belastbare Beschleunigung messbar. Die Zeiten schließen
Archivladen und Prozessstart ein. Andere Trainings- und
Auswertungsprozesse liefen parallel.
[Zeitmessungen](large-associative-state-copy-timing.tsv) ·
[Framework-Änderung](https://github.com/SirGator/NERVA/commit/854365b)

```sh
"$TRAIN_TEXT" --score-window-boundaries "$MEMORY_17" --archived-readout \
  256 16 --histories=64 --per-boundary "$CORPUS/pg55.txt"
```

Bei Blockgröße 64 und Seed 37 fiel die Präfixmarge
bei 1.024 Tokens auf beiden Büchern negativ aus.
Sie betrug −0,002757 Nats pro Token auf PG16 und
−0,003029 auf PG55. Dagegen waren die Margen mit
Blockgröße 16 bei diesem Seed positiv. Der absolute
Verlust mit echtem Präfix sank auch mit Blockgröße 64
auf PG16 um 0,019267 und stieg auf PG55 um 0,045702
gegenüber dem Sprachkopf ohne Speicher. Der Wechsel
des Vorzeichens bei lernbarer Retention zeigt, dass
die kleinere Matrix den Vorteil des tatsächlichen
Präfixes über Seeds hinweg nicht reproduziert.
[Messwerte](large-associative-history-block64-seed37.tsv)

Der vollständige Vergleich mit lernbarer Retention
zeigt auf beiden Seeds einen höheren Verlust bei
Blockgröße 64. Auf den beiden Testbüchern beträgt
der Anstieg 0,0053 bis 0,0085 Nats pro Token. Die
Matrix ist rund 75 % kleiner. Die Update-Schleife
war in den Einzelläufen rund 27–28 % kürzer.
Diese Zeitmessung schließt die anschließende
Auswertung und den Export aus. Weil die Läufe zeitlich
überlappten, bedarf der Geschwindigkeitsgewinn
einer isolierten Wiederholungsmessung.
[Messwerte](large-associative-key-block.tsv)

### Kombination von Pruning und assoziativem Readout

Mit `relay_growth_fit.py --save-training` können die
Strukturläufe zusätzlich fortsetzbare Checkpoints speichern.
Der Kombinationspilot startet beide Arme aus demselben
Large-Checkpoint für Seed 37. Er trainiert den Vollgraphen
und den Graphen mit 50 % Pruning nach Update 16 jeweils
32 Updates weiter. Anschließend passt er auf beiden
Trainingsexporten einen assoziativen Readout mit
Blockgröße 64 und fester Retention 0,95 an. Die
neuronalen Backbones bleiben beim Readout-Fit eingefroren.
Die IDs 0 und 16 im Readout-Runner bezeichnen
die beiden Strukturarme desselben Modellseeds.

```sh
python3 docs/benchmarks/tools/relay_growth_fit.py \
  target/release/examples/train_text "$CORPUS" "$STRUCTURE_OUTPUT" \
  --prune 115800 --control include --save-training "seed37=$LARGE_CHECKPOINT_37"
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$READOUT_OUTPUT" \
  --rule normalized-delta --read-before-write --updates 32 \
  --key-block 64 --fixed-retention 0.95 \
  --model "0=$STRUCTURE_OUTPUT/seed37-control0-training.nt" \
  --model "16=$STRUCTURE_OUTPUT/seed37-prune16-training.nt"
```

Der Interaktionsreport vergleicht den Speichereffekt
im Vollgraphen mit dem Speichereffekt im Pruning-Graphen.
Für beide Topologien wird derselbe Readout-Export
jeweils mit aktivem und deaktiviertem Speicher
ausgewertet. Der Report prüft identische Zielpositionen
in allen vier Armen. Er gibt die Differenz der
Präfixmargen und die Differenz der absoluten Verluste
mit tatsächlichem Präfix jeweils als Wechselwirkung aus.

```sh
python3 docs/benchmarks/tools/pruning_history.py \
  target/release/examples/train_text "$CORPUS" "$HISTORY_OUTPUT" \
  --readout-ablation \
  "full=$READOUT_OUTPUT/0-normalized-delta.nt" \
  "pruned=$READOUT_OUTPUT/16-normalized-delta.nt"
python3 docs/benchmarks/tools/pruning_history_report.py \
  "$HISTORY_OUTPUT" full pruned --readout-ablation --topology-interaction
```

### Training bei fester Retention

Wenn nur der Sprachkopf trainiert wird und die Retention
feststeht, braucht der assoziative Speicher keine
Rückwärtsrechnung. In einem Large-Kurzlauf mit vier
Updates und denselben Trainingsfenstern waren
Inferenzexport und Bewertungsausgabe bytegleich.
Die Update-Schleife dauerte vorher 10,05 s und nachher
6,66 s. Diese Zeitwerte stammen aus je einem Lauf.

Der Vorwärtspfad hält inzwischen nur den aktuellen
Matrixzustand und die Ausgaben für den Sprachkopf.
Damit entfällt bei fester Retention auch die Folge der
Matrix-Snapshots für die Rückwärtsrechnung. Bei
lernbarer Retention oder gemeinsam trainiertem Backbone
wird das Tape weiterhin verwendet.

Der vollständige Vorwärtspfad ohne Matrix-Snapshots
lieferte im selben Vier-Update-Lauf ebenfalls einen
bytegleichen Export und dieselbe Bewertungsausgabe.
Die Update-Schleife dauerte 6,20 s. Der Regressionstest
vergleicht beide Lesereihenfolgen mit dem Tape-Pfad
und prüft Trainingsbericht, Sprachkopf und Bias
nach denselben Updates exakt. Für das Large-Archiv
mit Blockgröße 16 benötigt eine Matrix 1.457.452 Bytes.
Bei 96 aufgezeichneten Schritten enthält das Tape
bis zu 97 solcher Zustände pro Sequenz. Die neue
Vorwärtsrechnung hält während eines Übergangs
höchstens zwei Matrixzustände. Diese Zählung betrifft
ausschließlich die Assoziationsmatrizen.

Für Seed 17 liegt der vollständige Vergleich mit
festgehaltener Retention vor. Blockgröße 64 erhöhte
den Verlust gegenüber Blockgröße 16 um 0,005708
auf PG16 und 0,007856 Nats pro Token auf PG55.
Auch bei identischer Retention bleibt der Nachteil
der kleineren Matrix in diesem Lauf sichtbar.
Der zweite Seed läuft noch.
[Messwerte](large-associative-fixed095-seed17.tsv)

Mit `associative_write_fit.py --history-output VERZEICHNIS`
startet die Kontext-Ablation automatisch nach validiertem
Abschluss aller Fits. Sie nutzt die neu erzeugten Archive
und dieselben Testdokumente.

### Ergebnisse für feste Retention und Pruning-Kombination

Der zweite Large-Seed bestätigt bei Retention 0,95 den
Verlustanstieg durch Blockgröße 64. Auf PG16 stieg der
Verlust um 0,004137 und auf PG55 um 0,006949 Nats pro
Token. Zusammen mit Seed 17 liegt der Testanstieg
zwischen 0,0041 und 0,0079. Die kleinere Matrix spart
damit auch bei fester Retention Speicher auf Kosten
einer kleinen, über beide Seeds konsistenten Einbuße
beim Vorhersageverlust.
[Messwerte Seed 37](large-associative-fixed095-seed37.tsv)

Im Kombinationspilot mit Seed 37 veränderte 50 % Pruning
den Effekt des aktiven Speichers auf den absoluten
Verlust bei 1.024 Kontexttokens um +0,002717 auf PG16
und −0,001085 auf PG55. Die Präfixmargen blieben in
beiden Topologien für beide Bücher negativ. Pruning
veränderte sie um höchstens 0,000163 Nats pro Token.
Die Unterschiede zwischen den Büchern sind in dieser
Probe größer als die gemessene Wechselwirkung mit der
Topologie. Der Vergleich umfasst einen Modellseed
und je zwölf Zielpositionen pro Buch und Kontextlänge.
[Readout-Training](large-pruning-memory-fit.csv) ·
[Wechselwirkungen](large-pruning-memory-interaction.tsv)

### Training mit längerer unbewerteter Vorgeschichte

Die Medium-Probe verwendet 256 Präfixtokens vor jedem
48-Token-Zielfenster. Beide Arme ziehen dieselben
304-Token-Fenster. Der warme Arm verarbeitet die
Vorgeschichte, der kalte Arm startet unmittelbar am
bewerteten Suffix. In beiden Fällen zählen nur die
letzten 48 Übergänge zum Loss. Die Probe hält
Backbone, Schreibregel, Blockgröße 64 und Retention
0,995 konstant. Die automatische Auswertung prüft
danach die Präfixmargen mit aktivem und deaktiviertem
Speicher für beide Seeds.

```sh
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" \
  --prefix-ablation warm --prefix-tokens 256 --sample-prefix-tokens 256 \
  --rule normalized-delta --read-before-write --updates 32 \
  --key-block 64 --fixed-retention 0.995 \
  --model "37=$MEDIUM_CHECKPOINT_37" --model "91=$MEDIUM_CHECKPOINT_91" \
  --history-output "$HISTORY_OUTPUT"
```

Der Kontrolllauf verwendet dieselben Argumente mit
`--prefix-ablation cold` und eigenen Ausgabepfaden.

## Gepackte Validierung der Medium-Piloten

Ein CPU-Kurzlauf nutzte die exportierten Medium-Archive nach
Update 4.096 (Seeds 37 und 91) mit Kontextlänge 48,
64 Zielübergängen aus PG514 und maximal acht gepackten Spuren.
Durch die kurzen Eingaben waren höchstens zwei Spuren gleichzeitig aktiv.

Bei Schwelle 1,05 führte die adaptive Ausführung in beiden
Seeds 126 statt 128 Token-Iterationen und 95 statt 96 gepackte
Schritte aus. Der Verlust stieg in Seed 37 von 5,66999 auf
5,70110 und in Seed 91 von 5,65125 auf 5,67746. Ab
Schwelle 1,5 fielen beide Modelle vollständig auf einen
Schritt pro Token zurück und reproduzierten den Verlust der
festen Tiefe eins. Die gemessenen Arbeitszahlen sind daher
aussagekräftiger als die Einzellaufzeiten dieses Kurztests.
[Validierungsmessungen](medium-packed-halting-validation-smoke.tsv)

## Gepackte CUDA-Validierung der finalen XL-Piloten

Die Modelle mit Seed 17 und 37 nach Update 1.024 wurden
auf 512 Zielübergängen aus PG514 bei Kontextlänge 256
mit maximal acht gepackten Spuren ausgewertet. In diesem
Ausschnitt waren höchstens zwei gleichzeitig aktiv.

| Politik | Iterationen je Seed | Gepackte Schritte je Seed | Verlust Seed 17 | Verlust Seed 37 |
| --- | ---: | ---: | ---: | ---: |
| Feste Tiefe 2 | 1.024 | 512 | 6,58554 | 6,59197 |
| Adaptiv mit Schwelle 1,35 | 1.021 | 511 | 6,58605 | 6,59370 |
| Feste Tiefe 1 oder adaptiv ab Schwelle 1,5 | 512 | 256 | 8,20008 | 8,16750 |

Die Schwelle 1,35 dominierte die Schwellen 1,05, 1,1 und 1,2
auf der gemeinsamen Pareto-Front beider Seeds. Sie sparte
gegenüber voller Tiefe nur drei Token-Iterationen und einen
gepackten Schritt. Die aggressive Schwelle halbierte die Arbeit,
erhöhte den Verlust aber deutlich. Die Laufzeiten stammen aus
einer Ausführung pro Politik. Die Auswertung nutzt ausschließlich
den Validierungsausschnitt und bestätigt keinen belastbaren
Laufzeitgewinn einer verlustarmen adaptiven Politik.
[Messwerte](xl-final-halting-validation.tsv)

Die feinere Schwellenreihe von 1,36 bis 1,48 verwendete
dieselben Archive und 512 Validierungsziele. Bei 1,38
liefen beide Seeds mit 510 statt 512 gepackten Schritten.
Bei 1,40 waren es 433 und 424 Schritte, der Verlust
stieg dabei um 0,905 und 1,000 Nats gegenüber Tiefe zwei.
Bei 1,44 erreichten beide Seeds durchgehend Tiefe eins.
Die feinere Reihe findet somit einen Zwischenbereich
mit messbarer Arbeitsreduktion und erheblichem Verlustanstieg.
[Messwerte](xl-halting-transition.tsv)

Die vorab aus der Validierungsreihe gewählten Schwellen
1,38 und 1,40 wurden anschließend auf jeweils 512
Zielübergängen aus PG55 und PG16 geprüft. Bei 1,38
sank die gepackte Arbeit in allen vier Kombinationen
aus Seed und Buch von 512 auf 510 Schritte. Der Verlust
stieg gegenüber Tiefe zwei um 0,007 bis 0,025 Nats.
Bei 1,40 sank die gepackte Arbeit auf 391 bis 434
Schritte, während der Verlust um 1,169 bis 1,451 Nats
stieg. Der starke Qualitätsabfall im Übergangsbereich
trat damit auf beiden Testbüchern erneut auf.
[Testmesswerte](xl-halting-heldout.tsv)

Der Nachtrainingsrunner akzeptiert vorhandene Trainingsarchive
über wiederholbare Argumente `--checkpoint SEED=PFAD`.
`--updates N` setzt das Budget je Arm. Mit expliziten Archiven
laufen die Fits standardmäßig sequenziell, um den Speicherbedarf
großer Modelle zu begrenzen. `--validation-only` führt die
Schwellenauswahl aus und lässt die Testbücher unangetastet.

## Nachtraining der Rechentiefe am finalen XL-Checkpoint

Beide Varianten starteten bei Seed 37, Update 1.024 und
verarbeiteten 3.072 Zieltokens in 32 Updates. Beim wechselnden
Training entfielen 1.536 Zieltokens auf Tiefe eins. Die folgende
Auswertung umfasst 1.024 Ziele aus PG514 bei Kontextlänge 48.

| Training | Tiefe 2 | Tiefe 1 | Adaptiv bei 1,38 | Gepackte Schritte bei 1,38 |
| --- | ---: | ---: | ---: | ---: |
| Startcheckpoint | 6,56206 | 8,16496 | 6,64543 | 282 |
| Nachtraining mit voller Tiefe | 7,03937 | 8,62791 | 7,10736 | 282 |
| Nachtraining mit wechselnder Tiefe | 6,88752 | 8,40171 | 6,95801 | 282 |

Das wechselnde Nachtraining lag bei beiden festen Tiefen
vor dem Nachtraining mit voller Tiefe. Der unveränderte
Startcheckpoint erreichte bei allen abgefragten Politiken
den niedrigeren Verlust. Bei Schwelle 1,38 sparte das
wechselnde Modell 6 von 288 gepackten Schritten, genauso
viele wie vor dem Nachtraining. Die Daten stammen aus einem
Seed und einem Validierungsausschnitt bei kurzer Kontextlänge.
[Validierung](xl-depth-fit-seed37.tsv) ·
[Eingabeprüfsummen](xl-depth-fit-seed37-inputs.json)
