# Integrierter Textpilot

Der Pilot trainiert die kontinuierliche zyklische Token-Architektur
auf bestehenden englischen Fachtexten. Er verwendet 3.072 Neuronen,
vier Schichten, Zielgrad 24 und zwei interne Schritte pro Zeichen.
Synapsen, Embedding und Vokabularprojektion einschließlich Bias
umfassen zusammen 146.014 Koeffizienten. Die Eingabe wird in eine
feste ASCII-Zeichenmenge normalisiert. Das Modell trainiert mit
Cross-Entropy, AdamW und Sequenz-BPTT auf der CPU.

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md ./text-pilot-17 512
```

Der Ausgabepfad muss neu sein. Die drei Dateien dienen in dieser
Reihenfolge dem Training, der Validierung und dem Test. Sie stammen
aus Framework-Commit `1901867` und teilen ein Fachgebiet.
Der Pilot zieht mit festem Seed vier Sequenzen pro Update.
Validierung und Test verwenden je die ersten 16 getrennten
Fenster mit 24 Vorhersagen. Die Bigramm-Referenz verwendet
Add-One-Glättung und dieselben Testvorhersagen. Die Auswertung
nach 512 Updates ist ein einzelner Pilotlauf ohne Modellauswahl.
Die Laufzeit auf dem Ryzen 9 7900X lag bei 49,305 Sekunden.

| Messwert | Verlust in Nats pro Zeichen |
| --- | ---: |
| Validierung vor Training | 5,903842 |
| Validierung nach Training | 2,722474 |
| Test nach Training | 2,671691 |
| Bigramm auf dem Test | 2,555242 |

Der Lauf erzeugt `training.nt` und `model.nt`. Nach erneutem Laden
prüft er den identischen Testverlust und generiert zu zwei
Testprompts mit Temperatur 0,8. Beispiel für den Anfang einer
Ausgabe mit Prompt `local resour`:

> ivlllall and wo the ons on thepathe gerozeedes

Das Modell erzeugt Zeichenfolgen aus einem gespeicherten
Trainingslauf. Die Ausgabe ist noch kaum lesbar, und der
Testverlust liegt über der einfachen Bigramm-Referenz. Ein
Transformer-Vergleich, weitere Seeds und breitere Korpora
stehen aus.

## Gepaarter Vergleich mit einem kleinen Transformer

```sh
for seed in 17 37 91; do
  cargo run --release --locked --features checkpoint --example train_text -- \
    ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
    ../NERVA/docs/development-field.md "./text-paired-$seed" 256 \
    --transformer "--seed=$seed"
done
```

Der Vergleich verwendet den vorhandenen kausalen Pre-Norm-Transformer
mit einem Block, Breite 128 und Feedforward-Breite 267. Er besitzt
145.967 Parameter gegenüber 146.014 gezählten Koeffizienten bei NERVA.
Je Seed sehen beide Modelle dieselben vier Sequenzen pro Update,
insgesamt 24.576 Zeichenvorhersagen. Die Stichprobenfolge ist für
alle Seeds identisch. Die Seeds variieren die Initialisierung.
Die Auswertung verwendet dieselben Validierungs- und Testfenster
wie der Pilot. Beide Modelle nutzen ihre bestehenden
AdamW-Einstellungen. Die Trainingszeiten messen die jeweiligen
Update-Aufrufe auf derselben CPU. NERVA nutzt vier Worker, der
Referenzcode einen. Gleiche Update- und Datenbudgets entsprechen
hier keinem gleichen Rechenbudget.

| Modell | Validierungsverlust | Testverlust | Mittlere Updatezeit gesamt |
| --- | ---: | ---: | ---: |
| NERVA | 2,8855 | 2,8595 | 22,725 s |
| Kleiner Transformer | 2,6688 | 2,6929 | 2,435 s |
| Bigramm | — | 2,5552 | — |

Der Transformer erreicht in allen drei Seeds einen niedrigeren
Validierungs- und Testverlust. Beide trainierten Modelle liegen
bei diesem kurzen Trainingsbudget über der Bigramm-Referenz.
Die Zahlen gelten für diese Implementierungen, das gewählte
Trainingsbudget und die drei fachlich verwandten Dokumente.
Freie Textqualität wurde zwischen den Modellen nicht bewertet.
[Einzelmessungen](text-pilot-paired.csv)

## Längerer gepaarter Lauf und freie Fortsetzungen

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md ./text-long-pair-17 1024 \
  --transformer --seed=17
```

Der Lauf verlängert das gepaarte Training mit Seed 17 auf 1.024
Updates und 98.304 Vorhersagen je Modell. Alle 256 Updates wird
das Validierungsfenster ausgewertet. Das Testdokument wird erst
nach dem letzten Update ausgewertet. Für die freien Beispieltexte
verwenden beide Modelle dieselben beiden zurückgehaltenen Prompts
und Greedy-Decoding. Der Transformer verwendet dabei ein rollendes
Fenster von 24 Zeichen. NERVA führt seinen rekurrenten Zustand
weiter. Die Beispiele messen keine allgemeine Textqualität.

| Updates | NERVA-Validierung | Transformer-Validierung |
| ---: | ---: | ---: |
| 256 | 2,8760 | 2,6550 |
| 512 | 2,7225 | 2,6572 |
| 768 | 2,6171 | 2,6503 |
| 1.024 | 2,4759 | 2,5779 |

Nach 1.024 Updates liegt NERVA auf der Validierung vorn. Auf dem
separaten Testdokument liegt der Transformer mit 2,6506 weiterhin
vor NERVA mit 2,7480. Die Bigramm-Referenz erreicht 2,5552.
Der CPU-Aufwand der Updates beträgt 92,434 s für NERVA und
10,436 s für den Transformer. Der Vergleich nutzt einen Seed.

Beim Prompt `local resour` beginnt NERVA mit `e the the the`
und der Transformer mit `e t t t`. Der zweite Prompt löst
dieselben Wiederholungsmuster aus. Beide Modelle scheitern in
diesen freien Greedy-Proben an zusammenhängendem Text.
[Messwerte](text-pilot-long-pair.csv)

## Decodierung mit festen Gewichten

```sh
cargo run --release --locked --features checkpoint --example compare_decoding -- \
  ./text-long-pair-17/model.nt 'local resour' 'oping tissue' 'a resource ' 'all processing'
```

Der Vergleich lädt für jede Kombination denselben exportierten
Trainingsstand nach 1.024 Updates und beginnt mit dessen identischem
Zufallszustand. Die vier Prompts stammen aus dem Testdokument.
Jede Fortsetzung enthält 64 Zeichen. Die Sampling-Varianten
verwenden Temperatur 0,8. Nucleus-Sampling begrenzt die kumulierte
Wahrscheinlichkeitsmasse auf den kleinsten Präfix, der 0,9 erreicht.
Die letzte Variante bestraft außerdem Zeichen aus den letzten
24 Prompt- oder Generierungspositionen mit Faktor 1,4.

| Decoder | Wiederholte Zeichen-Vierergruppen |
| --- | ---: |
| Greedy | 228/244 |
| Temperatur | 20/244 |
| Nucleus | 19/244 |
| Nucleus mit Wiederholungsstrafe | 5/244 |

Gezählt wird die Zahl aller überlappenden Vierergruppen abzüglich
der Zahl unterschiedlicher Vierergruppen je Fortsetzung. Ein
Wiederholungslauf reproduzierte alle Zeichen exakt. Die niedrigste
Wiederholungszahl ging weiterhin mit kaum lesbaren Ausgaben einher.
Die Messung betrifft ausschließlich die Decodierung desselben
Modells und umfasst vier Prompts.
[Ausgaben und Zählwerte](text-pilot-decoding.tsv)

## Mehr Trainingsdokumente bei festem Budget

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md ./text-multi-doc-17 1024 \
  --transformer --seed=17 \
  --train-extra=../NERVA/docs/aesm.md \
  --train-extra=../NERVA/docs/neuromodulation.md \
  --train-extra=../NERVA/docs/adaptive-sensory-tissue.md \
  --train-extra=../NERVA/docs/retinal-field.md
```

Der Zusatzlauf verteilt die 1.024 Updates über fünf englische
Fachdokumente. Die Stichproben sind gleichverteilt über alle
zulässigen Startpositionen. Kein Trainingsfenster und kein
Bigramm-Übergang überschreitet eine Dokumentgrenze. Innerhalb
dieses Laufs erhalten beide Modelle identische Batches.
Validierung, Test, Initialisierungsseed und Modellgrößen
entsprechen dem Lauf mit einem Trainingsdokument.
Die Stichproben unterscheiden sich zwischen den beiden Korpora.

| Trainingskorpus | NERVA-Test | Transformer-Test | Bigramm-Test |
| --- | ---: | ---: | ---: |
| 82.301 Zeichen, ein Dokument | 2,7480 | 2,6506 | 2,5552 |
| 115.454 Zeichen, fünf Dokumente | 2,5487 | 2,6205 | 2,4964 |

Mit fünf Dokumenten liegt NERVA bei festem Updatebudget auf dem
Test vor dem Transformer, während das Bigramm den niedrigsten
Verlust behält. Auf der Validierung liegt der letzte NERVA-Wert
bei 2,4895 gegenüber 2,4759 im Ein-Dokument-Lauf. Die freien
Greedy-Ausgaben wiederholen bei beiden Modellen weiterhin kurze
Folgen. Das Ergebnis gilt für einen Seed, ein Fachgebiet und
die festgelegten Auswertungsfenster.
[Messwerte](text-pilot-multi-doc.csv)

## Auswertung ganzer Dokumente

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  --evaluate ./text-multi-doc-17/model.nt ../NERVA/docs/development-field.md \
  ../NERVA/docs/competitive-recovery.md ../NERVA/docs/contact-budget.md
```

Der Modus wertet ein gespeichertes Modell ohne Training aus. Die
Präfixauswertung reproduziert die bisherigen ersten 16 Fenster.
Die vollständige Auswertung verwendet Fenster mit bis zu 24
Vorhersagen. Benachbarte Fenster teilen ein Grenzzeichen.
Dadurch wird jeder Zeichenübergang genau einmal bewertet,
einschließlich des letzten Teilfensters. Der Zustand wird pro
Fenster neu initialisiert. Die beiden zusätzlichen Dokumente
wurden in keinem der beiden Trainingsläufe verwendet.

| Testdokument | Vorhersagen | Ein Trainingsdokument | Fünf Trainingsdokumente |
| --- | ---: | ---: | ---: |
| `development-field.md` | 4.711 | 2,9346 | 2,7828 |
| `competitive-recovery.md` | 7.353 | 2,6568 | 2,6574 |
| `contact-budget.md` | 2.951 | 2,8452 | 2,6745 |
| Nach Vorhersagen gewichtet | 15.015 | 2,7810 | 2,7001 |

Die Verluste sind Nats pro Zeichen. Die Verbesserung des
ursprünglichen Testpräfixes zeigt sich auch auf dem gesamten
Dokument, fällt dort aber kleiner aus. Auf `competitive-recovery.md`
bleibt der Verlust praktisch gleich. Die Top-1-Treffer steigen
insgesamt von 4.104 auf 4.117. Der Vergleich untersucht nur
die beiden exportierten NERVA-Modelle desselben Seeds.
[Rohdaten](text-pilot-full-evaluation.tsv)

## Wiederholung des Fünf-Dokumente-Laufs

Der Fünf-Dokumente-Lauf wurde mit den Seeds 37 und 91 wiederholt.
Parameterzahlen, 1.024 Updates, Trainingsfenster je Update,
Validierungs- und Testauswertung blieben gleich. Wie im
Ein-Dokument-Vergleich variiert nur die Modellinitialisierung
zwischen Seeds. Die Reihenfolge der Trainingsfenster bleibt
identisch.

| Seed | NERVA-Testpräfix | Transformer-Testpräfix | Vollständige Dokumente, NERVA |
| ---: | ---: | ---: | ---: |
| 17 | 2,5487 | 2,6205 | 2,7001 |
| 37 | 2,5440 | 2,5768 | 2,6547 |
| 91 | 2,5846 | 2,5979 | 2,7021 |

Die Verluste sind Nats pro Zeichen. Das Bigramm erreicht auf
dem Testpräfix 2,4964. NERVA liegt im Mittel bei 2,5591,
der Transformer bei 2,5984. Auf allen drei Seeds ist die
Richtung des paarweisen Vergleichs gleich. Die 15.015
Vorhersagen der vollständigen Dokumente wurden pro Seed
aus dem exportierten NERVA-Modell ausgewertet. Für diese
Gesamtauswertung liegt kein neuer Transformer-Vergleich vor.
Beide neu trainierten Modelle wiederholen bei Greedy-Ausgabe
weiterhin kurze Folgen.
[Messwerte Testpräfix](text-pilot-multi-doc-seeds.csv)
[Messwerte vollständige Dokumente](text-pilot-multi-doc-full-seeds.tsv)

## Transformer und Bigramm auf vollständigen Dokumenten

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md - 1024 --seed=17 \
  --reference-from=./text-multi-doc-17/model.nt \
  --train-extra=../NERVA/docs/aesm.md \
  --train-extra=../NERVA/docs/neuromodulation.md \
  --train-extra=../NERVA/docs/adaptive-sensory-tissue.md \
  --train-extra=../NERVA/docs/retinal-field.md \
  --test-extra=../NERVA/docs/competitive-recovery.md \
  --test-extra=../NERVA/docs/contact-budget.md
```

Der Referenzmodus lädt das bereits exportierte NERVA-Modell
und trainiert nur den parameterangepassten Transformer mit
dem ursprünglichen Seed und der ursprünglichen Stichprobenfolge.
Er schreibt keine neuen Modellarchive. Beide Modelle erhalten
bei der vollständigen Auswertung dieselben Fenster, einschließlich
der letzten Teilfenster. Das Bigramm bewertet dieselben
Zeichenübergänge und wird wie zuvor auf den fünf Trainingsdokumenten
mit Add-One-Glättung bestimmt.

| Seed | NERVA vollständig | Transformer vollständig | Bigramm vollständig |
| ---: | ---: | ---: | ---: |
| 17 | 2,7001 | 2,6607 | 2,5561 |
| 37 | 2,6547 | 2,6368 | 2,5561 |
| 91 | 2,7021 | 2,6417 | 2,5561 |
| Mittel | 2,6856 | 2,6464 | 2,5561 |

Jeder Seed umfasst 15.015 Vorhersagen. Die Werte sind nach
Vorhersagezahl gewichtete Verluste in Nats pro Zeichen.
Die bisherigen Transformer-Validierungs- und Testpräfixwerte
wurden bei der erneuten Berechnung auf sechs Dezimalstellen
reproduziert. Die NERVA-Verluste stimmen mit der früheren
vollständigen Auswertung überein. Auf dem vollständigen
ursprünglichen Testdokument dreht sich die Rangfolge vom Präfix
bei jedem Seed um. Auch über die drei Dokumente zusammen liegt
der Transformer bei allen Seeds vorn. Die Bigramm-Referenz
erreicht auf jedem vollständigen Dokument den niedrigsten Verlust.
[Rohdaten](text-pilot-full-reference.tsv)

## Längere Trainingsfenster bei gleicher Vorhersagezahl

Der Zusatzlauf verwendet dieselben fünf Dokumente, Seed 17 und
1.024 Updates. Er ändert die Trainingsfenster von 24 auf 48
Vorhersagen und die Batchgröße von vier auf zwei Sequenzen.
Damit bleiben 96 Vorhersagen pro Update und 98.304 insgesamt
erhalten. Die Auswertung nutzt weiter höchstens 24 Vorhersagen
pro Fenster auf denselben vollständigen Testdokumenten.
Geändert werden gemeinsam die ununterbrochene Trainingslänge,
die Verteilung der gezogenen Fenster und die parallele Batchbreite.

Zur Reproduktion den Befehl für den Fünf-Dokumente-Lauf mit
Seed 17 und neuem Ausgabepfad verwenden. Ergänzt werden
`--train-context=48`, `--test-extra=../NERVA/docs/competitive-recovery.md`
und `--test-extra=../NERVA/docs/contact-budget.md`. Beide
Modelle werden in diesem Lauf neu trainiert.

| Training | NERVA vollständig | Transformer vollständig | Bigramm vollständig |
| --- | ---: | ---: | ---: |
| 24 Vorhersagen je Fenster | 2,7001 | 2,6607 | 2,5561 |
| 48 Vorhersagen je Fenster | 2,8453 | 2,6739 | 2,5561 |

Die Verluste sind Nats pro Zeichen über 15.015 identische
Testübergänge. NERVA verschlechtert sich auf jedem der drei
Dokumente. Die CPU-Updatezeit für NERVA steigt von 92,6 auf
155,3 Sekunden. Greedy-Fortsetzungen wiederholen weiterhin
kurze Folgen. Der Versuch umfasst einen Seed und prüft
längere Trainingsfenster bei gleicher kurzer Auswertung.
[Rohdaten](text-pilot-training-context.tsv)

## Mischung mit der Bigramm-Referenz

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  --mix-bigram ./text-multi-doc-17/model.nt ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/aesm.md \
  ../NERVA/docs/neuromodulation.md ../NERVA/docs/adaptive-sensory-tissue.md \
  ../NERVA/docs/retinal-field.md -- ../NERVA/docs/development-field.md \
  ../NERVA/docs/competitive-recovery.md ../NERVA/docs/contact-budget.md
```

Der Versuch mischt Vorhersagewahrscheinlichkeiten beider
Komponenten. Für jeden exportierten NERVA-Seed wählt er den
NERVA-Anteil aus 0, 0,25, 0,5, 0,75 und 1 anhand des Verlusts
auf dem vollständigen Validierungsdokument. Auf dem Test werden
nur das gewählte Gewicht und die beiden Einzelkomponenten
ausgewertet. Der Sequenzzustand wird wie im bisherigen
Volltest nach höchstens 24 Vorhersagen neu gestartet.
Modellgewichte und Bigramm-Zählungen bleiben während der
Auswertung fest. Die Mischung wird logarithmisch stabil
ausgewertet.

| Seed | Bigramm | Gewählte Mischung | NERVA |
| ---: | ---: | ---: | ---: |
| 17 | 2,5561 | 2,4724 | 2,7001 |
| 37 | 2,5561 | 2,4664 | 2,6547 |
| 91 | 2,5561 | 2,4728 | 2,7021 |

Die Validierung wählt bei allen drei Seeds einen NERVA-Anteil
von 0,5. Auf 15.015 Testvorhersagen je Seed erreicht die
Mischung im Mittel 2,4705 Nats pro Zeichen und liegt auf jedem
der drei Dokumente unter beiden Einzelkomponenten. Das zeigt,
dass die NERVA-Verteilung nützliche Information über das
Bigramm hinaus beiträgt. Der Befund gilt für Vorhersagen mit
vorgegebenem Kontext. Freie Generierung wurde in diesem
Versuch nicht bewertet.
[Rohdaten](text-pilot-bigram-mix.tsv)

## Freie Fortsetzungen mit der Bigramm-Mischung

```sh
cargo run --release --locked --example train_text --features checkpoint -- \
  --generate-mix ./text-multi-doc-17/model.nt 0.5 \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/aesm.md \
  ../NERVA/docs/neuromodulation.md ../NERVA/docs/adaptive-sensory-tissue.md \
  ../NERVA/docs/retinal-field.md -- 'local resour' 'oping tissue' \
  'a resource ' 'all processing'
```

Der Modus erzeugt pro Prompt und Variante 128 Zeichen. Er
vergleicht Bigramm, gleiche Mischung und NERVA jeweils mit
Greedy-Decoding und Sampling aus der unveränderten Verteilung.
Die Mischung verwendet das Gewicht aus dem Validierungslauf.
Beim Sampling startet jede Fortsetzung mit demselben
Zufallszustand. Die Tabelle summiert über vier Prompts und
drei Modellseeds. Das Bigramm ist von der Modellinitialisierung
unabhängig und wiederholt sich deshalb über die Seeds.
Die Wortzählung prüft lediglich, ob vollständige alphabetische
Abschnitte im Trainingskorpus vorkommen. Wortfragmente an
beiden Grenzen werden ausgelassen.

| Decoder | Modell | Wiederholte Vierergruppen | Bekannte vollständige Wörter |
| --- | --- | ---: | ---: |
| Greedy | Bigramm | 1.452/1.500 | 372/372 |
| Greedy | Mischung | 1.455/1.500 | 405/405 |
| Greedy | NERVA | 1.420/1.500 | 449/453 |
| Sampling | Bigramm | 12/1.500 | 60/225 |
| Sampling | Mischung | 15/1.500 | 30/207 |
| Sampling | NERVA | 45/1.500 | 39/220 |

Die Mischung bricht die periodischen Greedy-Schleifen nicht.
Beim Sampling sinken die Wiederholungen gegenüber reinem
NERVA, während der Anteil bekannter Wörter ebenfalls sinkt.
Die niedrigere Kreuzentropie mit vorgegebenem Kontext
übersetzt sich in diesen Proben nicht in zusammenhängenden
Text. Ein Wiederholungslauf für Seed 17 reproduzierte
sämtliche Ausgaben exakt.
[Alle Fortsetzungen](text-pilot-mix-generation.tsv)

## Lernrate des Backbones

Der gleiche Fünf-Dokumente-Lauf mit Seed 17 und 1.024 Updates
wird mit `--backbone-lr=0.001` wiederholt. Die bisherige Rate
beträgt 0,0001. Embedding und Readout verwenden weiterhin 0,02.
Die Topologie, Initialisierung, Trainingsfenster, AdamW-Parameter
und Evaluationsfenster bleiben gleich. Die beiden zusätzlichen
Testdokumente werden wie im vollständigen Referenzvergleich
über `--test-extra` angegeben. Das Modell startet mit
identischen Vorhersagen. Die Änderung wirkt erst bei den
Optimizer-Updates.

| Backbone-Lernrate | NERVA-Validierung | NERVA vollständiger Test | CPU-Trainingszeit |
| ---: | ---: | ---: | ---: |
| 0,0001 | 2,4895 | 2,7001 | 92,6 s |
| 0,001 | 2,4471 | 2,5915 | 91,4 s |

Die höhere Rate verbessert den Verlust auf allen drei
vollständigen Testdokumenten mit insgesamt 15.015
Vorhersagen. Der erneut trainierte Transformer reproduziert
2,6607, das Bigramm bleibt bei 2,5561 Nats pro Zeichen.
Die höhere Rate erbringt bei diesem Seed und Budget einen
Testvorteil gegenüber der Transformer-Referenz. Greedy
wiederholt auf beiden Testprompts weiterhin kurze Folgen.
Die Wiederholung über drei Seeds folgt im nächsten Abschnitt.
[Rohdaten](text-pilot-backbone-rate.tsv)

### Wiederholung der Lernratenänderung

Die beim ersten Lauf untersuchte Lernrate 0,001 wurde mit
Seeds 37 und 91 wiederholt. Beide Läufe verwenden dieselben
fünf Trainingsdokumente, 1.024 Updates und den
vollständigen Drei-Dokumente-Test. Je Seed stammt die
Standardrate aus dem bereits dokumentierten Lauf.
Die Transformer-Referenz wurde im neuen Lauf erneut
trainiert und auf identische Testwerte geprüft. Die beiden
Wiederholungen liefen gleichzeitig. Ihre gemessenen Zeiten
werden deshalb nicht mit den seriellen Ausgangsläufen
verglichen.

| Seed | NERVA 0,0001 | NERVA 0,001 | Transformer | Bigramm |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 2,700068 | 2,591548 | 2,660694 | 2,556058 |
| 37 | 2,654671 | 2,593381 | 2,636757 | 2,556058 |
| 91 | 2,702087 | 2,586250 | 2,641666 | 2,556058 |
| Mittel | 2,685608 | 2,590393 | 2,646372 | 2,556058 |

Der mittlere Testverlust sinkt um 0,095215 Nats pro Zeichen.
Mit der höheren Rate liegt NERVA bei allen drei Seeds
unter der Transformer-Referenz und über dem Bigramm.
Die Transformer- und Bigramm-Testwerte stimmen auf allen
Dokumenten bis auf neun Nachkommastellen mit den Referenzläufen
überein. Kurze Greedy-Fortsetzungen zeigen weiterhin
Wiederholungen. Die drei Seeds prüfen die Empfindlichkeit
gegenüber der Initialisierung bei festem Korpus und Trainingsbudget.
[Rohdaten je Seed und Dokument](text-pilot-backbone-rate-seeds.tsv)

### Freie Fortsetzungen nach der Lernratenänderung

Die sechs exportierten Modelle aus der Lernratenablation werden
paarweise pro Seed ausgewertet. Für jedes Archiv wählt
`--mix-bigram` den Mischanteil auf demselben Validierungsdokument
wie im ursprünglichen Mischversuch. Danach erzeugt
`--generate-mix` je 128 Zeichen auf denselben vier Testprompts.
Die Trainingsdokumente, Greedy-Regel und der Sampling-Seed 73
sind in allen Paaren gleich. Damit lässt sich der Effekt der
Lernrate unter beiden Decodern direkt vergleichen. Die vier
Prompts wurden bereits im Pilotprojekt ausgewertet.

Eine zweite Gruppe benutzt die ersten 24 normalisierten Zeichen
jedes der drei Testdokumente als Prompt. Keiner dieser
Zeichenabschnitte kommt in den normalisierten Trainings- oder
Validierungsdokumenten vor. Die Prompts wurden vor Sichtung
ihrer Fortsetzungen festgelegt. Zur Reproduktion die oben
gezeigten Befehle mit den sechs Archiven verwenden.
`--generate-mix` erhält den Anteil mit dem niedrigsten
Validierungsverlust und für die zweite Gruppe die Argumente
`'local resources in devel'`, `'competition, recovery an'`
und `'local competition for sy'`.

Die Validierung wählt bei allen sechs Archiven einen NERVA-Anteil
von 0,5. Der mittlere Testverlust der Mischung steigt mit der
höheren Lernrate von 2,4705 auf 2,4769 Nats pro Zeichen,
während er für reines NERVA von 2,6856 auf 2,5904 sinkt.
Die Mischung mit der höheren Rate bleibt unter beiden
Einzelkomponenten. Die bisherigen Fortsetzungen der Standardrate
wurden auf den vier alten Prompts exakt reproduziert.

| Decoder auf den neuen Prompts | Modell | Rate | Wiederholte Vierergruppen | Bekannte vollständige Wörter |
| --- | --- | ---: | ---: | ---: |
| Greedy | Bigramm | — | 1.089/1.125 | 279/279 |
| Greedy | Mischung | 0,0001 | 1.098/1.125 | 378/378 |
| Greedy | Mischung | 0,001 | 1.089/1.125 | 301/302 |
| Greedy | NERVA | 0,0001 | 1.098/1.125 | 378/378 |
| Greedy | NERVA | 0,001 | 1.090/1.125 | 228/290 |
| Sampling | Bigramm | — | 9/1.125 | 45/171 |
| Sampling | Mischung | 0,0001 | 9/1.125 | 23/159 |
| Sampling | Mischung | 0,001 | 12/1.125 | 20/140 |
| Sampling | NERVA | 0,0001 | 33/1.125 | 33/172 |
| Sampling | NERVA | 0,001 | 2/1.125 | 17/145 |

Die höhere Rate verringert Wiederholungen beim Sampling aus
reinem NERVA in beiden Promptgruppen. Gleichzeitig sinkt der
Anteil bekannter Wörter. Die Greedy-Ausgaben bleiben stark
repetitiv. Der Bigramm-Kontrollwert enthält dieselbe Fortsetzung
je Prompt für jeden Seed. Die Kennzahlen messen Wiederholung
und Korpuswortschatz. Die Stichprobe mit einem Sampling-Seed
pro Prompt liefert keinen Nachweis für zusammenhängenden Text.
[Fortsetzungen](text-pilot-rate-generation.tsv) ·
[Verluste je Dokument](text-pilot-rate-mix-loss.tsv)

## Decoderwahl auf getrennten Dokumenten

`compare_decoding` erzeugt 64 Zeichen aus jedem der drei Archive
mit Backbone-Lernrate 0,001. Jeder Prompt und Decoder beginnt
mit einem frisch geladenen Modell und dessen Zufallszustand.
Verglichen werden Greedy und drei Sampling-Varianten. Alle
Sampling-Varianten verwenden Temperatur 0,8. Nucleus begrenzt
die Masse auf 0,9. Die Variante mit Wiederholungsabschlag
verwendet zusätzlich den Faktor 1,4 über die letzten 24 Zeichen.

Die Prompts bestehen aus jeweils 24 normalisierten Zeichen.
Für ein Dokument der Länge `n` und `k` Prompts beginnen sie
bei den nullbasierten Offsets `floor(n * i / (k + 1))` für
`i = 1..k`. Das Validierungsdokument liefert acht Prompts und
jedes der drei Testdokumente drei. Alle Validierungsprompts
wurden auf exakte Vorkommen im Trainingskorpus geprüft.
Für Testprompts wurde zusätzlich das Validierungsdokument
geprüft. Die Prompt-Spalte der Rohdaten kann direkt für
`cargo run --release --locked --features checkpoint --example compare_decoding -- MODEL PROMPT...`
verwendet werden.

Gewählt wird unter den Sampling-Varianten der höchste
Validierungsanteil verschiedener bekannter Wörter, bei
Gleichstand die niedrigere Wiederholungsrate. Der Zähler
summiert pro Fortsetzung die Zahl verschiedener vollständiger
Wörter aus dem Trainingswortschatz. Der Nenner zählt alle
vollständigen Wörter. Grenzfragmente bleiben wie zuvor
unberücksichtigt. Die Kennzahl belohnt Wortschatztreffer
und zählt eine wiederholte Wortform pro Fortsetzung nur einmal.

| Decoder | Verschiedene bekannte Wörter, Validierung | Verschiedene bekannte Wörter, Test | Wiederholte Vierergruppen, Test |
| --- | ---: | ---: | ---: |
| Greedy | 19/353 | 18/403 | 1.501/1.647 |
| Temperatur | 47/220 | 37/244 | 39/1.647 |
| Nucleus | 39/233 | 37/258 | 40/1.647 |
| Nucleus mit Wiederholungsabschlag | 17/169 | 26/209 | 6/1.647 |

Die Validierung wählt Temperatur-Sampling. Der
Wiederholungsabschlag vermindert wiederholte Vierergruppen
auf dem Test deutlich und reduziert zugleich den Anteil
verschiedener bekannter Wörter. Die Testfortsetzungen
enthalten weiterhin viele Wortfragmente. Die Ergebnisse
gelten für dieses Modellbudget und diese Decoder-Einstellungen.
Die Testtabelle enthält alle Varianten zum Vergleich.
Ein vollständiger Wiederholungslauf reproduzierte die Rohdaten bytegenau.
[Prompts, Fortsetzungen und Einzelmessungen](text-pilot-decoder-validation.tsv)

## Zwölf Trainingsdokumente bei festem Updatebudget

Der Fünf-Dokumente-Lauf mit Backbone-Lernrate 0,001 wird um
sieben englische NERVA-Dokumente erweitert. Die Zahl
normalisierter Trainingszeichen steigt von 115.454 auf 151.765.
Die Modellgrößen, die Seeds 17, 37 und 91, die drei
Testdokumente und das Validierungsdokument bleiben gleich.
Jeder Lauf enthält weiterhin 1.024 Updates mit 96 Vorhersagen
pro Update. Das größere Korpus ändert die gezogenen Fenster.
Innerhalb jedes Laufs erhalten NERVA und Transformer dieselben
Trainingsbatches. Die drei neuen Läufe liefen parallel.

Für die Reproduktion den Fünf-Dokumente-Befehl jeweils mit
eigenem Ausgabepfad, `--backbone-lr=0.001`, den drei Seeds
und beiden zusätzlichen Testdokumenten aus der Lernratenablation
verwenden. Weitere Trainingsoptionen sind

```text
--train-extra=../NERVA/docs/framework.md
--train-extra=../NERVA/docs/selective-development.md
--train-extra=../NERVA/docs/emergent-functional-regionalization.md
--train-extra=../NERVA/docs/weight-accumulation.md
--train-extra=../NERVA/docs/intrinsic-motivation.md
--train-extra=../NERVA/docs/local-growth-selection.md
--train-extra=../NERVA/docs/dynamics-audit.md
```

Die freie Generierung verwendet die neun Testprompts und das
Temperatur-Sampling aus der getrennten Decoderwahl. Kein Prompt
kommt exakt in den sieben zusätzlichen normalisierten Dokumenten
vor. Als Wortschatz für beide Bedingungen dienen die fünf
ursprünglichen Trainingsdokumente. So ändert die Erweiterung
weder den Decoder noch den Maßstab für bekannte Wörter.

| Trainingsdokumente | NERVA | Transformer | Bigramm |
| ---: | ---: | ---: | ---: |
| 5 | 2,5904 | 2,6464 | 2,5561 |
| 12 | 2,5323 | 2,6348 | 2,5326 |

Die Tabelle zeigt Mittelwerte in Nats pro Zeichen über drei
Seeds und jeweils 15.015 Testvorhersagen. Der NERVA-Testverlust
sinkt bei allen drei Seeds. Auf dem Validierungspräfix steigt
er von 2,4412 auf 2,4674. Beim größeren Korpus erzielt NERVA
bei einem Seed einen niedrigeren Verlust als das Bigramm,
bei den beiden anderen einen höheren. Der Unterschied im
Mittel beträgt rund 0,0003 Nats pro Zeichen.

| Trainingsdokumente | Verschiedene bekannte Wörter | Wiederholte Vierergruppen |
| ---: | ---: | ---: |
| 5 | 37/244 | 39/1.647 |
| 12 | 46/183 | 109/1.647 |

Beim Sampling steigt der Anteil verschiedener bekannter
Wörter, während sich mehr Zeichenfolgen wiederholen. Auch
die neuen Fortsetzungen enthalten viele Wortfragmente.
Der Versuch vergleicht zwei fachlich eng verwandte Korpora
bei festem Rechenbudget.
[Testverluste je Dokument](text-pilot-expanded-loss.tsv) ·
[Fortsetzungen und Einzelmessungen](text-pilot-expanded-generation.tsv)

## Doppelte Updatezahl auf dem Zwölf-Dokumente-Korpus

Der vorherige Lauf wird mit 2.048 statt 1.024 Updates
pro Seed neu trainiert. Für die Reproduktion dieselben
Trainingsargumente mit der neuen Updatezahl und einem
eigenen Ausgabeverzeichnis verwenden. Bei vier Fenstern
mit je 24 Vorhersagen steigen die Trainingsvorhersagen
pro Modell von 98.304 auf 196.608. NERVA und Transformer
erhalten weiterhin dieselben Batches innerhalb eines Laufs.
Die drei neuen Läufe wurden parallel ausgeführt.

NERVA hat 146.014 Modellkoeffizienten, der Transformer
145.967 Parameter. Die protokollierten Trainings- und
Validierungswerte bis Update 1.024 stimmen je Seed exakt
mit den Ausgangsläufen überein.

Die Auswertung benutzt erneut die vollständigen drei
Testdokumente sowie die neun festen Prompts mit Temperatur
0,8. Der Wortschatz für die Fortsetzungsstatistik stammt
unverändert aus den fünf ursprünglichen Trainingsdokumenten.

| Updates | NERVA-Test | Transformer-Test | Bigramm-Test | NERVA-Validierung |
| ---: | ---: | ---: | ---: | ---: |
| 1.024 | 2,5323 | 2,6348 | 2,5326 | 2,4674 |
| 2.048 | 2,4833 | 2,6022 | 2,5326 | 2,4249 |

Mittelwerte in Nats pro Zeichen über drei Seeds.
Bei 2.048 Updates erreicht NERVA auf dem vollständigen Test
für jeden Seed einen niedrigeren Verlust als beide Referenzen.

| Updates | Verschiedene bekannte Wörter | Wiederholte Vierergruppen |
| ---: | ---: | ---: |
| 1.024 | 46/183 | 109/1.647 |
| 2.048 | 65/272 | 31/1.647 |

Die Stichprobe enthält mehr vollständige Wörter und weniger
wiederholte Vierergruppen. Der Anteil verschiedener bekannter
Wörter sinkt leicht von 25,1 % auf 23,9 %. Die Fortsetzungen
enthalten weiterhin Wortfragmente und Zahlensequenzen.
Die Messung verwendet dieselben englischen Fachdokumente
und einen Sampling-Lauf pro Modell und Prompt.
[Testverluste](text-pilot-update-budget-loss.tsv) ·
[Validierungsverlauf](text-pilot-update-budget-validation.tsv) ·
[Fortsetzungen](text-pilot-update-budget-generation.tsv)

## Subword-Pilot

`train_text` akzeptiert optional `--bpe-merges=N`. Die
Byte-Pair-Regeln werden aus den normalisierten
Trainingsdokumenten gelernt. Paare werden pro Dokument gezählt.
Das feste Zeichenalphabet steht weiterhin als Basis zur
Verfügung, auch für Zeichen, die in einem Trainingsdokument
fehlen. Bei Gleichstand entscheidet die Reihenfolge der
Token-IDs. Zeichenmodelle verwenden weiterhin das bisherige
Archivformat. Subword-Archive speichern einen zusätzlichen
Abschnitt mit den geordneten Merge-Regeln.

Ein Integrationstest mit `--bpe-merges=64 --seed=17 --transformer
--backbone-lr=0.001`, den drei primären Pilotdokumenten und
16 Updates reduzierte das Trainingsdokument von 82.301 Zeichen
auf 51.692 Tokens bei 111 Vokabulareinträgen. Der Pilot
trainierte, exportierte und lud das Modell. Der Präfixverlust
nach dem Laden stimmt exakt mit dem Verlust vor dem Export
überein. Greedy und Sampling erzeugten Fortsetzungen.
Ein älteres Zeichenarchiv aus dem 2.048-Update-Lauf ließ sich
weiterhin auf dem vollständigen Testdokument anwenden.

Subword-Verluste werden in Nats pro **Token** gemessen. Die
Wortteile ändern zugleich Vokabulargröße und Zahl der
Zeichen pro Kontext. Die 16 Updates prüfen die Integration.
Für einen Qualitätsvergleich sind getrennte Trainingsläufe
mit ausgewiesenem Budget und eine Auswertung auf gemeinsamer
Zeichenbasis erforderlich.

### Zeichenmodell und 32 Subword-Regeln bei 2.048 Updates

Der Zwölf-Dokumente-Lauf mit 2.048 Updates wird mit
`--bpe-merges=32` und neuen Ausgabepfaden für die Seeds
17, 37 und 91 wiederholt. Beide Tokenisierungen verwenden
96 vorhergesagte Tokens je Update. Die feste Kontextlänge
beträgt 24 Tokens. Der Subword-Lauf verarbeitet dadurch
mehr Zeichen pro Trainingsfenster. Das Vokabular wächst
von 47 auf 79 Einträge. Die NERVA-Modellkoeffizienten
steigen von 146.014 auf 195.230. Der jeweilige Transformer
hat 145.967 bzw. 195.151 Parameter. Trainingsbudget in
Zeichen und Modellgröße ändern sich damit zusammen mit
der Tokenisierung. Die drei Subword-Läufe liefen parallel.

Für jedes vollständige Testdokument summieren wir die
negativen Log-Wahrscheinlichkeiten der vorhergesagten Tokens
und teilen durch die Zahl der Zeichen in diesen Tokens.
Die Zeichen des ersten Tokens je Dokument werden dabei
ausgelassen. In diesem Versuch besteht das erste Token
in jeder der beiden Segmentierungen aus genau einem Zeichen.
Beide Bedingungen decken damit dieselben 15.015 Testzeichen ab.
Innerhalb eines Dokuments bleibt das
bisherige Zurücksetzen nach jeweils 24 Vorhersagen bestehen.
Der Verlust pro Zeichen gibt die Kosten der deterministisch
segmentierten Folge an. Die getrennten Trainingsläufe ändern
auch die effektive Kontextlänge in Zeichen.

Für die freie Generierung behalten wir die neun Testprompts,
Modellseeds, Temperatur 0,8 und den Wortschatz aus den fünf
ursprünglichen Trainingsdokumenten bei. Wir werten pro
Fortsetzung genau die ersten 64 dekodierten Zeichen aus.
Wiederholungen zählen überlappende Zeichen-Vierergruppen.

| Tokenisierung | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: |
| Zeichen | 2,4833 | 2,6022 | 2,5326 |
| 32 Subword-Regeln | 2,3423 | 2,4178 | 2,2787 |

Die Werte sind Mittelwerte in Nats pro Zeichen über drei
Seeds. Bei der Subword-Segmentierung sinkt der Testverlust
für alle drei Modelltypen. Das Subword-Bigramm erzielt den
niedrigsten Verlust. Die Segmentierung bündelt bereits
häufige Zeichenfolgen in einem Token, sodass auch die
Bigramm-Referenz über einzelne Zeichen hinausblickt.
Die beiden wieder geladenen Zeichenarchive der Seeds 37
und 91 reproduzierten ihre vollständigen Testverluste
auf neun Nachkommastellen.

| Tokenisierung | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: |
| Zeichen | 65/272 | 31/1.647 |
| 32 Subword-Regeln | 46/220 | 86/1.647 |

In den freien Fortsetzungen fällt der Anteil verschiedener
bekannter Wörter von 23,9 % auf 20,9 %. Die Wiederholungen
nehmen zu. Der Verlustgewinn bei vorgegebenem Kontext geht
somit in dieser Stichprobe mit schwächeren Werten auf beiden
Generierungskennzahlen einher. Beide Tokenisierungen
erzeugen weiterhin Wortfragmente.
[Verluste je Dokument](text-pilot-bpe32-loss.tsv) ·
[Fortsetzungen und Zeichenstatistik](text-pilot-bpe32-generation.tsv)

## Lernbare Zustandsfaktoren auf dem Zwölf-Dokumente-Korpus

Die Option `--train-memory` aktiviert einen additiven
Zustandsfaktor je kontinuierlichem Neuron. Alle 3.072
Offsets beginnen bei null. Der gemeinsame Zustandsfaktor
bleibt fest. Der Pilot verwendet die vorhandene
Sequenz-Backpropagation und dieselbe Backbone-Lernrate von
0,001. Der Export enthält die gelernten Offsets.

Für den Vergleich den Zeichenlauf mit zwölf Dokumenten,
1.024 Updates und den Seeds 17, 37 und 91 wiederholen.
Der neue Lauf erhält `--train-memory` und einen eigenen
Ausgabepfad. Trainingsfenster, Graph und Initialisierung
bleiben je Seed gleich. Die 3.072 zusätzlichen Parameter
erhöhen das ausgewiesene NERVA-Budget von 146.014 auf
149.086 Koeffizienten. Die Transformer-Referenz des neuen
Laufs ist daran angepasst und hat 149.039 Parameter.
Verglichen werden die vollständigen Testdokumente und
64 Zeichen Sampling mit Temperatur 0,8 auf den gleichen
neun Testprompts. Die drei neuen Läufe liefen parallel.

| Zustandsfaktor | NERVA-Test | Transformer-Test | Bigramm-Test | NERVA-Validierung |
| --- | ---: | ---: | ---: | ---: |
| Gemeinsam und fest | 2,5323 | 2,6348 | 2,5326 | 2,4674 |
| Individuelle Offsets | 2,5312 | 2,6322 | 2,5326 | 2,4134 |

Die anfänglichen Validierungswerte stimmen pro Seed auf
sechs Nachkommastellen überein. Alle Offsets ändern sich
beim Training. Der größte Absolutwert pro Seed liegt
zwischen 0,00227 und 0,00321. Der Validierungsverlust auf
dem Präfix sinkt bei allen drei Seeds. Auf dem vollständigen
Test verbessern sich die Offsets nur bei Seed 37. Der
mittlere Unterschied von rund 0,0011 Nats pro Zeichen
ist kleiner als die Unterschiede der gepaarten Einzelwerte.

| Zustandsfaktor | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: |
| Gemeinsam und fest | 46/183 | 109/1.647 |
| Individuelle Offsets | 28/181 | 62/1.647 |

Die lernbaren Offsets gehen mit weniger Wiederholungen und
einem geringeren Anteil verschiedener bekannter Wörter einher.
Die Stichprobe zeigt weiterhin Wortfragmente. Der Textpilot
prüfte nach jedem Export die exakte Wiederherstellung des
Präfixverlusts und erzeugte die Testfortsetzungen aus den
geladenen Archiven.
[Testverluste](text-pilot-train-memory-loss.tsv) ·
[Fortsetzungen](text-pilot-train-memory-generation.tsv)

## Mehrskalen-Gedächtnis auf eingefrorenen Textmodellen

`--probe-memory` lädt ein Zeichenmodell aus dem
Zwölf-Dokumente-Lauf mit 2.048 Updates. Der bestehende
deklarative Mehrskalen-Readout ergänzt die Ausgabe mit zwei
festen Retentionswerten (0,25 und 0,75). Der Versuch
verändert keine trainierten Parameter. Der Gedächtnisanteil
wird unter 0,05, 0,15 und 0,35 durch den niedrigsten Verlust
auf dem vollständigen Validierungsdokument gewählt, separat
je Seed. Der Backbone ohne Zusatzgedächtnis wird in beiden
Splits als Kontrolle ausgewertet. Das Testdokument beeinflusst
die Auswahl des Gedächtnisanteils nicht.

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  --probe-memory MODEL ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md ../NERVA/docs/competitive-recovery.md \
  ../NERVA/docs/contact-budget.md
```

Der Aufruf wird mit den Zeichenarchiven der Seeds 17, 37 und
91 wiederholt. Wie in der vollständigen bisherigen
Dokumentauswertung beginnen Backbone und Zusatzgedächtnis
nach höchstens 24 Vorhersagen mit frischem Zustand. Die
Validierung umfasst 24.891 und der Test 15.015 Vorhersagen
je Seed. Verglichen wird der Verlust bei vorgegebenem Kontext.

| Seed | Gewählter Gedächtnisanteil | Backbone-Test | Mehrskalen-Test | Korrekte Vorhersagen Backbone / Mehrskalen |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0,05 | 2,481247 | 2,479811 | 4.303 / 4.324 |
| 37 | 0,15 | 2,483095 | 2,477216 | 4.486 / 4.521 |
| 91 | 0,15 | 2,485685 | 2,480351 | 4.451 / 4.514 |
| Mittel | — | 2,483342 | 2,479126 | — |

Der gewählte positive Anteil senkt den Testverlust bei allen
drei Seeds um im Mittel 0,004216 Nats pro Zeichen. Bei
einem Anteil von 0,35 ist der Validierungsverlust für jeden
Seed höher als ohne Zusatzgedächtnis. Die protokollierten
Backbone-Testverluste stimmen pro Dokument und Seed bis auf
neun Nachkommastellen mit dem früheren Lauf überein. Das
Experiment misst die Ergänzung eingefrorener Modelle unter
vorgegebenem Kontext. Freie Fortsetzungen mit diesem
Readout und gemeinsam trainierte Retentionswerte bleiben
separate Versuche.
[Validierungsgitter und Testdaten](text-pilot-probe-memory.tsv)

### Freies Sampling mit Mehrskalen-Gedächtnis

`compare_decoding` akzeptiert `--memory-mix=WEIGHT` nach dem
Modellpfad und optional `--sample-seed=N`. Der Modus erzeugt
je Prompt zwei Fortsetzungen mit dem deklarativen Ausführungsplan,
einmal nur mit dem Backbone und einmal mit Mehrskalen-Readout.
Jede Fortsetzung startet mit demselben Zufallsseed und
frischem Zustand. Das Sampling verwendet Temperatur 0,8
und die unveränderte gesamte Tokenverteilung bei dieser Temperatur.

Für den Vergleich verwenden wir die neun bisherigen Testprompts,
die drei Zeichenarchive des 2.048-Update-Laufs und je drei
Sampling-Seeds (73, 149 und 223). Die im Validierungsversuch
festgelegten Mischungen betragen 0,05 für Modellseed 17
und 0,15 für 37 und 91. Pro Variante werden 81 Fortsetzungen
mit je 64 Zeichen ausgewertet. Für bekannte Wörter gilt
derselbe Korpuswortschatz wie in den vorigen Pilotversuchen.

```sh
cargo run --release --locked --features checkpoint --example compare_decoding -- \
  MODEL --memory-mix=0.05 --sample-seed=73 PROMPT...
```

Der frühere Testverlust verwendet frischen Zustand nach
höchstens 24 Vorhersagen. Bei freier Generierung läuft
der Zustand durch den Prompt und die gesamte Fortsetzung.

| Readout | Wiederholte Zeichen-Vierergruppen | Verschiedene bekannte Wörter |
| --- | ---: | ---: |
| Backbone | 134/4.941 | 133/807 |
| Mehrskalen | 88/4.941 | 111/783 |

Über die drei Sampling-Seeds sinkt die Zahl wiederholter
Vierergruppen bei jedem Modellseed. Ebenso fällt bei jedem
Modellseed der Anteil verschiedener bekannter Wörter.
Die hier gemessenen Fortsetzungen zeigen weiterhin
Wortfragmente. Der kleine Verlustgewinn bei vorgegebenem
Kontext fällt damit mit einem gemischten Ergebnis bei
freier Generierung zusammen.
Ein vollständiger Wiederholungslauf reproduzierte die Rohdaten bytegenau.
[Prompts, Fortsetzungen und Einzelmessungen](text-pilot-memory-free-sampling.tsv)

## Gemeinsames Nachtraining mit Mehrskalen-Gedächtnis

`train_text --fit-memory` lädt einen Trainingscheckpoint
und exportiert ein deklaratives Modell mit dem nachtrainierten
Readout. Für jeden der drei Zeichen-Checkpoints nach 2.048
Updates trainieren wir zwei Arme über weitere 256 Updates.
Beide erhalten dieselben Fenster aus den zwölf ursprünglichen
Trainingsdokumenten. Der Fenster-Zufallsstrom beginnt für
beide Arme neu bei Seed 73. Beide Arme trainieren Backbone,
Embedding und Vokabularprojektion mit den aus dem Checkpoint
übernommenen Optimizer-Zuständen und Lernraten.

Bei Mischanteil null bleibt die zusätzliche Kontextbahn
wirkungslos. Der Mehrskalen-Arm verwendet die vorher für
eingefrorene Modelle auf der Validierung gewählten Anteile
0,05 (Seed 17) beziehungsweise 0,15 (Seeds 37 und 91).
Seine beiden Retentionsparameter beginnen bei 0,25 und 0,75
und werden mit SGD bei Lernrate 0,1 mittrainiert. Die
Mischanteile bleiben während dieses Vergleichs fest.
Die sechs Arme liefen parallel.

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  --fit-memory CHECKPOINT EXPORT 256 MIX VALIDATION TRAIN... -- TEST...
cargo run --release --locked --features checkpoint --example compare_decoding -- \
  EXPORT --archived-readout --sample-seed=73 PROMPT...
```

Die vollständigen Dokumente und neun Testprompts bleiben wie
im vorherigen Versuch. Test und Validierung verwenden
unabhängige Zustände je Fenster mit höchstens 24 Vorhersagen.
Jeder Export wird erneut geladen und auf identische
Dokumentverluste und identische gespeicherte Retentionen
geprüft. Freie Fortsetzungen verwenden Temperatur 0,8
und die drei Sampling-Seeds 73, 149 und 223.

| Arm | Validierung | Test | Wiederholte Zeichen-Vierergruppen | Verschiedene bekannte Wörter |
| --- | ---: | ---: | ---: | ---: |
| Eingefroren, Backbone | 2,402872 | 2,483342 | 134/4.941 | 133/807 |
| Eingefroren, Mehrskalen | 2,399521 | 2,479126 | 88/4.941 | 111/783 |
| Nachtrainiert, Backbone | 2,395672 | 2,506544 | 193/4.941 | 127/767 |
| Nachtrainiert, Mehrskalen | 2,390867 | 2,500654 | 347/4.941 | 136/793 |

Die Verluste sind Mittelwerte in Nats pro Zeichen über
drei Modellseeds. Nach dem zusätzlichen Training liegt der
Mehrskalen-Arm auf dem Test bei allen drei Seeds unter dem
gleich lange nachtrainierten Backbone. Beide nachtrainierten
Arme verschlechtern sich gegenüber den eingefrorenen
Ausgangsmodellen auf dem Test, obwohl sich die mittleren
Validierungsverluste verbessern. Beim Sampling wiederholt
der nachtrainierte Mehrskalen-Arm mehr Vierergruppen als
der nachtrainierte Backbone. Sein Anteil verschiedener
bekannter Wörter ist geringfügig höher.

Bei Seeds 37 und 91 erreicht die langsamere Retention
exakt 1. Mit frischem Nullzustand und Eingangsgewicht
`1 - retention` bleibt dieser Speicher dann null. Nur
bei Seed 17 bleiben beide Skalen aktiv (0,321 und 0,804).
Das Protokoll zeigt damit auch, wann die konfigurierte
Zahl von Skalen von der Zahl tatsächlich genutzter Skalen
abweicht.
[Verluste und gelernte Retentionen](text-pilot-fit-memory-loss.tsv) ·
[Fortsetzungen](text-pilot-fit-memory-generation.tsv)

### Kleinere Lernrate für die Retentionsparameter

Die drei Mehrskalen-Arme werden aus denselben ursprünglichen
Checkpoints mit `--retention-lr=0.01` wiederholt. Die
Option steht direkt hinter dem Validierungsdokument.
Die bisherige Rate 0,1 bleibt der Standard. Die
Mischanteile, 256 Updates, Trainingsfenster sowie die
Lernraten von Backbone und Readout bleiben unverändert.
Die freien Fortsetzungen werden mit denselben neun Prompts
und Sampling-Seeds verglichen.

Für eine bei null gestartete Skala der Retention `r`
mit Eingabeamplitude höchstens `B` ist die Zustandsamplitude
nach `n` Schritten höchstens `(1 - r^n) B`. Bei konstantem
Eingang am Amplitudenlimit wird diese Schranke erreicht.
Damit lässt sich die maximale Antwort einer Skala innerhalb
des 24-Token-Fensters aus ihrer Retention ableiten. Die
Schranke betrifft die Größe des Zustands. Die Leistung der
Vorhersage wird getrennt gemessen.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/blob/e0aa853/Token/Memory/Diagonal.lean)

| Seed | Langsame Retention bei Rate 0,1 | Langsame Retention bei Rate 0,01 | Test bei Rate 0,1 | Test bei Rate 0,01 |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0,803562 | 0,755672 | 2,498923 | 2,499127 |
| 37 | 1 | 0,775939 | 2,505913 | 2,512755 |
| 91 | 1 | 0,882132 | 2,497126 | 2,573442 |
| Mittel | — | — | 2,500654 | 2,528441 |

Mit Rate 0,01 bleiben alle langsamen Retentionen unter eins.
Für den höchsten beobachteten Wert 0,882132 beträgt der
Antwortfaktor bei konstantem Eingang nach 24 Schritten
rund 0,951. Der Testverlust steigt bei allen drei Seeds.
Auf der Validierung steigt der Mittelwert ebenfalls von
2,390867 auf 2,418691 Nats pro Zeichen.

| Retentionslernrate | Wiederholte Zeichen-Vierergruppen | Verschiedene bekannte Wörter |
| ---: | ---: | ---: |
| 0,1 | 347/4.941 | 136/793 |
| 0,01 | 308/4.941 | 117/754 |

Die niedrigere Rate verringert Wiederholungen im Mittel,
vor allem bei Modellseed 91. Bei Seed 37 nehmen sie zu.
Der Anteil verschiedener bekannter Wörter fällt im Mittel
von 17,2 % auf 15,5 %. Aktive langsame Skalen gehen in
diesem Versuch nicht mit einem niedrigeren Testverlust einher.
[Verluste und gelernte Retentionen](text-pilot-retention-rate-loss.tsv) ·
[Fortsetzungen](text-pilot-retention-rate-generation.tsv)

## Englischer Prosapilot mit getrennten Büchern

Das Trainingskorpus umfasst 861.851 normalisierte Zeichen
aus drei Büchern. Die Validierung verwendet einen Ausschnitt
von 16.000 Zeichen aus einem vierten Buch. Der Test umfasst
zwei Ausschnitte von je 16.000 Zeichen aus zwei weiteren
Büchern. Die Autoren der Validierungs- und Testbücher kommen
im Training nicht vor.

| Split | Project Gutenberg |
| --- | --- |
| Training | [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), [Through the Looking-Glass](https://www.gutenberg.org/ebooks/12), [Adventures of Huckleberry Finn](https://www.gutenberg.org/ebooks/76) |
| Validierung | [Little Women](https://www.gutenberg.org/ebooks/514) |
| Test | [The Wonderful Wizard of Oz](https://www.gutenberg.org/ebooks/55), [Peter Pan](https://www.gutenberg.org/ebooks/16) |

Die Aufbereitung entfernt den Text außerhalb der
Gutenberg-Markierungen, normalisiert auf das Zeichenalphabet
des Piloten und wandelt typografische Apostrophe in ASCII um.
Die Ausschnitte beginnen am nächsten Wort nach dem ersten
Viertel des normalisierten Buchs. Das Korpusmanifest enthält
Offsets und SHA-256-Prüfsummen für Quellen und Ausgaben.
[Manifest](text-pilot-gutenberg-corpus.tsv)

```sh
mkdir -p corpus
for id in 11 12 76 514 55 16; do
  curl -fsSL "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" -o "corpus/pg$id.raw"
done
python3 examples/train_text/prepare_gutenberg.py corpus corpus
for seed in 17 37 91; do
  cargo run --release --locked --features checkpoint --example train_text -- \
    corpus/pg11.txt corpus/pg514.txt corpus/pg55.txt "corpus/char-$seed" 2048 \
    --transformer "--seed=$seed" --backbone-lr=0.001 \
    --train-extra=corpus/pg12.txt --train-extra=corpus/pg76.txt --test-extra=corpus/pg16.txt
done
```

Der Prosapilot verwendet dieselbe Zeichentokenisierung,
Modellgröße und Updatezahl wie der frühere
Zwölf-Dokumente-Lauf. Die drei Prosamodelle wurden parallel
trainiert. Die beiden Prüfausschnitte enden jeweils mit einem
Leerzeichen, das der Rust-Pilot bei der Normalisierung
entfernt. Damit ergeben sich zusammen 31.996 Vorhersagen
je Seed. Die vorhandenen Zeichenarchive
aus dem Fachdokumente-Lauf werden mit `--evaluate` auf
denselben Testausschnitten geprüft.

Für freie Fortsetzungen beginnen fünf 24-Zeichen-Prompts
pro Testausschnitt an Offsets `floor(n * i / 6)` für
`i = 1..5` und Ausschnittlänge `n = 16000`. Die exakten
Prompts wurden in beiden Trainingskorpora und im
Validierungsausschnitt nicht gefunden. Beide NERVA-Gruppen
verwenden Temperatur 0,8 und die Sampling-Seeds 73, 149 und
223. Der Wortschatz für beide Gruppen stammt aus den drei
Prosabüchern des Trainingssplits. Jeder Prompt liefert eine
64-Zeichen-Fortsetzung pro Modell und Sampling-Seed. Das
Beispiel `compare_decoding` mit `--memory-mix=0` und dem
jeweiligen `--sample-seed` stellt für beide Gruppen den
gleichen deklarativen Backbone-Samplingpfad bereit.

| Modell | Nats pro Zeichen auf den Prosaausschnitten |
| --- | ---: |
| NERVA, Fachdokumente | 2,5406 |
| NERVA, Prosa | 2,2451 |
| Transformer, Prosa | 2,3955 |
| Bigramm, Prosa | 2,3283 |

Der NERVA-Prosapilot erreicht bei allen drei Seeds auf
beiden Testausschnitten einen niedrigeren Verlust als beide
Prosareferenzen. Gegenüber dem Fachdokumente-Modell ändern
sich Textsorte und Korpusgröße gemeinsam. Die Ergebnisse
gelten für die ausgewählten Bücher und dieses Updatebudget.

| NERVA-Trainingskorpus | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: |
| Fachdokumente | 220/874 | 171/5.490 |
| Prosa | 361/1.123 | 313/5.490 |

Im Prosapiloten steigt der Anteil verschiedener bekannter
Wörter bei allen drei Modellseeds. Gleichzeitig nehmen
wiederholte Vierergruppen zu. Die Fortsetzungen enthalten
weiterhin Wortfragmente. Die Wortschatzmessung allein
belegt keine zusammenhängenden Absätze.
[Verluste je Buch](text-pilot-gutenberg-loss.tsv) ·
[Prompts und Fortsetzungen](text-pilot-gutenberg-generation.tsv)

### Prosatraining aus dem Checkpoint fortsetzen

Mit `--resume-from=CHECKPOINT` übernimmt `train_text`
den NERVA-Modell- und Optimizer-Zustand. `UPDATES` ist
die absolute Zielzahl. Der Optimizer-Zähler im Archiv
bestimmt, wie viele Fensterziehungen übersprungen werden.
Seed und Backbone-Lernrate stammen aus dem Archiv.
Angegebene Werte müssen mit dem Archiv übereinstimmen.
Für eine exakte Fortsetzung müssen Trainingsdokumente,
Reihenfolge, Kontextlänge und Tokenisierung gegenüber
dem Ausgangslauf gleich bleiben. Der Pilot vergleicht die
Tokenisierung beim Laden. Der Transformer wird bei
`--transformer` vom ursprünglichen Seed bis zur
Zielzahl neu trainiert und bekommt auch die Fenster
vor dem NERVA-Wiederanlauf.

Im Integrationstest auf dem Prosakorpus erzeugten ein
durchgehender Lauf mit 32 Updates und ein nach 16 Updates
fortgesetzter Lauf bytegleiche Trainings- und
Inferenzarchive. Das galt mit und ohne Transformer.
Mit Transformer waren auch Verluste und ausgegebene
Fortsetzungen identisch.

Für die langen Läufe wird die Zielzahl im bisherigen
Prosabefehl von 2.048 auf 4.096 erhöht, ein neues
Ausgabeverzeichnis verwendet und
`--resume-from=corpus/char-SEED/training.nt` ergänzt.
So erhält NERVA je Seed 2.048 weitere Updates.
Der Vergleich verwendet erneut dieselben Testausschnitte,
zehn Prompts und drei Sampling-Seeds.

| Updates | NERVA-Test | Transformer-Test | Bigramm-Test |
| ---: | ---: | ---: | ---: |
| 2.048 | 2,2451 | 2,3955 | 2,3283 |
| 4.096 | 2,1988 | 2,3661 | 2,3283 |

Mittelwerte in Nats pro Zeichen über drei Modellseeds. Der
NERVA-Verlust sinkt bei jedem Seed auf beiden Testausschnitten.
Zu Beginn der Fortsetzung stimmt der Validierungsverlust
bei allen Seeds auf sechs Nachkommastellen mit dem vorherigen
Endstand überein.

| Updates | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| ---: | ---: | ---: |
| 2.048 | 361/1.123 | 313/5.490 |
| 4.096 | 427/1.119 | 187/5.490 |

Beide Generierungskennzahlen verbessern sich in diesem
Versuch bei allen drei Modellseeds. Die Stichprobe enthält
weiterhin Wortfragmente. Die Ergebnisse beziehen sich auf die
ausgewählten Prosatexte, die verwendete Zeichenarchitektur
und die festen Sampling-Einstellungen.
[Verluste je Buch](text-pilot-gutenberg-resume-loss.tsv) ·
[Prompts und Fortsetzungen](text-pilot-gutenberg-resume-generation.tsv)

### 128 Subword-Regeln auf dem Prosakorpus

Der Prosapilot wird mit `--bpe-merges=128` bei 2.048
Updates, gleichem Backbone und denselben drei Seeds
wiederholt. Die Regeln werden ausschließlich aus den
861.851 Zeichen des Trainingssplits gelernt. Das
Vokabular wächst von 47 auf 175 Einträge und das
Trainingskorpus enthält nach der Segmentierung 457.397
Tokens. Bei gleicher Fensterlänge in Tokens sieht das
Subword-Modell damit längere Textabschnitte. Die Zahl der
NERVA-Koeffizienten steigt von 146.014 auf 342.878. Die
jeweils angepassten Transformer haben 145.967 bzw.
342.959 Parameter. Damit bleiben Anzahl der Updates
und Vorhersagen je Update gleich, während Parameterzahl
und die Zahl der Zeichen pro Trainingsfenster variieren.

Der neue Aufruf `--evaluate-characters MODEL TEST...`
gibt den vollständigen Dokumentverlust in Nats pro
Token und pro vorhergesagtem Zeichen aus. Bei der
Umrechnung zählen die Zeichen des ersten Tokens
nicht, da es nur als Eingabe dient. Für beide Tests
und beide Tokenisierungen besteht dieses Token aus
genau einem Zeichen. Die Bedingungen bewerten somit
dieselben 31.996 Zeichen. Die Referenzverluste werden
mit derselben Formel aus den Testprotokollen umgerechnet.

Die freie Generierung verwendet dieselben zehn Prompts
und Sampling-Seeds wie der Zeichentest. Je Fortsetzung
zählen wir die ersten 64 dekodierten Zeichen, mit
Zeichen-Vierergruppen und gemeinsamem Prosa-Wortschatz.

| Tokenisierung | NERVA | Transformer | Bigramm |
| --- | ---: | ---: | ---: |
| Zeichen | 2,2451 | 2,3955 | 2,3283 |
| 128 Subword-Regeln | 2,0502 | 2,1811 | 1,8981 |

Die Verluste sind Nats pro Zeichen im Mittel über drei
Modellseeds. NERVA verbessert sich durch den Wechsel bei
jedem Seed. Die Bigramm-Referenz verbessert sich stärker
und erreicht mit dieser Segmentierung den kleinsten
Verlust. Die erneute Auswertung beider Archive von Seed 17
mit `--evaluate-characters` reproduziert Zeichenanzahl und
umgerechneten Verlust der jeweiligen Trainingsläufe.

| Tokenisierung | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: |
| Zeichen | 361/1.123 | 313/5.490 |
| 128 Subword-Regeln | 680/1.092 | 174/5.490 |

Beide Generierungskennzahlen verbessern sich bei allen
drei Modellseeds. Der Anteil verschiedener bekannter Wörter
steigt von 32,1 % auf 62,3 %. Wortschatztreffer messen
die Form einzelner Wörter. Ob die Fortsetzungen über
längere Abschnitte semantisch zusammenhängen, bleibt offen.
[Verluste je Buch](text-pilot-gutenberg-bpe128-loss.tsv) ·
[Prompts und Fortsetzungen](text-pilot-gutenberg-bpe128-generation.tsv)

### Subwords bei ähnlicher Parameterzahl

Der Subword-Lauf wird mit `--neurons=1306` wiederholt,
um seine Parameterzahl an das Zeichenmodell anzunähern.
Alle übrigen Optionen des Prosaversuchs bleiben gleich,
einschließlich der 128 Merge-Regeln, der 2.048 Updates
und der drei Seeds. Der zusätzliche Lauf verwendet dieselben
Trainingsfenster wie das größere Subword-Modell. Gegenüber
dem Zeichenmodell unterscheiden sich weiterhin die
Graphbreite und die Zeichenmenge je Kontext. Die Zahl
der Kantenkandidaten bei zwei internen Schritten beträgt
62.688 gegenüber 147.456 pro Token.

| Konfiguration | NERVA-Koeffizienten | Transformer-Parameter |
| --- | ---: | ---: |
| Zeichen, 3.072 Neuronen | 146.014 | 145.967 |
| Subwords, 3.072 Neuronen | 342.878 | 342.959 |
| Subwords, 1.306 Neuronen | 145.969 | 146.095 |

Die NERVA-Zählweise entspricht dem Feld
`synapses_embedding_head` des Piloten. Die Differenz
zwischen dem kleineren Subword-Modell und dem Zeichenmodell
beträgt 45 Koeffizienten (0,031 %). Die drei neuen
Läufe wurden parallel ausgeführt. Auswertung und
freie Fortsetzungen verwenden dieselben Bücher, Prompts,
Sampling-Seeds und die gleiche dekodierte Länge wie zuvor.

| Konfiguration | NERVA-Test | Transformer-Test | Bigramm-Test |
| --- | ---: | ---: | ---: |
| Zeichen, 3.072 Neuronen | 2,2451 | 2,3955 | 2,3283 |
| Subwords, 3.072 Neuronen | 2,0502 | 2,1811 | 1,8981 |
| Subwords, 1.306 Neuronen | 2,0049 | 2,0370 | 1,8981 |

Die Verluste sind Nats pro Zeichen über drei Seeds und
31.996 Testzeichen je Seed. Das kleinere Subword-Modell
erzielt bei jedem Seed einen niedrigeren mittleren
Testverlust als das größere Subword-Modell. Dieser
Vergleich gilt für das feste Updatebudget, dieselbe
Lernrate und die angegebenen Graphgrößen. Der Verlust des
geladenen kleineren Exports von Seed 17 stimmt auf
beiden Testausschnitten mit dem Trainingslauf überein.

| Konfiguration | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: |
| Zeichen, 3.072 Neuronen | 361/1.123 | 313/5.490 |
| Subwords, 3.072 Neuronen | 680/1.092 | 174/5.490 |
| Subwords, 1.306 Neuronen | 648/1.085 | 170/5.490 |

Beide Subword-Modelle schneiden bei den
Generierungskennzahlen in allen drei Seeds besser ab als
das Zeichenmodell. Im Mittel erreicht das kleinere
Subword-Modell einen Anteil verschiedener bekannter
Wörter von 59,7 %, gegenüber 62,3 % beim größeren Modell.
Die beiden Subword-Modelle unterscheiden sich bei
Wiederholungen in dieser Stichprobe um vier Vierergruppen.
[Verluste je Buch](text-pilot-gutenberg-matched-loss.tsv) ·
[Prompts und Fortsetzungen](text-pilot-gutenberg-matched-generation.tsv)

### Kleines Subword-Modell nach 4.096 Updates

Der Lauf mit 1.306 Neuronen und 128 Merge-Regeln wird mit
`--resume-from` von 2.048 auf 4.096 Updates fortgesetzt.
Je Seed laden wir das zugehörige Subword-Trainingsarchiv.
Die übrigen Argumente bleiben gleich. Die Transformer-
Referenz wird auf denselben Fenstern bis zur neuen Zielzahl
trainiert. Die drei Fortsetzungen liefen parallel.

Für die Generierungskennzahlen bleiben die zehn bisherigen
Prompts und die drei Sampling-Seeds bestehen. Eine zusätzliche
Trefferprüfung verwendet 24 neue Prompts, zwölf je
Testausschnitt. Ab den Offsets `floor(n * i / 13)` für
`i = 1..12` wird jeweils das nächste Leerzeichen vor einem
alphabetischen Wort gesucht. Die 48 unmittelbar vor diesem
Wort liegenden Zeichen einschließlich des Leerzeichens bilden
den Prompt. Alle 24 Prompts fehlen exakt in Training und
Validierung. Als Treffer zählt das erste erzeugte Wort,
wenn es dem tatsächlichen nächsten Wort entspricht.
Auch passende alternative Fortsetzungen können bei dieser
Kennzahl als Abweichung zählen.

| Updates | NERVA-Test | Transformer-Test | Bigramm-Test |
| ---: | ---: | ---: | ---: |
| 2.048 | 2,0049 | 2,0370 | 1,8981 |
| 4.096 | 1,9799 | 1,9984 | 1,8981 |

Der NERVA-Testverlust sinkt bei allen drei Seeds. Beide
Modelle bleiben auf dem prosaischen Zeichenmaßstab über
dem Subword-Bigramm. Die Validierungspräfixe beim
Wiederanlauf reproduzieren den früheren Endstand.

| Updates | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen | Exakte erste Wörter auf 24 neuen Prompts |
| ---: | ---: | ---: | ---: |
| 2.048 | 648/1.085 | 170/5.490 | 0/216 |
| 4.096 | 660/1.093 | 120/5.490 | 0/216 |

Die Wortschatz- und Wiederholungskennzahlen beziehen sich
auf die zehn bisherigen Prompts je Modell- und Sampling-Seed.
Bei der neuen Trefferprüfung stammen die 216 Fortsetzungen
je Budget aus 24 Prompts, drei Modellseeds und drei
Sampling-Seeds. In dieser Stichprobe traf kein gesampeltes
erstes Wort die Buchvorlage. Die Verbesserung des Testverlusts
und der Wortformstatistik geht damit bisher ohne beobachteten
Gewinn bei exakten freien nächsten Wörtern einher.
[Verluste](text-pilot-gutenberg-matched-resume-loss.tsv) ·
[Fortsetzungen](text-pilot-gutenberg-matched-resume-generation.tsv) ·
[Offsets und Worttreffer](text-pilot-gutenberg-next-word.tsv)

### Wortbewertung an der Subword-Grenze

`--score-suffixes MODEL CASES.tsv` liest pro Zeile einen
normalisierten Prompt, einen Tabulator und einen Suffix.
Der Pilot tokenisiert beide Teile getrennt, spielt den
Prompt in einen frischen Modellzustand ein und bewertet
nur die Suffix-Tokens. Ausgegeben werden Tokenanzahlen,
Suffix-Zeichen und Nats pro Suffix-Zeichen.

Auf den 24 Prompts der nächsten-Wort-Prüfung vergleichen
wir das Buchwort mit genau einer Alternative aus dem
Prosatraining. Die Alternative hat dieselbe Zeichenlänge
und dieselbe Tokenanzahl in beiden geprüften
Leerzeichenvarianten. Unter diesen Kandidaten wird der
mit dem kleinsten Abstand in der Trainingshäufigkeit
gewählt. Gleichstände entscheidet die alphabetische
Reihenfolge. Gezählt werden alphabetische Wörter mit
optionalen inneren Apostrophen. Fünf Buchwörter fehlen im
Trainingswortschatz. Bei fünf der 24 Paare ist die
Trainingshäufigkeit exakt gleich.

| Position des letzten Leerzeichens | Buchwort gewinnt | Verlust Buchwort | Verlust Alternative | Exaktes erstes Wort beim Sampling |
| --- | ---: | ---: | ---: | ---: |
| Im Prompt | 39/72 | 3,1866 | 3,2861 | 0/216 |
| Vor dem Suffixwort | 43/72 | 2,4387 | 2,6206 | 3/216 |

Die Gewinne zählen kleinere Suffixverluste bei den
drei 4.096-Update-Archiven, jeweils über dieselben 24
Buchwörter. Die Verluste mitteln pro Kandidat und
vergleichen innerhalb jeder Zeile gleich lange Suffixe.
Die Nats-pro-Zeichen-Werte zwischen den beiden Zeilen
haben verschiedene Nenner, da im zweiten Fall das
führende Leerzeichen mitbewertet wird. Beim freien
Sampling wird das letzte Leerzeichen aus dem Prompt
entfernt und führender Leerraum in der Fortsetzung bei
der Worterkennung übergangen. Beide Bedingungen verwenden
Temperatur 0,8 und die Sampling-Seeds 73, 149 und 223.
Die drei Treffer liegen auf unterschiedlichen Prompts.
Die Rangprüfung misst eine Wahl zwischen zwei Wörtern.
Die freie Generierung bleibt ein deutlich offenerer Test.
[Bewertete Wortpaare](text-pilot-gutenberg-suffix-probe.tsv) ·
[Sampling mit gekürztem Prompt](text-pilot-gutenberg-next-word-trimmed.tsv)

### Leerzeichen am Promptende beim Sampling erhalten

`sample_space_boundary` erhält ein abschließendes
ASCII-Leerzeichen als Teil des Textprompts. Für den ersten
Sampling-Schritt codiert sie den Prompt ohne dieses Zeichen
und beschränkt die Auswahl auf Tokens, deren dekodierter
Text mit einem Leerzeichen beginnt. Das gezogene Token
wird vollständig an das Modell weitergegeben. In der
zurückgegebenen Fortsetzung wird das erste Leerzeichen
ausgelassen, da es bereits im Prompt steht. Die
Beschränkung gilt nur für den ersten gezogenen Token.
Zeichenmodelle ohne mehrere passende Tokens und Prompts
ohne abschließendes Leerzeichen nutzen den bisherigen
Sampling-Pfad.

```sh
cargo run --release --locked --features checkpoint --example compare_decoding -- \
  MODEL --space-boundary --sample-seed=73 'a normalized prompt '
```

Der Versuch verwendet dieselben 24 Prosaprompts, drei
Modelle nach 4.096 Updates und drei Sampling-Seeds.
Je Bedingung werden die ersten 64 dekodierten Zeichen
nach dem Prompt ausgewertet. Für die Wortstatistik
zählen vollständige alphabetische Wörter mit inneren
Apostrophen und der Wortschatz aus dem Prosatraining.

| Behandlung des letzten Leerzeichens | Exakte erste Wörter | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen |
| --- | ---: | ---: | ---: |
| Regulär als Teil des Prompts | 0/216 | 1.411/2.458 | 257/13.176 |
| Vor dem Sampling entfernt | 3/216 | 1.484/2.573 | 276/13.176 |
| Als Präfix des ersten gezogenen Tokens | 3/216 | 1.377/2.435 | 248/13.176 |

Die Präfixbedingung erreicht drei Treffer auf zwei
verschiedenen Prompts. Beim Kürzen liegen die drei
Treffer auf drei Prompts. Die Präfixbedingung ermöglicht
die Fortsetzung mit unverändertem Texteingang und
zeigt in dieser Stichprobe die wenigsten Wiederholungen.
Die Wortformstatistik und Trefferzahl ergeben keinen
klaren Vorteil gegenüber dem Kürzen.
[Messwerte pro Prompt und Seed](text-pilot-gutenberg-space-continuations.tsv)

### Doppelte Kontextlänge im Subword-Training

Die kompakte Prosa-Konfiguration mit 1.306 Neuronen wird
mit `--train-context=48` erneut aus der gleichen
Initialisierung trainiert. Beide Varianten verwenden 2.048
Updates mit 96 Vorhersagen je Update. Die kürzere Variante
sampelt vier Fenster mit je 24 Vorhersagen, die längere
zwei Fenster mit je 48. Die Fensterziehungen und die Zahl
der Sequenzstarts ändern sich zusammen mit der Kontextlänge.
Alle übrigen Modell- und Korpusparameter bleiben gleich.
Die drei neuen Läufe wurden parallel ausgeführt.

Der Standardtest bewertet beide Varianten mit höchstens
24 Vorhersagen zwischen zwei Zustandsresets. Zusätzlich
werden beide NERVA-Archive unter denselben 48-Token-Fenstern
ausgewertet. Die Transformer-Referenzen in diesem
Versuch wurden bei der Standardtestlänge ausgewertet.

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  --evaluate-characters MODEL --context=48 TEST...
```

Der vollständige Test bewertet bei beiden Fenstergrößen
jede Zielvorhersage nach dem ersten Token genau einmal.
Freie Fortsetzungen verwenden die zehn bisherigen
Prosaprompts und denselben Temperatur-Sampling-Decoder.
Die separate Prüfung des ersten Buchworts nutzt die
24 Prompts mit abschließendem Leerzeichen und den
Präfix-Samplingpfad für beide Trainingsvarianten.

| Trainingsfenster | NERVA-Test bei 24 | NERVA-Test bei 48 | Transformer-Test bei 24 | Bigramm |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 2,0049 | 2,0030 | 2,0370 | 1,8981 |
| 48 | 2,0091 | 2,0077 | 2,0239 | 1,8981 |

Die Verluste sind Nats pro Zeichen über drei Modellseeds
und dieselben 31.996 Zielzeichen je Seed. Die anfänglichen
Validierungsverluste stimmen pro Seed auf sechs
Nachkommastellen überein. Längere Auswertungsfenster senken
den NERVA-Verlust bei allen Seeds in beiden Trainingsarmen
geringfügig. Der Wechsel zu längeren Trainingsfenstern
senkt den NERVA-Testverlust nur bei Seed 37. Im Mittel
liegt der kürzere Trainingsarm bei beiden Testfenstern
vorn.

| Trainingsfenster | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen | Exakte erste Buchwörter |
| ---: | ---: | ---: | ---: |
| 24 | 648/1.085 | 170/5.490 | 1/216 |
| 48 | 670/1.055 | 172/5.490 | 1/216 |

Das Training mit 48 Vorhersagen je Fenster erhöht in
dieser Stichprobe den Anteil verschiedener bekannter
Wörter von 59,7 % auf 63,5 %. Wiederholungen und exakte
erste Worttreffer ändern sich kaum.
[Standardtest](text-pilot-gutenberg-context-loss.tsv) ·
[Test bei 48 Vorhersagen](text-pilot-gutenberg-context-eval48.tsv) ·
[Fortsetzungen](text-pilot-gutenberg-context-generation.tsv) ·
[Erstworttreffer](text-pilot-gutenberg-context-next-word.tsv)

## CPU- und CUDA-Inferenz auf trainierter Prosa

`--profile-cuda` lädt dasselbe trainierte Modell einmal auf
der CPU und einmal mit CUDA-Backend. Der Benchmark bewertet
die ersten 64 Testfenster mit höchstens 24 Vorhersagen je
Fenster. Er verwendet den gepackten NERVA-Ausführungspfad
mit 1, 4, 16 und 64 Fenstern pro Aufruf. Pro Backend und
Packbreite erfolgt ein Aufwärmlauf, anschließend werden fünf
Messläufe mit wechselnder Reihenfolge ausgeführt. Die
Medianzeit umfasst das Erzeugen der Sessions, Ausführung
und Auswertung der Logits. Das Laden des Modells liegt
außerhalb der Zeitmessung.

```sh
cargo run --release --locked --features checkpoint,cuda --example train_text -- \
  --profile-cuda MODEL TEST
```

Der Versuch verwendet die Zeichen- und kompakten
Subword-Archive für Seed 17 nach 4.096 Updates und jeweils
die ersten Fenster des ersten Prosatestbuchs. CPU ist
ein AMD Ryzen 9 7900X, GPU eine NVIDIA GeForce RTX 3060
mit 12 GiB und Treiberversion 620.85.02. Beide Archive
haben rund 146.000 Koeffizienten. Die Tokenisierungen
ergeben unterschiedliche Inhalte bei gleicher Zahl
bewerteter Tokens pro Modell.

Die CPU mit Packbreite eins dient als numerische Referenz
für alle Pfade. Das Programm prüft identische
Vorhersagezahlen und vergleicht den Verlust je Fenster.
Die gemessene Laufzeit betrifft vorgegebenen Kontext und
die Verarbeitung unabhängiger Fenster.

| Archive | Packbreite | CPU Tokens/s | CUDA Tokens/s |
| --- | ---: | ---: | ---: |
| Subword | 1 | 3.198 | 2.921 |
| Subword | 4 | 3.235 | 3.198 |
| Subword | 16 | 3.243 | 3.322 |
| Subword | 64 | 3.221 | 3.312 |
| Zeichen | 1 | 1.473 | 1.426 |
| Zeichen | 4 | 1.451 | 1.480 |
| Zeichen | 16 | 1.470 | 1.506 |
| Zeichen | 64 | 1.434 | 1.456 |

Bei Packbreite 16 liegt der CUDA-Durchsatz in beiden
Archiven rund 2,4 % über der jeweiligen CPU-Messung.
Bei Packbreite eins ist die CPU schneller. Bei allen
Packbreiten stimmen Trefferzahlen überein. Die größte
absolute Verlustabweichung eines Fensters beträgt
0,000000954. Das TSV enthält Minimum und Maximum neben
dem Median der fünf Zeitmessungen. Die Werte stammen aus
seriell ausgeführten Messreihen auf dem genannten Host
mit Rust 1.100.1 und CUDA 13.5.
[Messwerte](text-pilot-gutenberg-cuda.tsv)

### Freie Greedy-Generierung auf CPU und CUDA

`--profile-cuda-generate MODEL TEST` verwendet dieselben
Archive und den Host aus der CUDA-Auswertung. Der
Testausschnitt wird in nicht überlappende 12-Token-Prompts
zerlegt. Für jedes Archiv werden die ersten 16
verschiedenen Prompts mit demselben ersten Token ausgewählt.
Wenn mehrere Anfangstokens diese Bedingung erfüllen,
entscheidet die niedrigste Token-ID. Jeder Aufruf teilt
das erste Token seiner Prompts und erzeugt danach
unabhängige Fortsetzungen mit 32 neuen Tokens je Prompt.

Die Bewertung zählt nur die 512 neu erzeugten Tokens
für den Durchsatz. Die Zeit umfasst auch die Verarbeitung
der Prompts und die Sessions. CPU und CUDA werden bei
Packbreite 1, 4 und 16 nach einem Aufwärmlauf je fünfmal
in wechselnder Reihenfolge gemessen. Die Ausgabe aller
Fortsetzungen wird mit der CPU-Referenz bei Packbreite
eins verglichen. Die Testprompts des Zeichen- und
Subword-Archivs unterscheiden sich durch die Tokenisierung.

```sh
cargo run --release --locked --features checkpoint,cuda --example train_text -- \
  --profile-cuda-generate MODEL TEST
```

| Archiv | Packbreite | CPU Tokens/s | CUDA Tokens/s |
| --- | ---: | ---: | ---: |
| Subword | 1 | 2.323 | 2.125 |
| Subword | 4 | 2.379 | 2.363 |
| Subword | 16 | 2.397 | 2.447 |
| Zeichen | 1 | 1.050 | 1.003 |
| Zeichen | 4 | 1.075 | 1.077 |
| Zeichen | 16 | 1.081 | 1.088 |

Die CPU- und CUDA-Fortsetzungen sind für alle Packbreiten
tokenidentisch. Bei Packbreite 16 liegt der CUDA-Median
rund 2,1 % über der CPU beim Subword-Archiv und 0,7 %
beim Zeichenarchiv. Bei einer Anfrage pro Aufruf ist die
CPU für beide Archive schneller. Die Ausgabe bezieht
sich auf Greedy-Decoding und die gewählten Prosaprompts.
[Messwerte](text-pilot-gutenberg-cuda-generation.tsv)

## INT8-Exporte des kompakten Prosamodells

Die drei kompakten Subword-Archive nach 4.096 Updates
werden in drei Varianten exportiert. `quantize-synapses`
quantisiert die Synapsenmagnituden. `quantize` quantisiert
Embedding und Vokabularprojektion. Die kombinierte
Variante wendet auf den zweiten Export anschließend
`quantize-synapses` an. Trainierte Modelle werden beim
Vergleich nicht weiter optimiert.

```sh
cargo run --release --locked --features checkpoint -- quantize-synapses MODEL SYNAPSE_EXPORT
cargo run --release --locked --features checkpoint -- quantize MODEL HEAD_EXPORT
cargo run --release --locked --features checkpoint -- quantize-synapses HEAD_EXPORT JOINT_EXPORT
cargo run --release --locked --features checkpoint --example train_text -- \
  --evaluate-characters EXPORT TEST...
```

Der Verlust wird auf den beiden vollständigen
Prosaausschnitten verglichen. Für die Textprüfung werden
die ersten 64 dekodierten Zeichen der Greedy-Fortsetzungen
auf zehn festen Prosaprompts für jeden Seed paarweise
mit dem FP32-Archiv verglichen. Die Messung erfasst
exakte Gleichheit und gemeinsame Präfixlänge. Die
Greedy-Laufzeit verwendet die 16 gepaarten
Dokumentprompts des vorigen CUDA-Benchmarks auf Seed 17
und den regulären gepackten Backend-Pfad.

| Archivformat | Dateigröße in Bytes | Ersparnis | Nats pro Zeichen | Exakte 64-Zeichen-Präfixe gegenüber FP32 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 2.537.814 | — | 1,979851 | 30/30 |
| INT8-Synapsen | 2.449.016 | 3,50 % | 1,980634 | 18/30 |
| INT8-Embedding und -Readout | 2.195.877 | 13,47 % | 1,979868 | 28/30 |
| Beide INT8-Wege | 2.107.079 | 16,97 % | 1,980650 | 18/30 |

Die Dateigröße ist je Variante bei allen drei Seeds
gleich. Die Verluste mitteln über drei Seeds und
31.996 Testzeichen pro Seed. Die Dateigrößen schließen
Graphstruktur, Vokabular und übrige Archivdaten ein.
Der Verlust ändert sich in allen Varianten wenig. Die
Greedy-Abweichungen beginnen bei Synapsen-INT8 im Mittel
nach 47,3 gemeinsamen Zeichen, gegenüber 61,4 bei
INT8-Embedding und -Readout. Die Textgleichheit ist ein
Maß für Inferenzreproduktion. Sie bewertet keine
semantische Qualität der Fortsetzung.

| Archivformat | CPU Tokens/s bei Packbreite 16 | CUDA Tokens/s bei Packbreite 16 |
| --- | ---: | ---: |
| FP32 | 2.385 | 2.431 |
| INT8-Synapsen | 1.924 | 1.962 |
| INT8-Embedding und -Readout | 2.343 | 2.387 |
| Beide INT8-Wege | 1.906 | 1.939 |

CPU und CUDA erzeugen in jedem Archivformat identische
Tokenfolgen über die drei geprüften Packbreiten. Bei
Packbreite 16 liegt der Durchsatz des kombinierten
Exports auf beiden Backends etwa 20 % unter dem FP32-Wert.
Der Benchmark bewertet die vorhandene gepackte
Implementierung auf diesem Host.
[Archivgrößen und Verluste](text-pilot-gutenberg-quant-loss.tsv) ·
[Greedy-Reproduktion](text-pilot-gutenberg-quant-greedy.tsv) ·
[CPU- und CUDA-Zeiten](text-pilot-gutenberg-quant-speed.tsv)

### INT8-Archiv mit expandierten Arbeitsgewichten

`load_exported_model_with_expanded_synapses` verwendet beim
Laden die gerundeten Synapsenwerte des INT8-Archivs in einer
FP32-Arbeitstabelle. Dadurch entfällt die Dekodierung der
Magnituden bei jeder Aggregation. Die kompakte
Standardvariante bleibt über `load_exported_model` verfügbar.
Embedding und Readout werden weiterhin entsprechend ihrer
gespeicherten Kodierung geladen.

```sh
cargo run --release --locked --features checkpoint,cuda --example train_text -- \
  --profile-cuda-generate JOINT_EXPORT TEST --expanded-synapses
```

Der gepackte Greedy-Vergleich umfasst alle drei kombinierten
INT8-Archive. Je Archiv verwendet er dieselben 16 Prompts,
32 neuen Tokens je Prompt und Packbreiten 1, 4 und 16 wie
zuvor. Die Modi laufen seriell. Bei Seed 37 wird zuerst die
expandierte Variante ausgeführt, bei den anderen beiden
Seeds zuerst die kompakte. Beide Varianten verwenden die
kompakte CPU-Ausführung mit Packbreite eins als Referenz.
Die Zeitmessung schließt das Laden aus. Die gemeldeten
Speicherwerte betreffen ausschließlich die Amplitudentabelle.

| Packbreite | CPU kompakt | CPU expandiert | CUDA kompakt | CUDA expandiert |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.848 | 2.298 | 1.735 | 2.137 |
| 4 | 1.899 | 2.354 | 1.884 | 2.336 |
| 16 | 1.908 | 2.350 | 1.935 | 2.400 |

Die Werte sind Mittelwerte der Durchsatzmediane über die
drei Modellseeds in Tokens pro Sekunde. Alle
Fortsetzungen stimmen an allen Packbreiten exakt mit
der kompakten Referenz überein. Bei Packbreite 16
steigt der Durchsatz auf der CPU um 23,2 % und
auf CUDA um 24,0 %. Die Amplitudentabelle wächst von
36.568 auf 125.376 Bytes. Das INT8-Archiv auf der
Festplatte bleibt bei 2.107.079 Bytes.
[Durchsatz, Speicher und Tokenabgleich](text-pilot-gutenberg-quant-runtime.tsv)

## Kompaktes Subword-Modell nach 8.192 Updates

Der kompakte Prosapilot wird für die Seeds 17, 37 und 91
aus den 4.096-Update-Checkpoints fortgesetzt. Jede Fortsetzung
verwendet 4.096 weitere Updates mit je 96 Zielvorhersagen und
einem Kontextfenster von 24 Tokens. Die Transformer-Referenz
wird aus ihrer Initialisierung über die ganze Folge von 8.192
Updates auf denselben Fenstern trainiert. Beide Modelle
verwenden dieselben drei Trainingsbücher, das getrennte
Validierungsbuch und die zwei unveränderten Testausschnitte.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
    "$CORPUS/bpe128-matched-8192-$seed" 8192 \
    "--resume-from=$CORPUS/bpe128-matched-4096-$seed/training.nt" \
    --transformer "--seed=$seed" --backbone-lr=0.001 --bpe-merges=128 --neurons=1306 \
    "--train-extra=$CORPUS/pg12.txt" "--train-extra=$CORPUS/pg76.txt" \
    "--test-extra=$CORPUS/pg16.txt" > "$CORPUS/bpe128-matched-8192-$seed.log"
done
python3 docs/benchmarks/tools/prose_update_budget.py \
  "$CORPUS" target/release/examples/compare_decoding docs/benchmarks
```

Der Bericht prüft die Korpusprüfsummen, die Validierung
nach dem Wiederanlauf und die Zahl ausgewerteter
Zielvorhersagen. Der Zeichentest umfasst 31.996 Zielzeichen
je Seed. Die Stichprobe für freie Generierung wiederholt
die zehn bisherigen 24-Zeichen-Prompts mit drei Modellseeds
und drei Sampling-Seeds bei Temperatur 0,8. Die Wortprüfung
verwendet zusätzlich die 24 separaten 48-Zeichen-Prompts
mit abschließendem Leerzeichen. Beide Budgets werden mit
demselben Decoder erneut ausgewertet. Die Laufzeitdaten
enthalten bei NERVA jeweils das fortgesetzte Segment und
beim Transformer den gesamten Lauf bis zum jeweiligen
Updatebudget. Die realen Läufe je Budget liefen parallel.

Die freien Fortsetzungen wurden an bereits verwendeten,
zurückgehaltenen Prompts gemessen. Die Wortformstatistik
erfasst keine Kohärenz. Auch eine plausible Fortsetzung
kann bei der exakten Wortprüfung als Abweichung zählen.
Die Parameterzahl und die Zahl der vorhergesagten
Trainingstokens sind vergleichbar. Die Rechenzeit wurde
gemessen und war keine feste Budgetgrenze.

| Updates | NERVA-Test | Transformer-Test | Bigramm-Test | NERVA-Validierung | Transformer-Validierung |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4.096 | 1,9799 | 1,9984 | 1,8981 | 3,8425 | 3,8006 |
| 8.192 | 1,9589 | 1,9819 | 1,8981 | 3,7977 | 3,8070 |

Der Testverlust ist in Nats pro Zeichen angegeben, der
Validierungsverlust in Nats pro Token. Die Tabelle
mittelt pro Budget über drei Seeds. NERVA verbessert den
Testverlust bei allen drei Seeds. Der Transformer
verbessert seinen Testverlust ebenfalls. Das Bigramm
erreicht weiterhin den niedrigsten Testverlust. Der
niedrigste mittlere NERVA-Validierungswert im neuen
Segment liegt bei 6.656 Updates (3,7245). Dieser
Zwischenstand wurde nur auf der Validierung ausgewertet.

NERVA hat 145.969 Koeffizienten, der Transformer
146.095. Das zusätzliche NERVA-Training von 4.096 bis
8.192 Updates beansprucht im Mittel 198,5 Sekunden
gemessene Trainingszeit. Die komplette
Transformer-Referenz bis 8.192 benötigt 96,3 Sekunden.
Damit gilt der Vergleich bei gleicher Update- und
Vorhersagezahl. Die Modellpfade haben unterschiedliche
Rechenkosten.

| Updates | Verschiedene bekannte Wörter | Wiederholte Zeichen-Vierergruppen | Exakte erste Buchwörter |
| ---: | ---: | ---: | ---: |
| 4.096 | 660/1.093 | 120/5.490 | 0/216 |
| 8.192 | 699/1.072 | 151/5.490 | 0/216 |

Die Fortsetzungen enthalten häufiger verschiedene
bekannte Wortformen und zugleich mehr wiederholte
Zeichenfolgen. Die Stichprobe liefert weiterhin
keinen Nachweis für zuverlässige freie Fortsetzungen.

[Testverluste](text-pilot-gutenberg-8192-loss.tsv) ·
[Validierungsverlauf](text-pilot-gutenberg-8192-trajectory.tsv) ·
[Validierungswerte und Trainingszeiten](text-pilot-gutenberg-8192-validation.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-8192-generation.tsv) ·
[Erstwortprüfung](text-pilot-gutenberg-8192-next-word.tsv) ·
[Prüfsummen der Logs und Modellarchive](text-pilot-gutenberg-8192-artifacts.tsv)

### Kontextkontrolle bei der Erstwortwahl

Die 24 bereits bewerteten Wortpaare werden bei 4.096
und 8.192 Updates erneut bewertet. Beide Kandidaten
eines Paars bleiben gleich. Für jede Stelle verwenden
wir ihren tatsächlichen Prompt und zum Vergleich alle
elf anderen 48-Zeichen-Prompts aus demselben
Buchausschnitt. Die Zahl der Prompt-Tokens kann dabei
variieren. Innerhalb eines Kandidatenpaars erzwingt die
Auswertung dieselbe Zahl von Suffix-Tokens und -Zeichen.
Die Variante mit führendem Leerzeichen bewertet dieses
als Teil des Suffixes.

Die Marge ist der Verlust der Alternative minus der
Verlust des Buchworts in Nats pro Suffix-Zeichen.
Positive Werte begünstigen das Buchwort. Pro Modellseed
und Wortpaar vergleichen wir die tatsächliche Marge mit
dem Mittel der elf neu zugeordneten Kontexte. Die
Kontrollen verwenden dieselben Prompts mehrfach und
sind abhängige Messungen.

| Updates | Leerzeichen | Marge Original | Marge andere Prompts | Differenz | Buchwort gewinnt im Original |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4.096 | Im Prompt | 0,0994 | 0,1255 | −0,0260 | 39/72 |
| 4.096 | Vor dem Suffixwort | 0,1819 | 0,1388 | +0,0430 | 43/72 |
| 8.192 | Im Prompt | −0,0595 | −0,0644 | +0,0049 | 33/72 |
| 8.192 | Vor dem Suffixwort | 0,0784 | 0,0528 | +0,0256 | 42/72 |

Mit führendem Leerzeichen liegt die mittlere Marge im
Originalkontext bei 8.192 Updates in allen drei Seeds
über den anderen Kontexten. Der Abstand bleibt klein.
In 397 von 792 Einzelvergleichen übertrifft die Marge
mit Originalprompt die Marge mit einem anderen Prompt.
Das längere Training verbessert den allgemeinen
Testverlust, während die mittlere Marge bei den
Originalprompts in beiden Leerzeichenvarianten sinkt.
Die beobachtete Paarpräferenz hängt somit auch von der
Wortgrenze und vom jeweiligen Kandidatenpaar ab.

Beim freien Sampling mit erhaltenem Leerzeichen am
Promptende und passendem Präfix des ersten Tokens
treffen beide Budgets **3 von 216** ersten Buchwörtern.
Die reguläre Variante erreichte zuvor an beiden
Budgets **0 von 216**. Die Präfixbehandlung erzielt
einzelne zusätzliche Treffer, und auch mit ihr zeigt
das längere Training hier keinen beobachteten Gewinn.
Die Messung verwendet dieselben Modell- und
Sampling-Seeds wie der vorangehende Vergleich.

```sh
python3 docs/benchmarks/tools/prose_word_context.py "$CORPUS" \
  target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks
```

[Wortpaare und Offsets](text-pilot-gutenberg-word-context-cases.tsv) ·
[Kontextvergleich](text-pilot-gutenberg-word-context.tsv) ·
[Sampling an der Wortgrenze](text-pilot-gutenberg-word-context-sampling.tsv)

## Präfix im Suffixtraining

Aus jedem der drei 8.192-Update-Checkpoints entstehen
zwei Fortsetzungen mit 512 zusätzlichen Updates.
Pro Update ziehen beide Arme dieselben vier Fenster
aus den Trainingsbüchern und bewerten dieselben 96
Zielvorhersagen. Der kalte Arm startet am ersten
bewerteten Übergang. Der warme Arm verarbeitet davor
24 zusätzliche Tokens. Der Verlust beginnt an
derselben Stelle, und BPTT kann im warmen Arm durch
das Präfix zurücklaufen. Beide Arme verwenden die
bestehende Suffix-BPTT-Implementierung, denselben
Optimizer und dieselbe Fensterziehung. Die Zahl der
bewerteten Vorhersagen ist gleich. Die Rechenkosten
für das zusätzliche Präfix unterscheiden sich.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  for arm in warm cold; do
    target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
      "$CORPUS/bpe128-prefix-$arm-$seed" 8704 \
      "--resume-from=$CORPUS/bpe128-matched-8192-$seed/training.nt" \
      "--prefix-ablation=$arm" "--seed=$seed" --backbone-lr=0.001 --bpe-merges=128 --neurons=1306 \
      "--train-extra=$CORPUS/pg12.txt" "--train-extra=$CORPUS/pg76.txt" \
      > "$CORPUS/bpe128-prefix-$arm-$seed.log"
  done
done
python3 docs/benchmarks/tools/prose_prefix_ablation.py "$CORPUS" \
  target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks
```

Der ursprüngliche Checkpoint bleibt als Referenz für
den Effekt weiterer Updates erhalten. Alle drei Arme
werden auf dem vollständigen Validierungsausschnitt und
den beiden vollständigen Testausschnitten bei
Resetabständen von 24 und 48 Vorhersagen gemessen.
Die 24 Erstwortfälle verwenden dieselben Paarungen,
Kontrollkontexte und Sampling-Seeds wie die
vorangehende Wortprobe.

| Training | Validierung bei 24 | Validierung bei 48 | Test bei 24 | Test bei 48 | Zusätzliche Trainingszeit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8.192-Update-Referenz | 2,0582 | 2,0565 | 1,9589 | 1,9570 | — |
| 512 Updates, kalt | 2,0396 | 2,0384 | 1,95408 | 1,95219 | 68,0 s |
| 512 Updates, warm | 2,0389 | 2,0376 | 1,95408 | 1,95213 | 134,5 s |

Die Verluste sind Nats pro Zeichen, gemittelt über
drei Modellseeds. Zeitwerte sind die im parallel
gestarteten CPU-Versuch gemessenen mittleren
Trainingszeiten für das Zusatzsegment. Beide
Fortsetzungen verbessern die mittleren Verluste.
Verglichen mit dem kalten Arm gewinnt der warme Arm
bei beiden Test-Resetabständen nur bei Seed 91.
Der mittlere Abstand bei 48 Vorhersagen beträgt
rund 0,00006 Nats pro Zeichen.

| Training | Buchwort gewinnt bei führendem Leerzeichen | Marge Original minus Kontrollprompts | Exakte erste Buchwörter |
| --- | ---: | ---: | ---: |
| 8.192-Update-Referenz | 42/72 | +0,0256 | 3/216 |
| 512 Updates, kalt | 44/72 | +0,0311 | 2/216 |
| 512 Updates, warm | 46/72 | +0,0248 | 2/216 |

Der warme Arm bevorzugt das Buchwort in zwei
zusätzlichen Paaren. Sein Margengewinn durch den
Originalprompt ist kleiner als im kalten Arm, und
beide erzielen dieselbe Zahl exakter Erstworttreffer.
Die Probe liefert für dieses Präfix und Updatebudget
keinen durchgängigen Qualitätsgewinn bei fast
doppelter Trainingszeit.

[Test- und Validierungsverluste](text-pilot-gutenberg-prefix-loss.tsv) ·
[Wortpaare mit Kontrollkontexten](text-pilot-gutenberg-prefix-word.tsv) ·
[Freies Erstwort-Sampling](text-pilot-gutenberg-prefix-sampling.tsv)

## Mehrskalen-Gedächtnis auf dem Subword-Prosamodell

Aus den drei 8.192-Update-Checkpoints werden je zwei
Modelle mit `--fit-memory` über 256 weitere Updates
trainiert. Beide Arme sehen pro Update dieselben vier
Fenster mit je 24 Vorhersagen. Die Fensterziehung startet
mit Seed 73. Beide Arme übernehmen den Modell- und
Optimizerzustand aus dem Checkpoint. Der Speicherarm
verwendet einen festen Mischanteil von 0,15 und trainiert
die beiden Retentionen ab 0,25 und 0,75 mit SGD bei 0,01.
Der Kontrollarm verwendet Mischanteil null. Der
Mischanteil wurde als Versuchsparameter gesetzt.

Zusätzlich wird der Speicherarm mit denselben trainierten
Backbone-Gewichten und abgeschalteter Speicherbahn
ausgewertet. Dadurch lässt sich der Beitrag der
Speicherbahn zur Vorhersage von der gemeinsamen
Veränderung der Gewichte unterscheiden. Die Auswertung
nutzt die vollständigen Buchausschnitte bei 24 und 48
Vorhersagen je Fenster. Die Wortproben verwenden
dieselben 24 Zielwörter und Kontrollkontexte wie zuvor.
Freie Erstwortproben verwenden auf beiden Archiven
dieselbe Präfixbeschränkung für das führende Leerzeichen.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  for mix in 0 0.15; do
    dest="$CORPUS/bpe128-memory-$mix-$seed"
    target/release/examples/train_text --fit-memory \
      "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 "$mix" \
      "$CORPUS/pg514.txt" --retention-lr=0.01 \
      "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
      "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
  done
done
python3 docs/benchmarks/tools/prose_memory_readout.py "$CORPUS" \
  target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks
```

`--evaluate-characters` und `--score-suffixes` können
mit `--archived-readout` das gespeicherte Readout und mit
`--archived-backbone` nur den Backbone desselben Archivs
prüfen. `compare_decoding --archived-space-boundary`
kombiniert das gespeicherte Readout mit der
Präfixbeschränkung.

| Arm | Validierung bei 24 | Test bei 24 | Test bei 48 | Exakte erste Buchwörter |
| --- | ---: | ---: | ---: | ---: |
| 8.192-Update-Referenz | 2,0582 | 1,9589 | 1,9570 | 3/216 |
| Nachtraining mit Mischanteil null | 2,0748 | 1,9678 | 1,9658 | 3/216 |
| Nachtraining mit Mehrskalen-Gedächtnis | 2,0678 | 1,9618 | 1,9599 | 3/216 |
| Derselbe Speicherarm mit abgeschalteter Speicherbahn | 2,1147 | 2,0030 | 2,0012 | — |

Die Verluste sind Nats pro Zeichen im Mittel über
drei Modellseeds. Bei beiden Resetabständen ist der
Testverlust mit Speicher geringer als im Vergleichsarm
mit Mischanteil null, und zwar bei allen drei Seeds.
Bei beiden Nachtrainingsarmen steigen Validierungs-
und Testverlust im Mittel gegenüber der
8.192-Update-Referenz. Das Abschalten des Readouts
im trainierten Speicherarm erhöht bei 24
Vorhersagen den mittleren Testverlust von 1,9618
auf 2,0030. Der trainierte Backbone nutzt also
die Speicherbahn in diesem Versuch. Die beiden
Retentionen liegen nach dem Training je Seed
bei rund 0,305–0,307 und 0,804–0,806.

Bei führendem Leerzeichen gewinnen beide
nachtrainierten aktiven Readouts 40 von 72
Buchwortpaaren. Der mittlere Margengewinn des
Originalprompts gegenüber den Kontrollprompts
liegt mit Speicher bei 0,0686 Nats pro
Suffix-Zeichen und im Ansatz mit Mischanteil null
bei 0,0796. Bei freiem Erstwort-Sampling
erreichen beide Nachtrainingsarme und die
ursprüngliche Referenz je drei Treffer.

[Testverluste und Retentionen](text-pilot-gutenberg-memory-loss.tsv) ·
[Wortpaare und Kontrollkontexte](text-pilot-gutenberg-memory-word.tsv) ·
[Erstwort-Sampling](text-pilot-gutenberg-memory-sampling.tsv)

### Freie Fortsetzungen bis 256 Zeichen

Der Vergleich verwendet die drei 8.192-Update-Archive
und die sechs daraus entstandenen Nachtrainingsarchive.
Beim Speicherarm wählen wir zusätzlich den Backbone
desselben Archivs. Pro Arm werden 20 Prompts über drei
Modell- und drei Sampling-Seeds bei Temperatur 0,8
fortgesetzt. Zehn 24-Zeichen-Prompts stammen aus der
bisherigen Probe. Weitere zehn stammen aus zuvor
unbenutzten Offsets derselben zwei zurückgehaltenen
Testausschnitte. Der Bericht hält die ersten 64 und 256
Zeichen derselben Fortsetzung fest. Die 90 bisherigen
64-Zeichen-Referenzen reproduzieren ihre Textausgabe
exakt.

```sh
cargo build --release --locked --features checkpoint --example compare_decoding
python3 docs/benchmarks/tools/prose_long_generation.py "$CORPUS" \
  target/release/examples/compare_decoding docs/benchmarks
```

Der Decoder erlaubt für deklarative Sampling-Modi
`--characters=N` nach dem Sampling-Seed. Die
Option `--archived-backbone` nutzt die Gewichte eines
deklarativen Archivs mit dem Backbone-Readout.
Jede Anfrage baut ihren eigenen Zustand aus dem
Prompt auf.

| Arm | Wiederholte Vierergruppen bei 64 Zeichen | Wiederholte Vierergruppen bei 256 Zeichen | Verschiedene bekannte Wortformen bei 256 Zeichen |
| --- | ---: | ---: | ---: |
| 8.192-Update-Referenz | 293/10.980 | 4.718/45.540 | 4.923/9.323 |
| Nachtraining mit Mischanteil null | 337/10.980 | 4.907/45.540 | 4.767/9.163 |
| Nachtraining mit Mehrskalen-Gedächtnis | 292/10.980 | 4.925/45.540 | 4.843/9.307 |
| Derselbe Speicherarm mit abgeschalteter Speicherbahn | 294/10.980 | 5.684/45.540 | 5.041/9.351 |

Wortformen werden innerhalb jeder Fortsetzung gezählt
und anschließend summiert. Der Nenner umfasst
vollständige alphabetische Wörter. Als bekannt gelten
Wortformen aus den drei Trainingsbüchern.
Im längeren Text reduziert die Speicherbahn die
Zahl wiederholter Vierergruppen gegenüber denselben
Gewichten ohne Readout. Der Kontrollarm mit
Mischanteil null erreicht eine ähnliche Gesamtzahl
wie der Speicherarm. Die Reihenfolge zwischen
diesen beiden Armen wechselt zwischen den zwei
Promptgruppen.

Eine Vierergruppe erscheint bei 256 Zeichen mindestens
achtmal in 15 von 180 Speicher-Fortsetzungen.
In der Nullmix-Kontrolle trifft das auf keine
Fortsetzung zu. Die ursprüngliche Referenz erreicht
6 von 180 und der Speicherarm mit abgeschalteter
Speicherbahn 10 von 180. Diese zusätzliche
Beschreibung der stärksten Wiederholung je
Fortsetzung wurde nach Sichtung der Messwerte
gewählt. Die Texte enthalten weiterhin Wortfragmente.
Die Wortform- und Wiederholungszahlen messen
keine inhaltliche Kohärenz.
[Fortsetzungen und Einzelmessungen](text-pilot-gutenberg-long-generation.tsv)

### Wiederholungsstrafe für freie Fortsetzungen

Der deklarative Decoder kann die vorhandene
Wiederholungsstrafe mit `--repetition-penalty=FACTOR`
verwenden. Bei einem Faktor über 1 berücksichtigt
sie die letzten 24 Tokens einschließlich des
bereits gesehenen Prompts. Temperatur 0,8 und der
volle Kandidatenraum bleiben im Vergleich gleich.
Die Modelle bleiben unverändert.

Wir wählen einen gemeinsamen Faktor aus 1, 1,2 und
1,4 anhand von zehn 24-Zeichen-Prompts aus dem
Validierungsbuch. Die Auswahl verwendet ausschließlich
das trainierte Speichermodell. Ein Faktor ist
zulässig, wenn er mindestens 95 % der Anzahl
vollständiger Wörter der unbestraften Variante
erhält und deren Anteil bekannter Wörter um
höchstens einen Prozentpunkt unterschreitet. Unter
den zulässigen Faktoren gewinnt der mit den wenigsten
Fortsetzungen mit mindestens acht Vorkommen
derselben Zeichen-Vierergruppe. Weitere
Gleichstände entscheidet die Gesamtsumme
wiederholter Vierergruppen, danach der kleinere
Faktor. Anschließend wird die Einstellung auf die
20 Testprompts und auf beide nachtrainierten
Arme angewendet. Je Prompt und Arm laufen alle
drei Modell- und Sampling-Seeds bis 256 Zeichen.

```sh
cargo build --release --locked --features checkpoint --example compare_decoding
python3 docs/benchmarks/tools/prose_repetition_control.py "$CORPUS" \
  target/release/examples/compare_decoding docs/benchmarks
```

| Faktor | Validierung, wiederholte Vierergruppen | Validierung, starke Wiederholungen | Bekannte vollständige Wörter |
| ---: | ---: | ---: | ---: |
| 1,0 | 2.474/22.770 | 4/90 | 3.224/4.648 |
| 1,2 | 2.156/22.770 | 1/90 | 3.298/4.648 |
| 1,4 | 2.034/22.770 | 0/90 | 3.295/4.648 |

Alle drei Faktoren erfüllen die Wortform-Grenzen.
Die Validierung wählt Faktor 1,4. Auf den
Testprompts sinkt die Summe wiederholter
Vierergruppen in beiden Armen bei jedem der
drei Modellseeds. Beim Speichermodell gehen
vor allem die starken Wiederholungen der
Seeds 37 und 91 zurück.

| Nachtrainierter Arm | Faktor | Test, wiederholte Vierergruppen | Test, starke Wiederholungen | Verschiedene bekannte Wortformen |
| --- | ---: | ---: | ---: | ---: |
| Mischanteil null | 1,0 | 4.907/45.540 | 0/180 | 4.767/9.163 |
| Mischanteil null | 1,4 | 4.045/45.540 | 1/180 | 5.055/9.305 |
| Mehrskalen-Gedächtnis | 1,0 | 4.925/45.540 | 15/180 | 4.843/9.307 |
| Mehrskalen-Gedächtnis | 1,4 | 4.171/45.540 | 2/180 | 5.091/9.348 |

Bei Mischanteil null sinkt die Gesamtsumme
wiederholter Vierergruppen, obwohl eine vorher
nicht beobachtete starke Wiederholung auftritt.
Beim Speichermodell sinken beide Größen. Die
Wortformstatistik gewinnt in beiden Armen.

Die getrennte Erstwortprobe verwendet dieselben
24 Prompts mit abschließendem Leerzeichen wie
zuvor. Mit Faktor 1,4 ergibt sie 5/216
exakte Buchwörter im Nullmix-Arm und 4/216
im Speicherarm, gegenüber jeweils 3/216
ohne Strafe. Diese Stichprobe erlaubt keine
verlässliche Aussage über Wortwahl oder Kohärenz.
[Prosa-Fortsetzungen](text-pilot-gutenberg-repetition-control.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-repetition-first-word.tsv)

### Gleiche Wortgrenze, vertauschter Prosakontext

Die neue Probe bewertet echte Fortsetzungen unter
ihrem Originalprompt und unter einem anderen Prompt
aus demselben Testausschnitt. Jedes Dokument wird
als Ganzes in BPE-Tokens zerlegt. Es entstehen
überlappungsfreie Blöcke von 96 Tokens. In jedem
Block kommen Schnittstellen infrage, die mindestens
48 Prompt-Tokens und 16 Zieltokens im Block lassen.
Zwei Blöcke werden gepaart, wenn ihre Prompts mit
denselben letzten zwei Token-IDs enden. Der
Algorithmus durchsucht Blöcke und Schnittstellen
in Dokumentreihenfolge und nutzt jeden gepaarten
Block einmal. Die Zuordnung verwendet nur die
Promptgrenze, ohne Bewertung der Zieltokens.

Der Austausch erfolgt in beiden Richtungen. Die
eigentliche Zielpassage und die zwei unmittelbar
vorausgehenden Tokens bleiben jeweils gleich.
Eine Bigramm-Referenz hat daher in beiden Varianten
dieselben Übergänge und exakt dieselbe Punktzahl.
Die Probe bewertet zuerst vier und dann 16
vorgegebene Zieltokens mit 24 oder 48 Prompt-Tokens.
Ein positiver Abstand zwischen Verlust mit
vertauschtem und Verlust mit ursprünglichem Prompt
bedeutet, dass früherer Kontext die Zielpassage
begünstigt. Die Probe erfasst dabei gemeinsam
thematische, lexikalische und syntaktische Hinweise.

```sh
cargo build --release --locked --features checkpoint --example train_text
python3 docs/benchmarks/tools/prose_context_swaps.py "$CORPUS" \
  target/release/examples/train_text docs/benchmarks
```

Die beiden Testausschnitte ergeben je 43 Paare.
Mit beiden Tauschrichtungen und drei Modellseeds
liegen pro Arm und Fensterkombination 516
Messungen vor. Dieselben Passagen wiederholen sich
über Seeds und Bedingungen. Die Messungen
bilden keine 516 unabhängigen Textstellen.

| Arm | Marge bei 48 Prompt- und 4 Zieltokens | Marge bei 48 Prompt- und 16 Zieltokens | Original günstiger bei 16 Zieltokens |
| --- | ---: | ---: | ---: |
| 8.192-Update-Referenz | +0,000532 | +0,000133 | 255/516 |
| Nachtraining mit Mischanteil null | +0,002246 | +0,000562 | 254/516 |
| Nachtraining mit Mehrskalen-Gedächtnis | +0,002161 | +0,000830 | 260/516 |
| Derselbe Speicherarm mit abgeschalteter Speicherbahn | +0,002188 | +0,000547 | 254/516 |

Die Marge ist der Verlust mit vertauschtem minus
ursprünglichem Prompt in Nats pro Zieltoken.
Bei allen drei Armen ohne aktive Speicherbahn sind
die gemeldeten Verluste mit 24 und 48 Prompt-Tokens
gleich. Beim Speicherarm ändert sich die Marge
für 16 Zieltokens pro Fall im Mittel um absolut
0,000030 Nats. Alle drei Seeds des Speicherarms
haben bei 16 Zieltokens eine positive mittlere
Marge. Aus der Differenz der kumulierten Verluste
für 16 und vier Zieltokens ergibt sich für die
letzten zwölf Zieltokens eine mittlere Marge von
0,000386 im Speicherarm und Werte nahe null bei
den anderen Armen. Der Speicher erhält in dieser
Probe einen kleinen Vorteil des Originalprompts
über die ersten vier Vorhersagen hinaus.

Die Marge bleibt nahe null. Der Versuchsaufbau
erzwingt die tatsächliche Buchfortsetzung und
prüft keine frei erzeugten plausiblen Alternativen.
[Bewertete Kontextpaare und Verluste](text-pilot-gutenberg-context-swaps.tsv)

### Langsamere Retention als Startwert

Der Speicherversuch wird aus denselben drei
8.192-Update-Checkpoints mit 256 Updates wiederholt.
Die langsame Skala startet bei 0,95 statt 0,75.
Der schnelle Startwert 0,25, der Mischanteil 0,15,
die Retentions-Lernrate 0,01 und der Fensterstrom
mit Seed 73 sind identisch. Der bestehende
Standardwert des Werkzeugs bleibt 0,75.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  dest="$CORPUS/bpe128-memory-slow95-$seed"
  target/release/examples/train_text --fit-memory \
    "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 0.15 \
    "$CORPUS/pg514.txt" --retention-lr=0.01 --slow-retention=0.95 \
    "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
    "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
done
python3 docs/benchmarks/tools/prose_slow_retention.py "$CORPUS" \
  target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks
```

Der Bericht prüft dieselben Testfenster und Kontextpaare
wie die früheren Läufe. Für die freien Fortsetzungen
werden die bekannten 20 Testprompts und 256 Zeichen
verwendet. Der Faktor 1,4 stammt unverändert aus
der vorangehenden Validierung am Speicherarm mit
langsamer Startretention 0,75. Zusätzlich wird
die getrennte 24-Prompt-Erstwortprobe wiederholt.

| Modellseed | Langsame Retention am Ende, Start 0,75 | Langsame Retention am Ende, Start 0,95 | Höchstens erreichbarer Anteil der Eingabeamplitude nach 48 Schritten, Start 0,95 |
| ---: | ---: | ---: | ---: |
| 17 | 0,805806 | 0,999760 | 1,14 % |
| 37 | 0,805214 | 1,000000 | 0,00 % |
| 91 | 0,803930 | 0,999436 | 2,67 % |

Die Schranke ist `1 - r^48` für einen frischen
Nullzustand bei begrenzter Eingabeamplitude.
Bei exakt 1 bleibt die Skala vom Nullzustand aus
inaktiv. Der hohe Startwert führt damit nach
diesem Training vor allem zu einer geringeren
Aufnahme neuer Signale in die langsame Skala.
[Lean-Beweis der Amplitudenschranke](https://github.com/SirGator/NERVA_Math/blob/e0aa853/Token/Memory/Diagonal.lean)

| Langsamer Startwert | Validierung bei 24 | Test bei 24 | Test bei 48 | Kontextmarge bei 48 Prompt- und 16 Zieltokens |
| ---: | ---: | ---: | ---: | ---: |
| 0,75 | 2,0678 | 1,96184 | 1,95993 | +0,000830 |
| 0,95 | 2,0641 | 1,95897 | 1,95695 | +0,000566 |

Dokumentverluste sind Nats pro Zeichen,
Kontextmargen Nats pro Zieltoken. Der mittlere Testverlust sinkt bei beiden Fensterlängen leicht.
Am kürzeren Testfenster verbessert sich der
Verlust in zwei Seeds und steigt in Seed 37
geringfügig. Die Kontextmarge fällt hingegen
bei allen drei Seeds. Für die Zieltokens 5 bis
16 sinkt sie aus den kumulierten Verlusten von
0,000386 auf rund 0,000003. Der langsame
Startwert führt damit in diesem Versuch
nicht zu einem stärker nutzbaren Kontext.

| Langsamer Startwert | Faktor | Wiederholte Vierergruppen | Starke Wiederholungen | Exakte erste Buchwörter |
| ---: | ---: | ---: | ---: | ---: |
| 0,75 | 1,0 | 4.925/45.540 | 15/180 | 3/216 |
| 0,95 | 1,0 | 4.963/45.540 | 13/180 | 3/216 |
| 0,75 | 1,4 | 4.171/45.540 | 2/180 | 4/216 |
| 0,95 | 1,4 | 4.362/45.540 | 2/180 | 6/216 |

Die Unterschiede der wenigen Erstworttreffer
belegen keine verlässliche Verbesserung der
freien Generierung. Bei derselben
Wiederholungsstrafe treten in beiden Varianten
gleich viele starke Wiederholungen auf.

[Verluste und Retentionen](text-pilot-gutenberg-slow-retention-loss.tsv) ·
[Kontexttausch](text-pilot-gutenberg-slow-retention-context.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-slow-retention-generation.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-slow-retention-first-word.tsv)

### Obergrenze für die langsame Retention

Der Lauf mit langsamer Startretention 0,95 wird
mit einer Obergrenze von 0,97 wiederholt. Nach
jedem SGD-Update projiziert der Pilot nur die
langsame Retention auf den erlaubten Bereich.
Die schnelle Skala, die übrigen trainierbaren
Parameter und die Trainingsfenster verwenden
denselben Pfad wie zuvor. Der Export enthält
den projizierten Endzustand. Die Option
`--max-slow-retention` ist standardmäßig 1,0.

Bei 0,97 beträgt das Eingangsgewicht der Skala
0,03 statt nahezu null. Für eine konstante
Eingabe erreicht der aus Null gestartete Zustand
nach 48 Schritten etwa 76,8 % dieser Eingabe.
Bei veränderlicher Eingabe ist das eine
Amplitudenschranke und keine Mindestantwort.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  dest="$CORPUS/bpe128-memory-cap97-$seed"
  target/release/examples/train_text --fit-memory \
    "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 0.15 \
    "$CORPUS/pg514.txt" --retention-lr=0.01 --slow-retention=0.95 --max-slow-retention=0.97 \
    "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
    "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
done
python3 docs/benchmarks/tools/prose_slow_retention.py "$CORPUS" \
  target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks --arm cap97
```

Die langsame Retention endet bei 0,97 für die Seeds
17 und 37 und bei 0,969786 für Seed 91. Die
Obergrenze verhindert damit die zuvor beobachtete
Sättigung nahe 1.

| Start / Obergrenze | Test bei 24 | Test bei 48 | Kontextmarge bei 48 Prompt- und 16 Zieltokens | Marge für Zieltokens 5 bis 16 |
| --- | ---: | ---: | ---: | ---: |
| 0,75 / 1,00 | 1,96184 | 1,95993 | +0,000830 | +0,000386 |
| 0,95 / 1,00 | 1,95897 | 1,95695 | +0,000566 | +0,000003 |
| 0,95 / 0,97 | 1,96040 | 1,95865 | +0,000782 | +0,000210 |

Die Testverluste sind Nats pro Zeichen,
Kontextmargen Nats pro Zieltoken. Gegenüber
dem unbeschränkten Lauf mit Start 0,95 steigt
die Kontextmarge in allen drei Seeds. Der
ursprüngliche Startwert 0,75 erzielt weiterhin
die größere Marge für die letzten zwölf
Vorhersagen. Der Testverlust mit Obergrenze
liegt zwischen den beiden Referenzen.

| Obergrenze bei Start 0,95 | Faktor | Wiederholte Vierergruppen | Starke Wiederholungen | Exakte erste Buchwörter |
| ---: | ---: | ---: | ---: | ---: |
| 1,00 | 1,0 | 4.963/45.540 | 13/180 | 3/216 |
| 0,97 | 1,0 | 5.026/45.540 | 11/180 | 3/216 |
| 1,00 | 1,4 | 4.362/45.540 | 2/180 | 6/216 |
| 0,97 | 1,4 | 4.228/45.540 | 2/180 | 6/216 |

Die Anzahl exakter Erstworttreffer bleibt bei
beiden Decodereinstellungen gleich. Der
Kontexttausch zeigt einen messbaren Unterschied
in vorgegebenen Fortsetzungen. Die freie
Generierung liefert gemischte Wiederholungswerte.

[Testverluste und Retentionen](text-pilot-gutenberg-capped-retention-loss.tsv) ·
[Kontexttausch](text-pilot-gutenberg-capped-retention-context.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-capped-retention-generation.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-capped-retention-first-word.tsv)

## Kausale Attention auf dem Subword-Prosamodell

Aus den drei 8.192-Update-Checkpoints werden je zwei
Modelle über 256 Updates nachtrainiert. Der Pilot
`--fit-attention` verwendet dieselben vier Fenster
mit je 24 Vorhersagen pro Update und denselben
Fensterseed 73 wie die Mehrskalen-Versuche. Das
Attention-Fenster umfasst maximal 24 Readout-Zustände
einschließlich der aktuellen Position. Die Probe
verwendet dichte kausale Attention ohne Rotations-
oder gelernte Positionsparameter. Der Mischanteil
beträgt 0,15 im Attention-Arm und 0 im Kontrollarm.
Beide verwenden den vorhandenen Backbone,
dieselbe Vokabularprojektion und den aus dem
Checkpoint geladenen Optimizerzustand. Beim
Mischanteil null entfällt die Attention-Berechnung.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  for mix in 0 0.15; do
    dest="$CORPUS/bpe128-attention-$mix-$seed"
    target/release/examples/train_text --fit-attention \
      "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 "$mix" \
      "$CORPUS/pg514.txt" "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
      "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
  done
done
for arm in attention-zero attention attention-ablated; do
  python3 docs/benchmarks/tools/prose_slow_retention.py "$CORPUS" \
    target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks --arm "$arm"
done
```

Der Pilot lädt jedes exportierte Modell erneut und
prüft die vollständigen Buchverluste auf exakte
Übereinstimmung. Der Vergleich nutzt die bisherigen
Kontexttauschfälle, die 20 freien Prosaprompts und
24 Erstwortfälle. Die Generierung läuft mit beiden
bisherigen Decodereinstellungen bis 256 Zeichen.

| Arm | Validierung bei 48 | Test bei 24 | Test bei 48 | Kontextmarge bei 48 Prompt- und 16 Zieltokens | Marge für Zieltokens 5 bis 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8.192-Update-Referenz | 2,0565 | 1,95891 | 1,95705 | +0,000133 | <0,000001 absolut |
| Nachtraining mit Mischanteil null | 2,0733 | 1,96775 | 1,96579 | +0,000562 | <0,000001 absolut |
| Mehrskalen-Gedächtnis, Startretention 0,75 | 2,0664 | 1,96184 | 1,95993 | +0,000830 | +0,000386 |
| Kausale Attention | 2,0622 | 1,96369 | 1,95752 | +0,001803 | +0,001524 |
| Attention-Archiv ohne seinen Attention-Readout | 2,1384 | 2,02581 | 2,02415 | +0,000577 | <0,000001 absolut |

Die Verluste sind Nats pro Zeichen,
Kontextmargen Nats pro Zieltoken. Die Nullmix-
Kontrolle reproduziert die frühere Nullmix-
Speicherprobe in allen 18 Buchmessungen,
2.064 Kontextmessungen und in beiden freien
Sampling-Proben. Bei 48 Prompt-Tokens ist die
Originalpassage mit Attention in 298/516
Vergleichen günstiger als die vertauschte
Passage, gegenüber 254/516 im Nullmix-Arm.
Der Vorsprung bleibt auch nach den ersten
vier Zieltokens in allen drei Seeds sichtbar.
Das Entfernen des Attention-Readouts aus
denselben Gewichten erhöht den Verlust und
lässt die späte Marge wieder gegen null fallen.
Der mittlere Testverlust bei 48 Token ist nahe
dem ursprünglichen Checkpoint vor Nachtraining.

| Arm | Faktor der Wiederholungsstrafe | Wiederholte Vierergruppen | Starke Wiederholungen | Exakte erste Buchwörter |
| --- | ---: | ---: | ---: | ---: |
| Mischanteil null | 1,0 | 4.907/45.540 | 0/180 | 3/216 |
| Kausale Attention | 1,0 | 4.753/45.540 | 11/180 | 4/216 |
| Mischanteil null | 1,4 | 4.045/45.540 | 1/180 | 5/216 |
| Kausale Attention | 1,4 | 4.124/45.540 | 2/180 | 4/216 |

Starke Wiederholung bedeutet mindestens acht
Vorkommen derselben Zeichen-Vierergruppe
innerhalb einer Fortsetzung. Die größere
Kontextmarge bezieht sich auf vorgegebene
Zieltokens. Die freien Erstworttreffer bleiben
selten und zeigen in dieser Probe keinen
durchgängigen Vorteil.

[Verluste](text-pilot-gutenberg-fitted-attention-loss.tsv) ·
[Kontexttausch](text-pilot-gutenberg-fitted-attention-context.tsv) ·
[Abschaltung des Readouts](text-pilot-gutenberg-attention-ablated-context.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-fitted-attention-generation.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-fitted-attention-first-word.tsv)

## Projiziertes assoziatives Gedächtnis auf Subword-Prosa

Der Pilot `--fit-associative` trainiert das vorhandene
kausale Delta-Gedächtnis zusammen mit dem Backbone.
Ein Blockmittel über jeweils 16 Merkmale reduziert die
Schlüssel und Abfragen von 327 auf 21 Dimensionen.
Die Werte bleiben 327-dimensional. Die Speichermatrix
umfasst damit 6.867 Elemente je laufender Sitzung.
Ihre Größe bleibt über die Sequenz konstant.

Aus denselben drei 8.192-Update-Checkpoints entstehen
je ein Speicherarm mit Mischanteil 0,15 und eine
Nullmix-Kontrolle. Beide durchlaufen 256 Updates mit
denselben vier Trainingsfenstern je Update und
24 Vorhersagen je Fenster. Die Retention des
assoziativen Speichers beginnt bei 0,95 und wird
mit SGD bei Lernrate 0,01 trainiert.
Der Export enthält sowohl das Readout als auch
die Schlüsselprojektion. Zur Kontrolle wird
der gelernte Backbone des Speicherarms zusätzlich
ohne seinen Speicher-Readout bewertet.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  for mix in 0 0.15; do
    dest="$CORPUS/bpe128-associative-$mix-$seed"
    target/release/examples/train_text --fit-associative \
      "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 "$mix" \
      "$CORPUS/pg514.txt" "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
      "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
  done
done
for arm in associative-zero associative associative-ablated; do
  python3 docs/benchmarks/tools/prose_slow_retention.py "$CORPUS" \
    target/release/examples/train_text target/release/examples/compare_decoding docs/benchmarks --arm "$arm"
done
```

Die Auswertung verwendet erneut dieselben Testfenster,
Kontextpaare und freien Prompts. Der Nullmix-Arm
und der assoziative Arm werden mit und ohne die
vorher gewählte Wiederholungsstrafe von 1,4
bewertet. Die Abschaltung des Speicher-Readouts
wird anhand vorgegebener Fortsetzungen geprüft.

| Arm | Test bei 24 | Test bei 48 | Kontextmarge bei 48 Prompt- und 16 Zieltokens | Marge für Zieltokens 5 bis 16 |
| --- | ---: | ---: | ---: | ---: |
| Nachtraining mit Mischanteil null | 1,96775 | 1,96579 | +0,000562 | <0,000001 absolut |
| Projiziertes Delta-Gedächtnis | 1,96124 | 1,95964 | +0,000586 | −0,000119 |
| Dasselbe Delta-Modell mit abgeschalteter Speicherbahn | 1,99473 | 1,99288 | +0,000576 | <0,000001 absolut |
| Kausale Attention | 1,96369 | 1,95752 | +0,001803 | +0,001524 |

Verluste sind Nats pro Zeichen und Kontextmargen Nats
pro Zieltoken. Die Nullmix-Messungen stimmen mit der
früheren Attention-Kontrolle überein. Das
Delta-Gedächtnis verbessert den Testverlust
gegenüber dieser Kontrolle bei beiden Fenstergrößen
in allen drei Seeds. Gegenüber seinem eigenen
Backbone mit ausgeschaltetem Speicher sinkt der
mittlere Testverlust bei 48 Vorhersagen um rund
0,0332 Nats pro Zeichen. Der Speicher trägt somit
zur Vorhersage bei. Die Retention endet zwischen
0,9109 und 0,9146.

Im Kontexttausch bevorzugt das Delta-Gedächtnis den
Originalprompt bei 48 Prompt- und 16 Zieltokens in
256 von 516 Fällen. Die späte Marge fällt bei zwei
Seeds leicht negativ aus. Die dichte Attention
erhält unter diesen Versuchsbedingungen mehr
Information aus dem Originalprompt für spätere
Vorhersagen.

| Arm | Faktor der Wiederholungsstrafe | Wiederholte Vierergruppen | Starke Wiederholungen | Exakte erste Buchwörter |
| --- | ---: | ---: | ---: | ---: |
| Mischanteil null | 1,0 | 4.907/45.540 | 0/180 | 3/216 |
| Delta-Gedächtnis | 1,0 | 4.944/45.540 | 6/180 | 3/216 |
| Mischanteil null | 1,4 | 4.045/45.540 | 1/180 | 5/216 |
| Delta-Gedächtnis | 1,4 | 4.138/45.540 | 0/180 | 6/216 |

Bei derselben Wiederholungsstrafe enthält die
Stichprobe des Delta-Gedächtnisses weniger starke
Wiederholungen, aber mehr wiederholte Vierergruppen
insgesamt. Die kleine Zahl exakter Erstworttreffer
liefert keinen belastbaren Nachweis eines Vorteils
bei der freien Generierung.

[Verluste und Retention](text-pilot-gutenberg-fitted-associative-loss.tsv) ·
[Kontexttausch](text-pilot-gutenberg-fitted-associative-context.tsv) ·
[Abschaltung des Speichers](text-pilot-gutenberg-associative-ablated-context.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-fitted-associative-generation.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-fitted-associative-first-word.tsv)

### Seltenerer Zustandsreset bei der Prosa-Auswertung

Die bereits trainierten Archive der drei Seeds 17, 37 und 91
werden mit 24, 48, 96 und 192 Vorhersagen je Fenster ausgewertet.
Jedes Fenster startet mit zurückgesetztem Modellzustand und einem
Eingabetoken. Alle Vorhersageziele der Validierungs- und Testbücher
nach dem jeweils ersten Token werden bei jeder Einstellung genau
einmal bewertet. Das Attention-Fenster des Archivs bleibt auf 24
Readout-Zustände begrenzt. Ein größerer Reset-Abstand gibt auch
dem rekurrenten Backbone längere zusammenhängende Eingaben.

```sh
cargo build --release --locked --features checkpoint --example train_text
python3 docs/benchmarks/tools/prose_context_length.py \
  "$CORPUS" target/release/examples/train_text docs/benchmarks
```

Das Skript prüft die Prüfsummen des Prosakorpus, die Zielzahlen
aller Einstellungen und die publizierten Verluste für 24 und 48
Vorhersagen. Die Werte werden pro Buch und Seed ausgewiesen.

| Readout | Test 24 | Test 48 | Test 96 | Test 192 | Validierung 24 | Validierung 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mischanteil null | 1,967752 | 1,965789 | 1,964792 | 1,964531 | 2,074836 | 2,071186 |
| Kausale Attention | 1,963694 | 1,957518 | 1,954415 | 1,953190 | 2,068598 | 2,056426 |
| Projiziertes Delta-Gedächtnis | 1,961238 | 1,959639 | 1,958920 | 1,958788 | 2,066182 | 2,063548 |
| Mehrskalen-Gedächtnis | 1,961838 | 1,959927 | 1,959029 | 1,958816 | 2,067833 | 2,064383 |

Die Verluste sind Nats pro Zeichen, gemittelt über Seeds und
innerhalb jeder Aufteilung über die Bücher. Kausale Attention
gewinnt auf den Testbüchern von 24 auf 192 Vorhersagen 0,01050
Nats pro Zeichen. Bei der Nullmix-Kontrolle sind es 0,00322,
beim Delta-Gedächtnis 0,00245. Attention gewinnt durch den
größeren Reset-Abstand in allen drei Seeds auf beiden Testbüchern
mehr als das Delta-Gedächtnis. Das Ranking der Archive hängt
trotzdem vom Seed ab. Bei 192 Vorhersagen hat das Delta-Gedächtnis
für Seed 17 auf beiden Testbüchern den niedrigeren Verlust.
Attention liegt bei den Seeds 37 und 91 auf beiden Büchern vorn.

Der Versuch misst die Empfindlichkeit gegenüber dem Reset-Abstand
im gesamten Modell. Der Zugewinn bei Attention kann auch aus
länger kontextualisierten Backbone-Zuständen innerhalb ihres
24er-Fensters stammen. Die Daten messen weder den kausalen
Einfluss einzelner weiter zurückliegender Tokens noch die Qualität
freier Fortsetzungen bei längeren Prompts.

[Einzelmessungen](text-pilot-gutenberg-context-length.tsv)

### Freie Fortsetzungen mit längerem Buchprompt

Die 24 vorhandenen Erstwortpositionen aus zwei Testbüchern
werden jeweils mit den unmittelbar vorangehenden 48 und 192
Zeichen abgefragt. Beide Prompt-Varianten haben dasselbe
48-Zeichen-Ende einschließlich des Leerzeichens an der
Wortgrenze. Das Skript überprüft die Korpus-Prüfsummen und
prüft, ob die Prompts in den Entwicklungsbüchern vorkommen.

Die reguläre CPU-CLI `generate-stream` zieht je Prompt 96
Tokens bei Temperatur 0,8 und ohne Wiederholungsstrafe.
Jedes kurze und lange Promptpaar erhält dieselbe Kombination
aus Modellseed (17, 37, 91) und Sampling-Seed (73, 149, 223).
Die Auswertung vergleicht das erste generierte Wort mit dem
Buchwort und zählt wiederholte Vierergruppen in den ersten
64 generierten Zeichen. Ein exakter Erstworttreffer misst
die Übereinstimmung mit der Buchfortsetzung. Der Messwert
erfasst keine anderen plausiblen Fortsetzungen.

```sh
cargo build --release --locked --features checkpoint --bin nerva-token
python3 docs/benchmarks/tools/prose_prompt_length.py \
  "$CORPUS" target/release/nerva-token docs/benchmarks
```

| Readout | Erstwort 48 | Erstwort 192 | Wiederholte Vierergruppen 48 | Wiederholte Vierergruppen 192 | Identische Fortsetzungspräfixe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mischanteil null | 3/216 | 3/216 | 444/13.176 | 444/13.176 | 216/216 |
| Kausale Attention | 4/216 | 4/216 | 358/13.176 | 356/13.176 | 194/216 |
| Projiziertes Delta-Gedächtnis | 3/216 | 3/216 | 359/13.176 | 363/13.176 | 191/216 |
| Mehrskalen-Gedächtnis | 3/216 | 3/216 | 418/13.176 | 418/13.176 | 216/216 |

Kein Promptpaar gewinnt oder verliert einen Erstworttreffer
durch die zusätzlichen 144 Zeichen. Die kausale Attention
ändert bei 22 Paaren das Fortsetzungspräfix und bei acht
Paaren das erste Wort. Das Delta-Gedächtnis ändert bei 25
Paaren das Präfix und bei fünf Paaren das erste Wort.
Bei der Nullmix-Kontrolle und dem Mehrskalen-Gedächtnis
bleiben die ersten 64 generierten Zeichen in allen Paaren
gleich. Der Gewinn im Vorhersageverlust bei selteneren
Resets belegt unter diesen Versuchsbedingungen keinen
Gewinn bei den gemessenen Eigenschaften freier Texte.

[Einzelmessungen und Fortsetzungspräfixe](text-pilot-gutenberg-prompt-length.tsv)

### Präfixtraining mit Attention und Delta-Gedächtnis

Die Readout-Fits unterstützen `--prefix-ablation=warm|cold`.
Für beide Arme werden pro Update dieselben vier Fenster mit
je 48 Übergängen gezogen. Der kalte Arm startet am ersten
bewerteten Übergang. Der warme Arm verarbeitet davor 24
weitere Übergänge und erhält Gradienten durch das Präfix.
Beide berechnen den Verlust auf denselben 96 Zieltokens.
Die Attention bleibt auf 24 Readout-Zustände begrenzt.
Weil der warme Arm mehr Übergänge verarbeitet, sind die
vergleichbaren Budgets hier Updates und Vorhersageziele.

Der Versuch startet für Attention und projiziertes
Delta-Gedächtnis bei den drei vorhandenen 8.192-Update-
Checkpoints. Je Mechanismus, Arm und Seed folgen 256
Updates bei Mischanteil 0,15. Die Fit-Arme verwenden
dieselbe Fensterziehung mit Seed 73. Die Implementierung
prüft die Zahl der bewerteten Vorhersagen nach jedem
Update und prüft beim Export die Übereinstimmung von
Tokenizer, Readout und Auswertungswerten.

```sh
cargo build --release --locked --features checkpoint --example train_text
FITS="$CORPUS/readout-prefix"
mkdir -p "$FITS"
for readout in attention associative; do
  for arm in cold warm; do
    for seed in 17 37 91; do
      dest="$FITS/$readout-$arm-$seed"
      target/release/examples/train_text "--fit-$readout" \
        "$CORPUS/bpe128-matched-8192-$seed/training.nt" "$dest.nt" 256 0.15 \
        "$CORPUS/pg514.txt" "--prefix-ablation=$arm" \
        "$CORPUS/pg11.txt" "$CORPUS/pg12.txt" "$CORPUS/pg76.txt" -- \
        "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" > "$dest.tsv" 2> "$dest.log"
    done
  done
done
python3 docs/benchmarks/tools/prose_readout_prefix.py \
  "$CORPUS" "$FITS" target/release/examples/train_text docs/benchmarks
```

Die Auswertung prüft die Buchprüfsummen, die Fit-Konfiguration
und die erwartete Zielzahl. Sie misst den Verlust bei 24, 48
und 192 Zielvorhersagen zwischen Zustandsresets. Trainingszeiten
stammen aus maximal vier gleichzeitig laufenden CPU-Fits.

Die freie Generation verwendet dieselben 24 Testpositionen,
Promptlängen, Modellseeds und Sampling-Seeds wie die
[vorausgehende Längenprobe](#freie-fortsetzungen-mit-längerem-buchprompt).

```sh
cargo build --release --locked --features checkpoint --bin nerva-token
python3 docs/benchmarks/tools/prose_prompt_length.py \
  "$CORPUS" target/release/nerva-token docs/benchmarks --fits "$FITS"
```

| Readout und Fit-Arm | Erstwort 48 | Erstwort 192 | Wiederholte Vierergruppen 48 | Wiederholte Vierergruppen 192 |
| --- | ---: | ---: | ---: | ---: |
| Attention, kalt | 2/216 | 2/216 | 315/13.176 | 322/13.176 |
| Attention, warm | 1/216 | 1/216 | 282/13.176 | 277/13.176 |
| Delta-Gedächtnis, kalt | 4/216 | 4/216 | 299/13.176 | 315/13.176 |
| Delta-Gedächtnis, warm | 1/216 | 1/216 | 339/13.176 | 338/13.176 |

Mit warmem Präfix enthält die Stichprobe bei Attention
weniger wiederholte Vierergruppen. Beim Delta-Gedächtnis
enthält sie mehr. Die seltenen Erstworttreffer ermöglichen
keine belastbare Rangfolge der sprachlichen Qualität.

[Einzelmessungen und Fortsetzungspräfixe](text-pilot-gutenberg-readout-prefix-generation.tsv)

| Readout und Fit-Arm | Validierung 192 | Test 24 | Test 48 | Test 192 | Trainingszeit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention, kalt | 2,036903 | 1,949645 | 1,945177 | 1,941772 | 34,8 s |
| Attention, warm | 2,044966 | 1,954576 | 1,949585 | 1,945839 | 61,5 s |
| Delta-Gedächtnis, kalt | 2,050349 | 1,954846 | 1,953291 | 1,952084 | 37,2 s |
| Delta-Gedächtnis, warm | 2,051764 | 1,956018 | 1,954336 | 1,953062 | 66,8 s |

Die Verluste sind Nats pro Zeichen und über Seeds und Bücher
innerhalb jeder Aufteilung gemittelt. Die gemessene Trainingszeit
steigt durch das Präfix um rund 77 bis 80 Prozent. Der mittlere
Testverlust des warmen Arms ist bei allen drei Reset-Abständen
für beide Readouts höher. Bei Attention gilt das auch für jeden
einzelnen Seed im Mittel der beiden Testbücher. Beim
Delta-Gedächtnis profitiert Seed 91 bei allen drei Reset-Abständen.
Der Vergleich gilt für 24 Präfixübergänge und 256 Zusatzupdates
aus diesen Checkpoints.

[Test- und Validierungsverluste, Retentionen und Zeiten](text-pilot-gutenberg-readout-prefix.tsv)

### Fortsetzung auf 10.240 Updates

Der kompakte Prosapilot wird aus denselben drei
8.192-Update-Checkpoints über weitere 2.048 Updates
fortgesetzt. Pro Update bleiben 96 Zielvorhersagen
und ein Kontextfenster von 24 Tokens erhalten.
Die Zielpositionen werden für die Transformer-Referenz
und für NERVA aus derselben Ziehung ermittelt. Die
Transformer-Referenz wird bis 10.240 vollständig
neu trainiert. Beide Modelle verwenden die bisherigen
Trainings-, Validierungs- und Testbücher.

```sh
cargo build --release --locked --features checkpoint --example train_text --example compare_decoding
for seed in 17 37 91; do
  target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
    "$CORPUS/bpe128-matched-10240-$seed" 10240 \
    "--resume-from=$CORPUS/bpe128-matched-8192-$seed/training.nt" \
    --transformer "--seed=$seed" --backbone-lr=0.001 --bpe-merges=128 --neurons=1306 \
    "--train-extra=$CORPUS/pg12.txt" "--train-extra=$CORPUS/pg76.txt" \
    "--test-extra=$CORPUS/pg16.txt" > "$CORPUS/bpe128-matched-10240-$seed.log"
done
python3 docs/benchmarks/tools/prose_update_budget.py \
  "$CORPUS" target/release/examples/compare_decoding docs/benchmarks --budgets 8192 10240
```

Die Auswertung prüft den Wiedereinstieg anhand des
Validierungswerts und die unveränderten Testziele
anhand der archivierten Zielzahl und des Bigrammverlusts.
Für beide Budgets bleiben die zehn 24-Zeichen-Prompts,
die 24 Wortprüfungen und die drei Sampling-Seeds
des bisherigen Updatevergleichs gleich.

Für reine NERVA-Läufe kann `--test-extra` auch ohne
`--transformer` verwendet werden. Die Ausgabe enthält
dann den vollständigen Dokumentverlust für NERVA und
das Bigramm. Der Vergleich oben verwendet weiterhin
die Transformer-Referenz.

| Updates | NERVA-Test | Transformer-Test | Bigramm-Test | NERVA-Validierung | Transformer-Validierung |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8.192 | 1,95891 | 1,98194 | 1,89809 | 3,79765 | 3,80702 |
| 10.240 | 1,95651 | 1,97272 | 1,89809 | 3,86648 | 3,75995 |

Die Testwerte sind Nats pro Zeichen, die Validierungswerte
Nats pro Token. Die Mittelwerte verwenden drei Seeds.
Bei NERVA sinkt der mittlere Testverlust um 0,00240 Nats
pro Zeichen. Der Testverlust steigt bei Seed 17. Der
terminale Validierungsverlust steigt in allen drei Seeds.
Bei 9.472 Updates liegt die Validierung im Mittel
bei 3,73307 Nats pro Token. Der Zwischenstand wurde
während des Trainings gemessen und liegt nicht als
separates Modellarchiv vor. Das neue NERVA-Segment
benötigt im Mittel 100,6 Sekunden CPU-Trainingszeit.
Beim Transformer dauert der vollständige Lauf
120,7 Sekunden.

Die Zahl wiederholter Zeichen-Vierergruppen in den
freien Fortsetzungen sinkt von 151 auf 140 (je 5.490
Vierergruppen). Die Summe verschiedener bekannter
Wörter pro Fortsetzung sinkt von 699 auf 670.
Beide Checkpoints erzielen in dieser Stichprobe
0/216 exakte Erstworttreffer. Die Messwerte belegen
keine Verbesserung zusammenhängender freier Texte.

[Testverluste](text-pilot-gutenberg-10240-loss.tsv) ·
[Validierungsverlauf](text-pilot-gutenberg-10240-trajectory.tsv) ·
[CPU-Zeiten](text-pilot-gutenberg-10240-validation.tsv) ·
[Freie Fortsetzungen](text-pilot-gutenberg-10240-generation.tsv) ·
[Erstwortprobe](text-pilot-gutenberg-10240-next-word.tsv) ·
[Archivprüfsummen](text-pilot-gutenberg-10240-artifacts.tsv)

#### Mischung mit einem Bigramm

Die gleiche Subword-Tokenisierung wird für das Bigramm
und die NERVA-Verteilung verwendet. Für jeden Seed und
jedes Budget wählt das Validierungsbuch den NERVA-Anteil
aus 0, 0,25, 0,5, 0,75 und 1. Das Bigramm zählt nur
Übergänge aus den drei Trainingsbüchern. Auf den
Testbüchern werden beide Einzelmodelle und die
gewählte Mischung verglichen. Die Endpunkte werden
mit den Verlusten der Hauptauswertung abgeglichen. Die Zeichenzahl
wird anhand der tatsächlich vorhergesagten Subword-
Tokens bestimmt. Im Validierungsbuch umfasst der
erste ausgeschlossene Token zwei Zeichen.

```sh
python3 docs/benchmarks/tools/prose_update_mixture.py \
  "$CORPUS" target/release/examples/train_text docs/benchmarks
```

Bei 8.192 Updates wählt die Validierung NERVA-Anteile
von 0,5, 0,25 und 0,5 für die Seeds 17, 37 und 91.
Nach 10.240 Updates beträgt der gewählte Anteil bei
allen drei Seeds 0,5. Der gemittelte Testverlust der
Mischung beträgt 1,86207 beziehungsweise 1,86193
Nats pro Zeichen. Bei beiden Budgets liegt die Mischung
unter dem Bigramm (1,89809). Die zusätzlichen 2.048
Updates verändern das Resultat der Mischung nur
geringfügig. Diese Probe bewertet Vorhersageverluste
und lässt die freie Generierung mit der Mischung offen.

[Validierungsraster und Testverluste](text-pilot-gutenberg-10240-mixture.tsv)

### Export nach vollständigem Validierungsverlust

`--best-validation-every=N` bewertet die gesamte
Validierungsdatei zu Beginn, an absoluten Update-
Vielfachen von `N` und am Laufende. Jede Vorhersage
nach dem ersten Token des Buchs zählt einmal. Der
Zustand wird wie beim vollständigen Dokumenttest
alle 24 Vorhersagen zurückgesetzt. Bei Gleichstand
bleibt der frühere Checkpoint ausgewählt.

Jede Verbesserung veröffentlicht ein Verzeichnis
`validation-UPDATE`. Es enthält `training.nt` für
den Wiedereinstieg einschließlich Optimizerzustand
und das feste Inferenzarchiv `model.nt`. Vor der
Veröffentlichung prüft die CLI beim erneuten Laden
Tokenizer und Validierungsverlust. Die Zeile
`best_validation_update` identifiziert die Auswahl.
Der Abschlussstand wird zusätzlich wie bisher als
`training.nt` und `model.nt` ausgegeben.

```sh
cargo build --release --locked --features checkpoint --example train_text --bin nerva-token
for seed in 17 37 91; do
  target/release/examples/train_text "$CORPUS/pg11.txt" "$CORPUS/pg514.txt" "$CORPUS/pg55.txt" \
    "$CORPUS/bpe128-validation-10240-$seed" 10240 \
    "--resume-from=$CORPUS/bpe128-matched-8192-$seed/training.nt" \
    --best-validation-every=256 "--seed=$seed" --backbone-lr=0.001 --bpe-merges=128 --neurons=1306 \
    "--train-extra=$CORPUS/pg12.txt" "--train-extra=$CORPUS/pg76.txt" \
    "--test-extra=$CORPUS/pg16.txt" > "$CORPUS/bpe128-validation-10240-$seed.log"
done
python3 docs/benchmarks/tools/prose_validation_checkpoints.py \
  "$CORPUS" target/release/examples/train_text docs/benchmarks \
  --nerva-token target/release/nerva-token
```

Der Prosalauf prüft alle 256 Updates die vollständige
Validierung, einschließlich des Startstands bei 8.192
und des Abschlussstands bei 10.240. Die Auswertung
vergleicht Start, Auswahl und Abschluss auf den
beiden Testbüchern. Für den gewählten und terminalen
Stand zieht sie je Prompt 96 Tokens bei Temperatur 0,8
und vergleicht auf den bekannten 24 Testpositionen mit
48 und 192 Promptzeichen die ersten 64 generierten
Zeichen sowie das erste Wort. Das Trainingsarchiv bei
Update 9.472 für Seed 17 wurde bis 9.480 fortgesetzt.
Dort stimmte der Trainingsverlust mit dem
ununterbrochenen Lauf bis zur ausgegebenen Präzision
überein.

| Stand | Updates | Validierung | Test |
| --- | ---: | ---: | ---: |
| Start | 8.192 | 2,058215 | 1,958908 |
| Per Validierung gewählt | 9.728 | 2,024212 | 1,957583 |
| Abschluss | 10.240 | 2,048839 | 1,956508 |

Verluste sind Nats pro Zeichen, gemittelt über Seeds
und Bücher innerhalb der jeweiligen Aufteilung.
Die vollständige Validierung wählt bei allen drei
Seeds Update 9.728. Gegenüber dem Abschlussstand
ist der mittlere Testverlust rund 0,00108 Nats pro
Zeichen höher. Der gewählte Stand liegt bei zwei
Seeds auf den Testbüchern vorn. Seed 91 zieht den
Mittelwert zugunsten des Abschlussstands. Die
Trainings- und Inferenzarchive des Abschlussstands
sind bei allen Seeds bytegleich mit den Exporten
des ursprünglichen 10.240-Update-Laufs.

[Verluste und Archivprüfsummen](text-pilot-gutenberg-validation-checkpoints-loss.tsv) ·
[Auswahlverlauf](text-pilot-gutenberg-validation-checkpoints-trajectory.tsv)

Bei beiden Promptlängen erzielt der ausgewählte Stand
1/216 exakte Erstworttreffer und enthält 344/13.176
wiederholte Zeichen-Vierergruppen. Der Abschlussstand
erzielt 2/216 Erstworttreffer und enthält 329/13.176
wiederholte Vierergruppen. Die kleine Stichprobe zeigt
keinen Vorteil des ausgewählten Zwischenstands bei
diesen zwei Messwerten der freien Generierung.
[Einzelmessungen und Fortsetzungen](text-pilot-gutenberg-validation-checkpoints-generation.tsv)

#### Freie Generierung mit der kalibrierten Mischung

Die auf dem Validierungsbuch gewählten Anteile werden
auf den 24 vorhandenen Testprompts mit 48 Zeichen
verwendet. Jedes Prompt endet an einer Wortgrenze.
Die Optionen `--sample-seed` und `--space-boundary`
verwenden für jede Variante denselben Sampling-Seed
und beschränken den ersten Tokenzug auf Subwords,
die das abschließende Leerzeichen des Prompts erhalten.
Dafür wird die bereits gemischte Verteilung auf der
zulässigen Tokenmenge neu normiert. Danach folgen
reguläre Ziehungen aus der Mischung bei Temperatur 1.
Die gewählten Anteile bleiben bei der Generierung fest.

```sh
cargo build --release --locked --features checkpoint --example train_text
python3 docs/benchmarks/tools/prose_mixture_generation.py \
  "$CORPUS" target/release/examples/train_text docs/benchmarks
```

Der Versuch erzeugt pro Prompt 128 Subword-Tokens und
wertet die ersten 64 generierten Zeichen aus. Er verwendet
drei Modell- und drei Sampling-Seeds. Die Wiederholungen
zählen Zeichen-Vierergruppen. Bekannte vollständige Wörter
stammen aus dem Trainingswortschatz. Die Bigrammausgaben
sind zwischen allen Modellseeds und beiden Budgets
identisch, daher wiederholen sich die 72 verschiedenen
Prompt-Sampling-Kombinationen in den Tabellen.

| Updates | Verteilung | Erstwort | Wiederholte Vierergruppen | Bekannte vollständige Wörter |
| ---: | --- | ---: | ---: | ---: |
| 8.192 | Bigramm | 0/216 | 198/13.176 | 1.428/2.397 |
| 8.192 | Mischung | 0/216 | 379/13.176 | 1.570/2.567 |
| 8.192 | NERVA | 0/216 | 260/13.176 | 1.661/2.564 |
| 10.240 | Bigramm | 0/216 | 198/13.176 | 1.428/2.397 |
| 10.240 | Mischung | 0/216 | 253/13.176 | 1.602/2.579 |
| 10.240 | NERVA | 0/216 | 228/13.176 | 1.595/2.548 |

Die Mischung erzielt in beiden Budgets den niedrigsten
Verlust bei vorgegebenen Testtokens und erzeugt in
dieser freien Stichprobe mehr wiederholte Vierergruppen
als beide Einzelmodelle. Die Probe erfasst exakte
Erstwortübereinstimmung, Wortformen und Wiederholungen.
Zusammenhang und Plausibilität ganzer Fortsetzungen
wurden hier nicht beurteilt.

[Einzelmessungen und Fortsetzungen](text-pilot-gutenberg-10240-mixture-generation.tsv)

#### Wiederholungsstrafe auf der gemischten Verteilung

Der Vergleich verwendet denselben Promptsatz, dieselben
Archive und dieselben Sampling-Seeds wie die vorherige
Probe. Bei allen drei Verteilungen wird die
Wahrscheinlichkeitsmasse eines Tokens, das unter den
letzten 24 Prompt- oder Ausgabetokens vorkommt, einmal
durch den Faktor 1,4 geteilt und danach neu normiert.
Die Strafe wirkt auf die fertige Verteilung und damit
einheitlich auf Bigramm, Mischung und NERVA.
Die frühere Probe für reine neuronale Readouts
veränderte dagegen die Logits. Der Faktor 1,4 wird
hier als fester Vergleichswert übernommen. Es findet
keine erneute Auswahl auf dem Testkorpus statt.

```sh
python3 docs/benchmarks/tools/prose_mixture_generation.py \
  "$CORPUS" target/release/examples/train_text docs/benchmarks --penalty 1.4
```

| Updates | Verteilung | Wiederholte Vierergruppen ohne Strafe | Mit Faktor 1,4 |
| ---: | --- | ---: | ---: |
| 8.192 | Bigramm | 198/13.176 | 261/13.176 |
| 8.192 | Mischung | 379/13.176 | 220/13.176 |
| 8.192 | NERVA | 260/13.176 | 268/13.176 |
| 10.240 | Bigramm | 198/13.176 | 261/13.176 |
| 10.240 | Mischung | 253/13.176 | 200/13.176 |
| 10.240 | NERVA | 228/13.176 | 243/13.176 |

Mit demselben Faktor erzeugt die Mischung bei
10.240 Updates für jeden der drei Modellseeds
weniger wiederholte Vierergruppen als beide
Einzelmodelle. Gegenüber der eigenen unbestraften
Variante sinkt die Wiederholung bei zwei Seeds
und steigt beim dritten. Die Strafe erhöht in
dieser Stichprobe die Wiederholungszahlen der
Einzelmodelle im Mittel. Alle Arme bleiben bei
0/216 exakten Erstworttreffern. Im 10.240-Update-
Mischarm sinkt der Anteil bekannter vollständiger
Wörter von 1.602/2.579 auf 1.505/2.508. Die
Messwerte beschreiben unterschiedliche Eigenschaften
der Fortsetzungen. Kohärenz wurde nicht bewertet.

[Einzelmessungen und Fortsetzungen mit Faktor 1,4](text-pilot-gutenberg-10240-mixture-generation-penalty-1.4.tsv)

### Normalisierte Delta-Regel auf Gutenberg-Text

Der Vergleich verwendet die BPE-128-Checkpoints von Seed 17, 37
und 91 und drei Trainingsdokumente (PG11, PG12, PG76). PG514
liefert die Validierung, PG55 und PG16 den Test. Pro Regel und
Seed wurden bei eingefrorenem Backbone 32 Updates mit je
96 Zieltokens ausgeführt. Der Trainingskontext umfasst 48
Präfix- und 48 Zielübergänge pro Fenster. Der Evaluationskontext
beträgt 96. BlockMean mit Blockbreite 16 projiziert denselben
Schlüssel für Lesen und Schreiben. Beide Fits beginnen mit
Mischung 0,15 und Retention 0,95. Die Exportarchive wurden
geladen und gegen dieselben Bewertungsergebnisse geprüft.

| Seed | Validierung Delta / NormalizedDelta | Test Delta / NormalizedDelta |
| ---: | ---: | ---: |
| 17 | 3,619400 / 3,632746 | 3,602243 / 3,616389 |
| 37 | 3,620301 / 3,636916 | 3,597411 / 3,614783 |
| 91 | 3,621498 / 3,640561 | 3,605656 / 3,624871 |

Testverluste sind nach Zieltokenanzahl gewichtet. Die normalisierte
Regel erhöhte den Testverlust in allen drei Seeds. Ihre Retention
blieb bei 0,95, während Delta auf 0,9376 bis 0,9403 sank.
Bei vollem Schreiben mit demselben Einheitsschlüssel liest der
normalisierte Übergang im reellen Modell direkt den soeben
geschriebenen Merkmalswert. In diesem Aufbau lässt das Auslesen
unmittelbar nach dem Schreiben daher frühere Werte entlang der
Abfragerichtung verschwinden. Das legt nahe, die Rolle der
Ausführungsreihenfolge und getrennter Lese- und Schreibadressen
gezielt zu prüfen.
[Messwerte](text-pilot-associative-write-rules.csv)

```sh
cargo build --offline --locked --release --features checkpoint --example train_text
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT"
```

### Lesen vor dem Schreiben auf Gutenberg-Text

`--read-before-write` projiziert die Abfrage auf den bisherigen
Speicherzustand. Die Schreibregel erzeugt anschließend den Zustand
für den nächsten Token. Bei der Rückwärtsrechnung wirken die
Gradienten der aktuellen Abfrage direkt auf die bisherige Matrix.
Gradienten späterer Ausgaben laufen weiterhin durch den Schreibzugriff.
Dieselbe Reihenfolge gilt bei Training und Wiedergabe des exportierten
Archivs.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/87ab096)

Der Vergleich wiederholt den vorigen Fit mit denselben Checkpoints,
Daten und Zielbudgets. Der nach Zieltokenanzahl gewichtete Testverlust
in Nats pro Token ergab sich wie folgt.

| Seed | Delta nach / vor Schreiben | NormalizedDelta nach / vor Schreiben |
| ---: | ---: | ---: |
| 17 | 3,602243 / 3,595632 | 3,616389 / 3,601325 |
| 37 | 3,597411 / 3,587993 | 3,614783 / 3,593075 |
| 91 | 3,605656 / 3,593643 | 3,624871 / 3,598331 |

Lesen vor dem Schreiben verringerte bei beiden Regeln den Verlust
in allen drei Seeds. Delta blieb bei gleicher Reihenfolge vorn.
Der Pilot misst den Vorhersageverlust bei eingefrorenem Backbone.
Ob ältere Textinformation besser genutzt wird, erfordert einen
Vergleich mit vertauschten, gleich langen Präfixen.
[Messwerte](text-pilot-associative-read-before-write.csv)

```sh
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$NEW_OUTPUT" --read-before-write
```

### Kontrollierte Präfixtausche für beide Lesereihenfolgen

Auf PG55 und PG16 werden disjunkte Promptpaare mit denselben
letzten zwei Tokens gebildet. Für jede Fortsetzung wird jeweils
das tatsächliche oder das gleich lange vertauschte Präfix verwendet.
Alle zwölf Archive erhalten dieselben 172 Fälle pro Kombination
aus Präfixlänge und Zielhorizont. Die positive Marge bedeutet,
dass das tatsächliche Präfix einen niedrigeren Verlust ergibt.

| Regel und Reihenfolge | Seed 17 | Seed 37 | Seed 91 |
| --- | ---: | ---: | ---: |
| Delta, nach Schreiben | +0,000394 | +0,000085 | −0,000346 |
| Delta, vor Schreiben | +0,000968 | −0,000110 | −0,000739 |
| NormalizedDelta, nach Schreiben | −0,000093 | +0,000317 | +0,000141 |
| NormalizedDelta, vor Schreiben | +0,002321 | +0,000721 | −0,000521 |

Die Tabelle misst Nats pro Zieltoken bei 48 Präfix- und 16
Zieltokens. Die normalisierte Regel reagiert vor dem Schreiben
stärker auf das ältere Präfix. Das Vorzeichen bleibt über die
Seeds uneinheitlich. Für die Zieltokens fünf bis 16 beträgt ihre
Marge bei Lesen vor dem Schreiben +0,000692, −0,001191 und
+0,000716. Der im vorigen Vergleich gemessene niedrigere mittlere
Testverlust belegt damit keine über alle Seeds reproduzierte
Nutzung älteren Kontexts. Die 8.256 Einzelmessungen liegen im
lokalen Messordner `associative-swaps-yvgWzi`.
[Zusammenfassung nach Seed, Präfix und Zielhorizont](text-pilot-associative-context-swaps-summary.tsv)

```sh
python3 docs/benchmarks/tools/prose_context_swaps.py \
  "$CORPUS" target/release/examples/train_text "$OUTPUT" \
  --associative-fits "$AFTER_WRITE_FITS" "$BEFORE_WRITE_FITS"
```

### Längere Präfixtausche mit 16 unveränderten jüngsten Tokens

Dieselben zwölf Archive bewerten auf PG55 und PG16 je
60 fest ausgerichtete Zielfenster zu 16 Tokens. Die Fenster
beginnen an denselben Positionen für 64, 256 und 1.024
Verlaufsschritte. Jeder Verlauf enthält zusätzlich den
unmittelbaren Vorhersagetoken. Die Kontrollvariante ersetzt
den älteren Verlauf durch einen gleich langen, disjunkten
Ausschnitt aus demselben Buch. Die jüngsten 16 Eingabetokens
und die Zielsequenz bleiben pro Paar identisch.

Bei 1.024 Verlaufsschritten ergeben sich diese Margen
`Verlust vertauscht − Verlust tatsächlich` in Nats pro
Zieltoken.

| Regel und Reihenfolge | Seed 17 | Seed 37 | Seed 91 |
| --- | ---: | ---: | ---: |
| Delta, nach Schreiben | −0,000158 | −0,000163 | −0,000064 |
| Delta, vor Schreiben | −0,000286 | −0,000351 | −0,000163 |
| NormalizedDelta, nach Schreiben | ≈0 | ≈0 | ≈0 |
| NormalizedDelta, vor Schreiben | −0,000382 | −0,000835 | −0,000656 |

Die Margen bei 64 und 1.024 Schritten unterscheiden sich über
alle Archive um höchstens 0,000006 Nats pro Zieltoken. In
dieser Stichprobe verbessert der ältere Originaltext bei festem
16-Token-Ende die Vorhersage nicht. Die kleinen negativen Margen
beschreiben die gemessenen Fenster zweier Bücher. Sie belegen
keinen allgemeinen Schaden durch längeren Kontext.
[72 Ergebnisse nach Buch, Seed und Verlaufsgröße](text-pilot-associative-long-history-swaps.tsv)

```sh
python3 docs/benchmarks/tools/associative_history_swaps.py \
  target/release/examples/train_text "$CORPUS" \
  "$AFTER_WRITE_FITS" "$BEFORE_WRITE_FITS" "$NEW_OUTPUT"
```

### Feste assoziative Retention von 0,99

Die sechs Fits mit Lesen vor dem Schreiben werden mit
Startretention 0,99 und Projektion auf denselben Wert nach
jedem Update wiederholt. Beide Regeln verwenden dieselben
Checkpoints, Eingaben und 3.072 Zieltokens je Seed wie im
Fit mit lernbarer Retention. Die Auswertung nutzt dieselben
Testfenster, denselben 16-Token-Endabschnitt und dieselben
Präfixspender wie der vorherige Langkontextvergleich.

| Regel | Änderung des Testverlusts in Seed 17 / 37 / 91 | Präfixmarge bei 1.024 Schritten in Seed 17 / 37 / 91 |
| --- | ---: | ---: |
| Delta | +0,003710 / +0,002574 / +0,003813 | −0,000626 / +0,000389 / +0,000694 |
| NormalizedDelta | +0,006866 / +0,007880 / +0,008445 | −0,001640 / −0,002456 / −0,001775 |

Die Verluständerung vergleicht feste und lernbare Retention.
Die Präfixmarge ist der Verlust mit vertauschtem Präfix minus
der Verlust mit echtem Präfix. Retention 0,99 verändert die Marge
bei Delta in zwei Seeds zugunsten des echten Präfixes. Der
Testverlust steigt in allen sechs Fits. Zwischen 256 und 1.024
Schritten ändert sich die Marge in keinem dieser Fits um mehr
als 0,000008 Nats pro Zieltoken. Höhere Retention allein lieferte
hier keinen reproduzierbaren Nutzen für älteren Kontext.
[Verluste](text-pilot-associative-fixed-retention.csv) ·
[Präfixtausche](text-pilot-associative-fixed-retention-swaps.tsv)

```sh
python3 docs/benchmarks/tools/associative_write_fit.py \
  target/release/examples/train_text "$CORPUS" "$FIXED_FITS" \
  --read-before-write --fixed-retention 0.99
python3 docs/benchmarks/tools/associative_history_swaps.py \
  target/release/examples/train_text "$CORPUS" "$AFTER_WRITE_FITS" \
  "$FIXED_FITS" "$FIXED_FITS/history" --order before
```

### Abgestimmte Trainingspräfixe mit 48 und 256 Tokens

Beide Varianten trainieren Delta mit Lesen vor dem Schreiben.
Sie ziehen mit demselben Seed dieselben 304er-Fenster und
bewerten dieselben letzten 48 Zielübergänge. Die kurze Variante
verwirft die ersten 208 Präfixtokens vor dem Vorwärtslauf.
Die übrigen Einstellungen entsprechen dem Fit mit lernbarer
Retention und eingefrorenem Backbone. Pro Seed und Variante
werden 3.072 Zieltokens bewertet.

| Seed | Testverlust mit 48 / 256 Trainingspräfixtokens | Marge bei 1.024 Auswertungsschritten mit 48 / 256 Trainingspräfixtokens |
| ---: | ---: | ---: |
| 17 | 3,599867 / 3,599877 | −0,000449 / −0,000450 |
| 37 | 3,595032 / 3,595041 | −0,000284 / −0,000285 |
| 91 | 3,590833 / 3,590837 | −0,000164 / −0,000164 |

Die Präfixtausche verwenden in beiden Varianten dieselben
Zielfenster und 16 unveränderte jüngste Eingabetokens. Über
alle drei ausgewerteten Verlaufslängen weicht die Marge
zwischen den Varianten um höchstens 0,000002 Nats pro
Zieltoken ab. Die kumulierte Trainingszeit liegt bei 1,52–1,54 s
für 48 und 4,43–4,50 s für 256 Präfixtokens je Seed. Die
größere Trainingshistorie erhöhte den Aufwand in diesem
Fit ohne beobachteten Gewinn. Der Vergleich variiert die
Präfixlänge bei eingefrorenem Backbone und kurzem Fit.
[Verluste](text-pilot-associative-train-prefix.csv) ·
[Präfixtausche](text-pilot-associative-train-prefix-swaps.tsv)

```sh
for prefix in 48 256; do
  out="$OUTPUT/$prefix"
  python3 docs/benchmarks/tools/associative_write_fit.py \
    target/release/examples/train_text "$CORPUS" "$out" --rule delta \
    --read-before-write --prefix-tokens "$prefix" --sample-prefix-tokens 256
  python3 docs/benchmarks/tools/associative_history_swaps.py \
    target/release/examples/train_text "$CORPUS" "$out" "$out" \
    "$out/history" --order before --rule delta
done
```

### Getrennte trainierbare Lese- und Schreibprojektionen

Die Delta-Variante mit Lesen vor dem Schreiben verwendet zwei
lineare Adressmatrizen mit je 6.867 Koeffizienten. Beide
Matrizen starten als dieselbe BlockMean-Projektion. Die
Lernraten 0 und 0,05 vergleichen feste und getrennt
trainierbare Matrizen. Backbone, Retention und Ausgabekopf
trainieren in beiden Armen. Je Seed verwenden beide Arme
dieselben 256 Präfixtokens, 48 Zielübergänge pro Fenster
und 3.072 bewertete Zieltokens. Die automatische Prüfung
bestätigte, dass beide Matrizen bei Rate 0 bitgleich blieben
und sich bei Rate 0,05 in allen drei Seeds änderten.

| Seed | Testverlust fest / trainierbar | Präfixmarge bei 1.024 Verlaufsschritten fest / trainierbar |
| ---: | ---: | ---: |
| 17 | 3,651609 / 3,652701 | −0,000272 / −0,000344 |
| 37 | 3,643703 / 3,642618 | −0,000330 / −0,000309 |
| 91 | 3,670894 / 3,672015 | −0,000143 / −0,000103 |

Die Präfixtausche verwenden dieselben Zielfenster mit
16 unveränderten jüngsten Eingabetokens. Der Testverlust
verbessert sich in einem der drei Seeds. Keine der
gemessenen Langkontextmargen bei 1.024 Verlaufsschritten
ist positiv. Der kurze Pilot prüft eine feste Lernrate
bei linearer Adressierung und gibt keinen Aufschluss über
selektive oder nichtlineare Alternativen.
[Verluste](text-pilot-associative-address-fit.csv) ·
[Präfixtausche](text-pilot-associative-address-swaps.tsv)

```sh
for rate in 0 0.05; do
  out="$OUTPUT/$rate"
  python3 docs/benchmarks/tools/associative_write_fit.py \
    target/release/examples/train_text "$CORPUS" "$out" --rule delta \
    --read-before-write --prefix-tokens 256 --address-rate "$rate"
  python3 docs/benchmarks/tools/associative_history_swaps.py \
    target/release/examples/train_text "$CORPUS" "$out" "$out" \
    "$out/history" --order before --rule delta
done
```

### Trainierbare Schreibstärke bei assoziativem Textkontext

Der Vergleich verwendet Delta, Lesen vor dem Schreiben und
dieselbe BlockMean-Adressierung in beiden Armen. Ein
Sigmoid-Gate mit 328 Parametern startet bei konstanter
Schreibstärke 0,5. Bei Lernrate 0 bleibt es fest, bei
0,5 werden Gewichte und Bias trainiert. Beide Varianten
trainieren Backbone, Retention und Ausgabekopf. Je Seed
sind Startcheckpoint, 256 Präfixtokens, Trainingsfenster
und 3.072 bewertete Zieltokens gleich.

| Seed | Testverlust fest / trainierbar | Präfixmarge bei 1.024 Verlaufsschritten fest / trainierbar |
| ---: | ---: | ---: |
| 17 | 3,648431 / 3,648418 | −0,000666 / −0,000667 |
| 37 | 3,640527 / 3,640522 | −0,000348 / −0,000348 |
| 91 | 3,667829 / 3,667841 | +0,000042 / +0,000046 |

In den lernbaren Fits änderten sich alle 328 Koeffizienten.
Bei einem Nullvektor als Eingabe lag die Schreibstärke am
Ende zwischen 0,4980 und 0,4994. Dieser Messwert beschreibt
den Bias und erfasst keine Verteilung über echte Tokens.
Die Präfixtausche behalten die jüngsten 16 Eingabetokens bei.
Der kurze Pilot findet weder bei Testverlust noch bei der
Präfixmarge einen konsistenten Gewinn durch das gelernte
Gate gegenüber konstanter Schreibstärke.
[Verluste](text-pilot-associative-gate-fit.csv) ·
[Präfixtausche](text-pilot-associative-gate-swaps.tsv)

```sh
for rate in 0 0.5; do
  out="$OUTPUT/$rate"
  python3 docs/benchmarks/tools/associative_write_fit.py \
    target/release/examples/train_text "$CORPUS" "$out" --rule delta \
    --read-before-write --prefix-tokens 256 --gate-rate "$rate"
  python3 docs/benchmarks/tools/associative_history_swaps.py \
    target/release/examples/train_text "$CORPUS" "$out" "$out" \
    "$out/history" --order before --rule delta
done
```

Die archivierten Gates wurden anschließend auf den ersten
1.024 Tokens je Testbuch und Seed gemessen. Das feste Gate
blieb bei 0,5. Für die gelernten Gates lagen die Mittelwerte
zwischen 0,4981 und 0,4997, die 5. Perzentile zwischen
0,4945 und 0,4965 und die 95. Perzentile zwischen 0,4999 und
0,5028. Damit blieb die Schreibstärke in diesem Textversuch
fast konstant, auch bei tatsächlich vom Modell verarbeiteten
Tokens. Der Diagnosebefehl berechnet das Produkt der
effektiven Retentionsfaktoren für den orthogonalen
Idealfall. Dieses Produkt ist keine Messung des erhaltenen
semantischen Inhalts.
[Schreibstärken](text-pilot-associative-gate-distribution.tsv)

```sh
cargo build --offline --locked --release --example train_text --features checkpoint
target/release/examples/train_text --probe-write-gate "$ARCHIVE" 1024 "$CORPUS/pg16.txt" "$CORPUS/pg55.txt"
```
