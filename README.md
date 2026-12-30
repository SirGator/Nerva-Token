# NERVA Token

NERVA Token verwendet für neues Sprachtraining
[`NeuralTokenModel`](src/model/neural_token.rs). Jedes Token
besitzt eine Eingabe- und eine Ausgabezelle. Ein Reiz erreicht
eine feste Eingabe-ID. Die Aktivität der festen Ausgabe-ID
liefert den Logit über eine gemeinsame Temperatur.
Der Framework-Graph und seine kurzzeitigen Synapsenspuren tragen
den Kontext. Eine offene Sitzung verarbeitet neue und selbst
erzeugte Tokens auf derselben Trajektorie.

~~~bash
cargo run --release --features checkpoint --example train_neural -- train train.txt validation.txt model.bin 1000 16 1024 64
cargo run --release --features checkpoint --example train_neural -- generate model.bin 'der hund' 32
~~~

Im separaten Zeichenmodell untersucht die
[Studie zum Erhalt und Wiedererlernen](docs/benchmarks/recovery/README.md),
wie sich zuvor richtige Antworten beim Weiterlernen verändern.
Der [Versuch zu Hemisphären](docs/benchmarks/hemispheres/README.md)
prüft an 25 untrainierten Graphen, über welche Wege ein Signal
zwischen Teilnetzen gelangen kann.

### Größe des direkten Startgraphen

`size direct N V d` berechnet die Kosten ohne Graphaufbau. Es gelten
die gleichen Regeln wie bei `NeuralTokenModel::from_size`. Die Argumente
sind Neuronenzahl, Vokabulargröße und ausgehender Grad. Zwei optionale
Budgets begrenzen die trainierbaren Parameter und die Kantenbesuche
pro Token. Dann dient `N` als Obergrenze.

~~~bash
cargo run -- size direct 1000000 32768 4
cargo run -- size direct 1000000 32768 4 4000002 16000000 --cell-bias
~~~

Bei 32.768 Tokens und Grad vier sind mindestens 75.775 Neuronen nötig.
Die 65.536 Portzellen brauchen verschiedene Ziele im Inneren. Dort ist
jede fünfte Zelle hemmend. Um jeden Ausgang mit mindestens einer
erregenden Verbindung zu versorgen, genügen 8.192 erregende Zellen
in einem Kern aus 10.239 Zellen. Umgekehrt zeigt `maximum_vocabulary`,
wie viele Tokens bei der gewählten Neuronenzahl und dem Grad maximal
Platz haben. Bei einer Million Neuronen und Grad vier sind es 432.432.

| Bias | Neuronen | Trainierbare Parameter | Kantenbesuche pro Token |
|---|---:|---:|---:|
| Gemeinsam | 1.000.000 | 4.000.002 | 16.000.000 |
| Pro Zelle bei gleichem Budget | 800.000 | 4.000.001 | 12.800.000 |

Die gemeinsame Rückkopplung bleibt trainierbar. Mit `--cell-bias`
lernt jede Zelle ihren Bias und der gemeinsame Bias bleibt fest.
Gezählt werden vier Schritte pro Token. Die Angaben zu FP32 und FP16
betreffen nur Synapsengewichte. `cuda_stream_bytes` schätzt zusätzlich
die Gerätearrays einer einzelnen [CUDA-Inferenzsitzung](docs/benchmarks/direct-device.md#speicher-der-aktuellen-sitzung)
im Standardmodell. Wachstum und Pruning können die Kosten ändern.
`NeuralTokenModel::backbone_cost` zählt den aktuellen Graphen.
Für die Vergleichsarchitektur mit Embedding und Readout gibt es
`size N L d K C V`.

Im [Versuch bei gleichem Parameter- und Kantenlimit](docs/benchmarks/direct-budget.md)
löst der Graph mit individuellem Bias 307 von 320 Verbpaaren. Die größere
Variante mit gemeinsamem Bias löst kein vollständiges Paar. Bei englischer
Prosa erreicht keine der beiden Varianten den vorab geforderten Vorteil.

### Trainingsbudget mit dem eigenen Text prüfen

Der Befehl `plan` lernt die BPE-Regeln aus der Trainingsdatei und
berechnet mit dem entstandenen Vokabular die Startgröße. Er erzeugt
weder einen Graphen noch einen Checkpoint. Nach dem Dateinamen folgen
die maximale Startgröße, der Grad und die maximale Zahl der BPE-Merges.
`--budget` setzt erst das Parameterlimit und dann die maximale Zahl
der Kantenbesuche pro Token.

~~~bash
cargo run --release --features checkpoint --example train_neural -- plan train.txt 1000 16 64 --cell-bias --budget 16000 60000
cargo run --release --features checkpoint --example train_neural -- train train.txt validation.txt model.bin 1000 16 1024 64 --cell-bias --budget 16000 60000
~~~

Bei ausreichend kleinem Vokabular passen 937 Neuronen in diese Grenzen.
Wenn der Platz für die Ports fehlt, meldet der Trainer die benötigte
Mindestgröße. `windows` zählt die verwendeten Textfenster und `targets`
die darin enthaltenen Vorhersageziele bei einem Durchlauf.

Falls das Vokabular zu groß ausfällt, begrenzt `--fit-merges` bei
`plan` und `train` die BPE-Merges auf die noch verfügbaren Tokenplätze.
Alle Grundzeichen der Trainingsdatei bleiben erhalten. Wenn schon
dieses Alphabet zu groß ist, bricht der Trainer vor dem Graphaufbau ab.
Ohne die Option bleibt die angegebene Merge-Grenze unverändert.

~~~bash
cargo run --release --features checkpoint --example train_neural -- plan train.txt 1000 16 512 --cell-bias --budget 16000 60000 --fit-merges
~~~

Bei 937 Neuronen und Grad 16 passen höchstens 450 Tokens. Enthält
die Datei 80 unterschiedliche Zeichen, sind damit bis zu 370 Merges
möglich. `merges` gibt die tatsächlich gelernten Regeln an. Diese
Zahl kann kleiner sein, wenn keine häufigen Paare mehr vorkommen.

Mit `--budget` prüft der Trainer die Grenzen auch während der Entwicklung.
Eine neue Relaiszelle kostet zwei zusätzliche Synapsen und damit acht
Kantenbesuche pro Token. Bei `--cell-bias` kommt ein trainierbarer Bias
hinzu. Erst nach erfolgtem Pruning steht frei gewordener Platz wieder
zur Verfügung. Am Ende jeder Phase meldet der Trainer die aktuellen
Kosten. Das Budget begrenzt weder den gesamten Arbeitsspeicher noch
den Aufwand für die Rückwärtsrechnung.

### Überwachtes Training mit Frage und Antwort

[Direktes Dialogtraining](docs/neural-dialog.md) unterstützt
UTF-8, getrennte Verlustgewichte für Frage und Antwort und einen
eingefrorenen Export. Ein kleiner Wortwahlversuch dient als Einstieg.

### Trainieren und fortsetzen auf CUDA

~~~bash
cargo run --release --features cuda,checkpoint --example train_neural -- --device 0 train train.txt validation.txt gpu.bin 1000 16 1024 64 --batch 4 --cell-bias
cargo run --release --features cuda,checkpoint --example train_neural -- --device 0 generate gpu.bin 'der hund' 32 1 0.9 16002
~~~

`--batch` legt die Zahl unabhängiger Textabschnitte pro Update fest.
Standard sind vier, für große Graphen eignet sich zunächst eins.
Kurze Schlussabschnitte ab zwei Tokens zählen mit ihrer tatsächlichen
Länge. Die GPU verarbeitet Vorwärtslauf, Rückwärtslauf und lokale
Oja-Beiträge. Optimierung und strukturelle Änderungen laufen auf der CPU.
Die Ausgabe meldet das gewählte Backend. [Prüfung mit gemischten
Textlängen](docs/benchmarks/direct-cuda.md#textdateien-mit-kurzem-schlussabschnitt)

Mit `NeuralTokenModel::set_trainable_cell_memory` kann jede Zelle
ihre eigene Rückkopplungsstärke auf die Aktivität des vorigen
Zeitschritts lernen. Dabei bleibt der gemeinsame Wert konstant.
Neugeborene Zellen starten mit diesem gemeinsamen Wert. Die
Graph-Checkpoints mit und ohne Tokenizer speichern solche Modelle
als Version 2. Modelle mit gemeinsamer Rückkopplungsstärke lesen
und schreiben weiterhin das Format der Version 1.
Im [Vergleich der Zeitskalen](docs/benchmarks/direct-timescales.md)
erzielt der gemeinsame trainierbare Faktor den niedrigsten Verlust.

Für den Betrieb lädt `NeuralTokenInference::from_checkpoint` den
Graphen mit festen Langzeitparametern. `inference_checkpoint()`
exportiert ihn ohne Optimierermomente und Lernplan. Die Ausgabe
einer Sitzung lässt sich mit `greedy_next()` oder mit
`sample_next(temperature, top_p, &mut rng)` fortsetzen. Die
Zufallsquelle steuert allein die Tokenwahl. Nach der Entscheidung
treibt das gewählte Token direkt seine Eingabezelle an.
`reset_sequence()` löscht Aktivität und Synapsenspuren zwischen
unabhängigen Eingaben. Innerhalb einer Eingabe bleibt dieselbe
Sitzung offen.

Bei der [GPU-Ausgabe](docs/benchmarks/direct-replay.md) bleibt
die Sitzung auf dem Gerät. Der Zusatz `--device 0` vor `generate`
oder `--complete` setzt die Features `cuda,checkpoint` voraus.
Der [Millionenlauf](docs/benchmarks/direct-device.md) prüft 32.768 feste Ports je Richtung. Der
[Vergleich beim Training](docs/benchmarks/direct-cuda.md)
misst Laufzeit und Qualität auf festen Graphen mit 16.000 Synapsen.

Die [deutsche Wortdemo](docs/benchmarks/direct-stories.md) erzeugt
kurze Geschichten mit 135 Symbolen. Sie lässt sich ohne externe
Trainingsdateien ausführen.

Der Texttrainer durchläuft Entwicklung, Stabilisierung und
Fine-Tuning. Das Modellarchiv enthält die BPE-Regeln, den
Graphen und den Trainingszustand an einer Sequenzgrenze.
Die Eingabedateien verwenden UTF-8. Validierung und Prompt
müssen sich mit dem Trainingsalphabet kodieren lassen.
[H101](docs/benchmarks/h101.md) dokumentiert Trainingsvergleiche,
Skalierung und Formalisierung. [H102](docs/benchmarks/h102.md)
misst Signalwege, Pfadwachstum und den Einfluss der Vorgeschichte
auf die direkte Ausgabe. [H104](docs/benchmarks/h104-token.md)
prüft, wann neue Kontakte aus beobachteter Fast-Aktivität
entstehen und wie die Tokenentscheidung nach weiterem Training
reagiert. Für die direkten Neuronenzuordnungen
und die lokale Freigabe nutzt Token gemeinsame Mechanismen.
[Framework-Dokumentation](https://github.com/SirGator/NERVA/blob/main/docs/research/shared-foundation.md)

[H107](docs/benchmarks/h107-token.md) prüft eine Trainingsregel
gegen auseinanderlaufende Ruheaktivitäten der Ausgabezellen.
Der [Sprachvergleich](docs/benchmarks/h107-language.md) misst
ihre Wirkung auf Geschichten und natürliche Prosa.
Im [Vergleich von Lernrate, Zellbias und Signalstärke](docs/benchmarks/direct-signal.md)
trifft die direkte Architektur beide richtigen Verben in 91 von 96
synthetischen Satzpaaren. Bei natürlicher Prosa bleibt der Gewinn klein.
[H103](docs/benchmarks/h103.md) vergleicht die Kontaktverteilung
zwischen den Regionen und prüft die vollständige freie Fortsetzung.
Im [Vergleich der Datenmengen](docs/benchmarks/direct-data.md) entstehen
mit 1.024 Trainingsgeschichten in drei Starts je 64 von 64 gültige
Satzpaare bei geringer Vielfalt. In der [schwierigeren Aufgabe mit
zwei Tieren an zwei Orten](docs/benchmarks/direct-binding.md) werden
bei einem ersten Start in allen vier Varianten null von 96 Szenen
bei beiden Nachfragen richtig fortgesetzt. Bei englischen Buchausschnitten
bleibt der Verlust mit 2.048 Trainingsbeispielen über der
Bigramm-Referenz (3,914 gegenüber 3,603).
Die [Kalibrierung auf einem weiteren Buchabschnitt](docs/benchmarks/direct-calibration.md)
behebt den Rückstand bei 2.048 Trainingsfolgen ebenfalls nicht.
Eine [höhere Lernrate](docs/benchmarks/direct-book.md) senkt die
NLL auf 512 weiteren Passagen von 3,848 auf 3,728.
Bei [längerem Training](docs/benchmarks/direct-duration.md) auf
denselben 2.048 Blöcken sinkt die Test-NLL auf einem neuen Abschnitt
von 3,756 auf 3,622. Die freie Ausgabe zeigt weiterhin Wortfragmente
und starke Wiederholungen.
[H108](docs/benchmarks/h108.md) vergleicht strukturelles Wachstum
und festen Graphen. Der Validierungsverlust sinkt leicht, die Zahl
gültiger freier Satzpaare fällt von 91 auf 86 von 96.

Die [Rückkopplung zwischen Ausgängen und inneren Zellen](docs/benchmarks/direct-balance.md)
beeinflusst die erreichbare Qualität. Mit 526 Zellen und 32.000 Synapsen
erreicht die abgestimmte Initialisierung auf einem weiteren Buchabschnitt
3,462 Nats pro Ziel gegenüber 3,589 für das Bigramm. Bei den
[zwei Ortsangaben](docs/benchmarks/direct-binding-blocks.md) lösen
drei Graphen auf denselben unbekannten Tierkombinationen **110 von 144**
Fragepaaren. Durchgehend gemischte Lernbeispiele ergeben **49 von 144**.
Ohne neue synaptische Spuren bleibt die bessere Folge bei 16 von 144.
Die kurze Satzform ist vorgegeben. Die
[Experimente zur Strukturbildung](docs/benchmarks/h108-selection.md)
zeigen auch Fälle, in denen neue Verbindungen das Ergebnis verschlechtern.

Bei [acht gemischten Trainingsbüchern](docs/benchmarks/direct-library.md)
erreicht dasselbe direkte Modell auf vier anderen Büchern 3,233 Nats
gegenüber 3,340 beim Bigramm und 2,717 beim Viergramm. Ein
[Präfixtausch auf den Validierungsbüchern](docs/benchmarks/direct-history.md)
verändert den mittleren Verlust nur um 0,0067 Nats, wenn die letzten
drei Tokens erhalten bleiben. Bei [gekreuzten Texteingaben](docs/benchmarks/direct-interaction.md)
ändert sich die erste Wahl in 62 von 6.912 Fällen, wenn die Wechselwirkung
zwischen jüngstem Token und Vorgeschichte rechnerisch entfernt wird.
Eine [Übertragung mit Maximum im positiven Aktivitätsbereich](docs/benchmarks/direct-source-peak.md)
verfehlt in 27 Läufen das Kriterium für die weitere Prüfung.
Die [Studie zu Ortsblöcken](docs/benchmarks/direct-binding-blocks.md)
und der [Spurentausch](docs/benchmarks/direct-binding-swap.md)
prüfen gezielt, wovon längere Zuordnungen in den synthetischen
Geschichten abhängen.

In einer [lokalen Lernstudie](docs/benchmarks/direct-local-pairing.md)
bilden die Ausgabezellen ihre anfangs fehlenden Kontakte aus der
Aktivität bei aufeinanderfolgenden Wörtern. Die
[Regulation des Grundstroms](docs/benchmarks/direct-local-offset.md)
verbessert die Fortsetzung ab dem Tiernamen. Im
[Transfertest](docs/benchmarks/direct-local-transfer.md) fehlt
jeweils eine Kombination aus Tier und Modalverb beim Lernen.
Mit [mehr möglichen Quellen](docs/benchmarks/direct-local-pool.md)
erzeugen 159 von 160 neuen Anfängen das erwartete Verb und den Punkt
in beiden Zuordnungen. Dabei bleiben höchstens 16 neue Verbindungen
je Ausgang erlaubt. Diese Aufgabe hat 21 Wörter und ein festes Satzmuster.
Ab dem Tiernamen allein erscheint das Verb oft
[zu früh](docs/benchmarks/direct-local-distribution.md). Mit geänderter
[Regulation der Ausgabezellen](docs/benchmarks/direct-local-spacing.md)
steigen die korrekten Fortsetzungen ab Tier bei stärkster Wahl auf den
gleichen 20 Graphen von 82 auf 319 von 320. Beim freien Ziehen mit
Temperaturfaktor 0,09375 gelingen 95,88 % von 40.960 kurzen Folgen.
Ohne Temperaturanpassung liegt die berechnete Wahrscheinlichkeit
nur bei 1,56 %.

Bei [zwei gemeinsam nötigen Hinweisen](docs/benchmarks/direct-local-switch.md)
scheitert die Regel zunächst. Die [Quellmessung](docs/benchmarks/direct-local-carriers.md)
und [veränderte Übertragung](docs/benchmarks/direct-local-mixing.md)
führen zum [Lernen an der übertragenen Aktivität](docs/benchmarks/direct-local-release.md).
Mit [Zeit zur Anpassung zwischen neuen Kontakten](docs/benchmarks/direct-local-maturation.md)
lösen 20 von 20 Netzen alle vier Eingaben unter beiden Zuordnungen ab
Ruhe. [Direkt aufeinanderfolgende Aufgaben](docs/benchmarks/direct-local-continuity.md)
scheitern damit fast immer. Bei [geänderter innerer Erregung, Eingangsstärke
und Dauer](docs/benchmarks/direct-local-stability.md) gelingen auf
20 neuen Graphen 640 von 640 Paaren ohne Neustart. Das sind fünf
Tokens und vier bekannte Eingaben in neuen Folgen. Auf
[längeren Serien](docs/benchmarks/direct-local-series.md) scheitert
die Einstellung mit den bisherigen Kurzzeitspuren nach einigen Sätzen.
Mit [geänderter lokaler Schreibstärke](docs/benchmarks/direct-local-traces.md)
bleiben die Spuren aktiv und alle 40 Modelle lösen jeweils 2.048 Aufgaben
ohne Neustart. Dafür genügt kurzer Kontext. Bei 256 Aufgaben gelingt
auch die Kontrolle mit regelmäßig gelöschten Spuren vollständig.
Im [fortlaufenden Wortbetrieb](docs/benchmarks/direct-local-live.md)
lösen 40 gespeicherte Modelle je 8.192 zufällig angeordnete Aufgaben.
Die Anleitung zeigt die direkte Texteingabe auf CPU und CUDA sowie
die Wirkung vertauschter hemmender Quellen.
Mit der [lokal begrenzten Rückwirkung der Spur](docs/benchmarks/direct-local-bounds.md)
sinkt auf 20 neuen Graphen die größte beobachtete Logitabweichung zwischen CPU
und CUDA von 0,10108 auf 0,00005639 bei gleicher Antwortqualität.
[Stille Schritte zwischen den Hinweisen](docs/benchmarks/direct-local-delay.md)
zeigen einen Zielkonflikt. Eine längere Nachwirkung erhöht die Treffer
bei vier Schritten Pause, erzeugt ohne Pause aber häufig zu frühe Punkte.
[Mehrere neue Kontakte auf einmal](docs/benchmarks/direct-local-complementary.md)
bringen hier weniger als bei Sensory. Beim [Lernen über vier aufeinanderfolgende
Sätze](docs/benchmarks/direct-local-context.md) steigen die korrekten
Antwortpaare bei wechselnden Wartezeiten von 8.756 auf 9.989 von 10.240.
Auch ein aufgabenunabhängiger Zeitplan erreicht 9.961. Das betrifft
vier bekannte Eingaben unter beiden Zuordnungen.
[Getrennte Eingriffe an Satzgrenzen](docs/benchmarks/direct-local-boundary.md)
ergeben auf weiteren 20 Graphen 9.945 Folgen mit erhaltener Aktivität
und 8.314, wenn nur die schnellen Synapsenspuren weiterwirken.
Ohne Pause verfehlt das fortlaufende Modell hier die 95-%-Grenze.
Die Wortdemo unterstützt `--gap TICKS` zwischen den Eingabewörtern.

[Getrennte Übernahme der Verbindungen](docs/benchmarks/direct-local-imprint.md)
zeigt, dass sowohl die Quellwahl als auch die Parameteranpassung vom
Erhalt der Aktivität beim Lernen profitieren.

Bei [21 Wörtern im fortlaufenden Betrieb](docs/benchmarks/direct-local-stories.md)
steigt die Zahl richtiger Sätze von 1.305 auf 9.645 von 10.240.
Ohne neu gewachsene hemmende Kontakte bleiben 816 richtige Sätze.
Die Auswertung trennt ungesehene Kombinationen von frei gewählten
Fortsetzungen und zeigt eine Schwäche beim Start aus Ruhe.
Die [getrennte Prüfung ab Ruhe](docs/benchmarks/direct-local-onset.md)
zeigt entgegengesetzte Effekte der Gruppierung beim Lernen.
[Regionale Verstärkung](docs/benchmarks/direct-local-flow.md),
[Zellgrundströme](docs/benchmarks/direct-local-balance.md) und
[Eigenaktivität vor dem Start](docs/benchmarks/direct-local-rest.md)
lösen den Zielkonflikt bisher nicht. Eine [Aufteilung des Lernfensters](docs/benchmarks/direct-local-exposure.md)
ändert vor allem die Rangfolge hemmender Quellen. Ihre [veränderte
Auswahl](docs/benchmarks/direct-local-ranking.md) bringt kaum mehr freie Starts.
Bei [vier Schritten je Wort](docs/benchmarks/direct-local-duration.md)
gelingen 211 von 320 freien Starts, zugleich scheitern alle
10.240 Fortsetzungen ab ungeübtem Wortpaar im Strom.

Die [Zerlegung der Wortantworten](docs/benchmarks/direct-local-contrast.md)
findet bei vier Schritten einen starken Gegeneffekt der Modalverben.
[Unterschiedliche Zeitkonstanten](docs/benchmarks/direct-local-timescales.md)
und [die Gewichtung der mittleren Antwort](docs/benchmarks/direct-local-level.md)
sind einzeln geprüft. Beim [gemeinsamen Training nach lokalem Wachstum](docs/benchmarks/direct-local-joint.md)
gelingen 10.231 von 10.240 freien Fortsetzungen im Strom und 257
von 320 aus Ruhe. Der Vorteil der lokalen Quellwahl vor dem
gemeinsamen Training ist im Strom nur auf sechs von 20 Graphen positiv.
Mit [zwei Sätzen pro Trainingsverlauf](docs/benchmarks/direct-local-starts.md)
lösen alle 20 neuen Graphen alle vier kleinen Aufgaben bei Auswahl
der stärksten Aktivität. Aus Ruhe liegen im Mittel 67,92 % der
Wahrscheinlichkeit auf vollständigen gültigen Sätzen, bei
Zufallsquellen gleicher Polarität 47,63 %.
Bei [getrennter Prüfung von Struktur und Parametern](docs/benchmarks/direct-local-credit.md)
erreicht die lokale Variante auf allen 20 weiteren Graphen die
50-%-Marke früher. Nach 512 Epochen liegt sie bei 85,99 %, die
Zufallskontrolle bei 67,17 %. Die Zahl unterschiedlicher Übungssätze
bleibt in allen Fällen bei 24.

Auf [vier weiteren Büchern](docs/benchmarks/direct-local-books.md)
erreicht die lokal entwickelte Struktur 19,23 % richtige Folgetokens,
die Zufallskontrolle 19,20 % und die feste Struktur 18,06 %. Nur
gegenüber der festen Struktur erreicht der NLL-Vorteil die vorab
gewählte Schwelle. Ein Viergramm erreicht 30,62 %.
Die [getrennte Quellwahl bei Erregung und Hemmung](docs/benchmarks/direct-local-polarity-books.md)
ergibt auf acht weiteren Graphen 0,0156 Nats Gewinn bei E und
0,0015 bei I. Ein Nullstart der Ausgangssynapsen allein hilft um
0,0215 Nats gegenüber der ursprünglichen Initialisierung.
Bei [Messung der tatsächlichen Ströme](docs/benchmarks/direct-local-current.md)
entfallen 44,95 % des absoluten I-Stroms auf positive Beiträge.
Das Sperren der I-Projektion über den ganzen Block kostet im
lokal entwickelten Modell 0,0288 Nats, bei zufälliger Quellwahl
mit gleicher Polarität 0,1065 Nats.
Lässt man [dieselben I-Kontakte vor dem gemeinsamen Lernen weg](docs/benchmarks/direct-local-retrain.md),
liegt die NLL auf exakt diesen Stellen nur 0,0000115 Nats höher.
Negative Ströme über E-Kontakte nehmen zu. Die I-Kontakte
innerhalb des Kerns bleiben aktiv.

Die bisherige Matrixarchitektur
dient als Referenz für die folgenden Messreihen.

Mit `TokenModel::use_continuous_backbone` lässt sich der differenzierbare
kontinuierliche Backbone für Experimente auswählen. Er nutzt denselben Graphen.
Der Trainingspfad berechnet BPTT über die internen Schritte eines Tokens und
optimiert den gemeinsamen Zustandsfaktor sowie den Bias. Der Zustand wird im
Vorwärtslauf zwischen Tokens weitergegeben. Die Matrixreferenz kann auch den
biologischen Backbone ausführen.

Mit [`TokenModel::event_stream`](src/model/event_stream.rs) lassen sich
Eingabe, interne Schritte, lokale Plastizität und Auslese unabhängig
voneinander ausführen. `tick(Some(token))` startet einen Reiz,
`tick(None)` lässt die Dynamik weiterlaufen. `observe()` liest den
aktuellen Zustand ohne Zeitfortschritt. Die Sitzung bleibt auch zwischen
Eingabepaketen bestehen, damit ausstehende Reize erhalten bleiben.

[H75–H81 mit Codebeispiel und Messdaten](docs/benchmarks/h75.md) vergleicht
sechs Varianten. Bei gleichen Übergängen stimmen der bisherige Lauf und
die freie Zeitachse überein. Nach 64 gemischten Ablenkungen gelingen
82,83 % der Fälle mit einer Schreibung pro vier Schritte und 29,75 %
mit einer Schreibung pro Schritt. Der bisherige Standard bleibt erhalten.

Mit [`TokenModel::activity_stream`](src/model/event_stream/activity.rs)
bestimmt die Aktivität jeder Quelle, wann ihre ausgehenden Synapsen
schreiben dürfen. [H82 mit Codebeispiel und Messdaten](docs/benchmarks/h82.md)
zeigt die Grenzen dieser Regel. Bei 64 gemischten Ablenkungen erreicht
die schnelle Variante 73,25 % vollständige Treffer, die feste Schreibphase
82,75 %. Bei wechselnden Eingabeabständen kann schon ein anders trainierter
Lesekopf viele zuvor verlorene Fälle auf denselben Zuständen wieder lösen.

[`TokenModel::predictive_activity_stream`](src/model/event_stream.rs)
ergänzt eine lokale Prognose der Bewegungsrichtung. In [H83](docs/benchmarks/h83.md)
verbessert sie den vollständigen Abruf nicht zuverlässig. Die zusätzlichen
Eingriffe zeigen, wie stark die Auslesbarkeit des alten Werts vom Reiz
abhängt. Nach 64 gemischten Ablenkungen und einer Werteingabe erreichen
getrennt trainierte lineare Köpfe mit dem passenden Schlüssel 91,31 %
und mit den anderen Schlüsseln im Mittel 65,66 %. Bei ausgeschaltetem
Lesen der synaptischen Spuren liegen beide bei rund 38,7 %.

[H84](docs/benchmarks/h84.md) prüft den Abruf ohne erneute Eingabe.
Nach 16 ruhigen Schritten erkennt die feste Auslese den alten Wert in
33,33 % der Fälle. Nach 64 Schritten und vollständigem Aktivitätsreset
erreicht eine für späte Abfragen trainierte Auslese mit dem passenden
Schlüssel 62,05 % bei gemischten und 64,56 % bei periodischen Ablenkungen.
Ohne Lesen der eingefrorenen Synapsenspuren sind es jeweils 33,33 %.
Selbstständige Reaktivierung bleibt offen.

[H85 mit generierten Texten und Transfermessung](docs/benchmarks/h85.md)
prüft, ob der Anfang einer Geschichte die freie Fortsetzung verändert.
Tier und Jahreszeit bestimmen zwei verschiedene Verben. Mit einer
gemeinsamen Auslese und acht je zweimal vorkommenden Zwischensätzen
(64 Tokens) trifft die lokale Schreibregel alle 1.440 Fortsetzungen.
Nach einmaligem Löschen
der Spuren sind es 16,67 %. Bei zufällig gezogenen Zwischensätzen sinkt
die Quote mit Spuren auf 70,49 %. Fehlt zusätzlich die geprüfte Kombination
im Training, bleiben 15,56 %. Der Versuch nutzt einen synthetischen
Wortschatz und sieben Ausgabeschritte.

[H86 mit Vergleichsläufen und Wiederholung](docs/benchmarks/h86.md)
untersucht unbekannte Kombinationen bekannter Tiere und Jahreszeiten.
Bei ausgeglichenen Trainingshäufigkeiten und je zweimal vorkommenden
Zwischensätzen steigt die exakte Trefferquote von 38,68 % mit 128
Neuronen auf 87,43 % mit 256. Bei neuen Initialisierungen und Texten
steigt sie von 44,10 auf 77,64 %. Nur sechs der zehn neuen Netze gewinnen
mindestens fünf Prozentpunkte. Für einen konsistenten Vorteil waren acht
festgelegt. Auch Auslesebreite und Eingabestärke beeinflussen die Quote.

Mit [`TokenModel::train_activity_batch`](src/model/fast_training.rs)
lassen sich im H86-Versuch Graph, Zellparameter und Embeddings durch die
lokalen Synapsenspuren trainieren. Die Gradienten folgen den ausgeführten
Schreibentscheidungen bei festen Schaltzeitpunkten. Nach drei gemeinsamen
Trainingsschritten erreicht das kleine Netz 45,14 %.

[H87–H93](docs/benchmarks/h87-93.md) untersucht Skalierung und
Dateneffizienz parallel. Der Fast-Vorwärtslauf mit einer Million
Neuronen und 16 Millionen Synapsen verarbeitet auf der CPU 79 Tokens
in 39,67 Sekunden. Der Prozess belegt in der Spitze 20,55 GiB RAM.
Separate Versuche messen den Transfer auf ausgelassene Kombinationen
sowie die Wirkung von Datenreihenfolge und Datenauswahl.

[H94](docs/benchmarks/h94.md) trainiert Ausgabekopf, Einbettungen
und den Fast-Graphen gemeinsam auf das nächste Token. Auf einem
synthetischen deutschen Korpus wurde der Pfad bis zu vier Updates
bei einer Million Neuronen ausgeführt. Bei 1.000 Neuronen sinkt
der Testverlust nach 1.024 Updates auf 0,714 Nats pro Ziel. Ein
separater Kapazitätstest variiert gleichzeitig relevante Hinweise
und zeitlichen Abstand. Der Fast-Rückwärtslauf rekonstruiert
Synapsenspuren innerhalb von Blöcken und spart so Speicher.

[H95](docs/benchmarks/h95.md) prüft den nativen Kopf und eine gezielte
Auslese auf denselben trainierten Fast-Zuständen. Unter acht Verben
trifft der native Kopf 24 von 192, die gezielte Auslese auf denselben
transformierten Eingängen 178 von 192. Das stärkere Verbgewicht
verbessert diese native Trefferquote nicht. Der Bericht misst auch
Gradienten über den Kontext und prüft einen hybriden CUDA-Vorwärtslauf.

[H96](docs/benchmarks/h96-phases.md) verbindet das Fast-Sprachtraining
mit Entwicklung, Stabilisierung und Fine-Tuning. Der CPU-Pilot ergänzt
einen Relaisknoten bis zu einer Million Neuronen, entfernt danach zwei
Synapsen und beendet den Lauf mit fester Topologie. Ein separater
Vergleich bei gleichem Datenbudget misst Fast und einen kleinen
kausalen Transformer auf denselben Tierverb-Paaren.

[H97](docs/benchmarks/h97.md) trainiert den nativen Fast-Kopf mit
gepaarten Kontextwechseln. Bei 1.000 Neuronen steigt die Zahl korrekt
gelöster Testpaare von 0 auf 10 von 96. Ein separater
vorkonditionierter Fit desselben Kopftyps bei festem Netz erreicht
28 Paare. Die Fast-Rückwärtsrechnung benötigt im 512-Token-Profil
26,8 % weniger Pufferspeicher.

[H98](docs/benchmarks/h98.md) trainiert nach der vorkonditionierten
Anpassung des Sprachkopfs alle Modellparameter gemeinsam. Von
anfangs 28 vollständig gelösten Testpaaren bleiben sieben mit
der bisherigen Lernrate und 26 mit einem Zehntel der Lernrate.
Der erste Update zeigt die Empfindlichkeit des angepassten Kopfs
gegenüber veränderten Netzwerkmerkmalen.

[H99](docs/benchmarks/h99.md) vergleicht den bisherigen Kopf mit
einer direkt beobachteten Ausgabezelle je Token und einem festen
Decoder aus 32 rekurrenten Zellen. Die Qualität der beiden festen
Varianten bleibt auf den Tierverb-Tests unter der trainierbaren
Referenz. Gezielte Rückkopplungstests und technische Proben mit
einer Million Zellen und 32.768 Token-IDs prüfen die Graphwirkung
und den Speicherbedarf separat.

[H100](docs/benchmarks/h100.md) prüft feste neuronale
Token-Eingaben mit dem bisherigen trainierbaren Lesekopf.
Ein dünn besetzter Code mit 16 aktiven Eingängen löst
mit dem H97-Paarverlust sieben von 96 vollständigen
Testpaaren. Das Einfrieren derselben Eingangstabelle reduziert
den ersten Verlustanstieg aus H98. Die späteren Merkmale
verändern sich im regulären Training weiterhin deutlich.

`TokenModel::train_batch_hybrid` kombiniert BPTT über die gesamte Sequenz
mit einer lokalen Oja-Regel für plastische Synapsen. Der Aufruf nimmt die
lokale Lernrate als `nerva::training::LocalOja` entgegen und berücksichtigt
die lokale Plastizität der aktuellen Trainingsphase.

Für Experimente zum synaptischen Kurzzeitgedächtnis berechnet
`TokenModel::forward_with_gated_trace` die Schreibstärke jeder Kante
aus lokaler Aktivität und ihrer bisherigen Spur. Die vier Parameter
von `SynapticWriteGate` und die Retention bleiben pro Sequenz fest.
`set_synaptic_read_gate(Some(gate))` aktiviert optional eine lokale
Leseregel mit fünf Parametern. Sie bestimmt die Lesestärke jeder Kante
vor jedem internen Schritt. `None` stellt das volle Lesen wieder her.
`reset_state()` setzt die neuronale Aktivität zurück und erhält die
Spur. Vor einer unabhängigen Sequenz zusätzlich
`clear_synaptic_trace()` aufrufen. Der Pfad ist optional und setzt
einen kontinuierlichen Backbone voraus.

Die Messreihen [H70-C](docs/benchmarks/h70-diagnosis.md),
[H70-D](docs/benchmarks/h70-local.md) und
[H70-E](docs/benchmarks/h70-update.md) prüfen Interferenz, lernbare
Schreibentscheidungen und gezieltes Überschreiben. Der verbesserte
Abruf früher Inhalte nach 64 Ablenkungen geht mit schlechterer
Aufnahme später Inhalte einher. Auf Buchtext zeigte sich bislang
kein Vorteil gegenüber dem Grundmodell.

[H70-F](docs/benchmarks/h70-joint.md) prüft das gemeinsame Training
von Schreibregel und Lesekopf. Neun von zehn neuen Graphen erfüllen
das Kriterium für vollständige Änderungen nach 0 und 16 Fülltokens.
Bei 64 Fülltokens hilft ein auf diese Länge vorbereiteter Lesekopf.
Mit diesem erweiterten Kopftraining erzielt ein konstant offenes
Gatter bei Länge 64 in beiden Gruppen mehr vollständige Treffer
als die gelernte Variante.

[H70-G](docs/benchmarks/h70-read.md) trennt Lesen während der Eingabe
vom späteren Abruf. Bei 64 Fülltokens fällt die vollständige Trefferquote
auf 30 Graphen von 21,91 % mit offenem Lesen auf 8,44 % mit der
angepassten Leseregel. Der Verlust tritt auch bei identischer
gespeicherter Spur auf. Offenes Lesen bleibt der Standard.

[H70-H](docs/benchmarks/h70-multigraph.md) wählt die Leseregel auf
zehn Initialisierungen aus. Sie lässt mindestens 99,75 % der Spur
durch und erzielt nach 64 Fülltokens 9.885 vollständige Treffer
gegenüber 9.886 bei offenem Lesen. Bei identischen Symbolhäufigkeiten
variiert die Trefferquote des offenen Lesens je nach Reihenfolge der
vier getesteten Füllfolgen zwischen 9,36 % und 51,61 %.

[H70-I](docs/benchmarks/h70-dynamics.md) untersucht lokale Hemmung,
Rezeptordynamik, Modulation und Konkurrenz. Bei identischen gespeicherten
Spuren erreicht die angepasste Kombination nach 64 Fülltokens 28,34 %
vollständige Treffer gegenüber 29,27 % bei offenem Lesen und 27,59 %
mit momentanen Zuständen. Die neue Dynamik ist für kontinuierliche
Inferenz optional. Der Standard bleibt unverändert.

Die Stärken für Hemmung, Rezeptor, Modulation und Konkurrenz lassen
sich einmal pro Sitzung einstellen. Für die Kombination aus H70-I
genügen diese Aufrufe am kontinuierlichen Modell.

```rust
let dynamics = nerva_token::TransmissionDynamics::new([0.125, 0.875, 0.0, 0.0])?;
model.set_synaptic_read_gate(None);
model.set_transmission_dynamics(Some(dynamics))?;
```

Ein erneuter Aufruf von `set_transmission_dynamics` und `reset_state()`
setzen den Verlauf der Übertragung zurück und erhalten die synaptische
Spur. `None` deaktiviert die Zusatzdynamik. Das explizite Lesegatter
lässt sich unabhängig davon deaktivieren.

[H70-J](docs/benchmarks/h70-continuous.md) verfolgt den Abruf über
zehn Zeitpunkte. Nach 64 Fülltokens sind bei offenem Lesen 53,26 %
der Vierergruppen vollständig richtig. Eine experimentelle Schreibpause
während der Ablenkung erhält 96,51 %. Ein separat trainierter Lesekopf
erreicht nach regulärem Schreiben 98,75 % bei bekannter Füllfolge
und 22,91 % beim Wechsel auf eine andere Füllfolge. Die durchgehende
Zusatzdynamik verbessert den Abruf nach 64 Fülltokens nicht verlässlich.

[H70-K](docs/benchmarks/h70-diversity.md) variiert bei gleichem
Trainingsbudget die Zahl der Störfolgen. Im durchgehenden Lauf steigt
der Anteil vollständiger Änderungsfälle nach 64 unbekannten gemischten
Fülltokens von 24,38 % mit vier Trainingsfolgen auf 50,98 % mit 216.
Bei periodischer Wiederholung erreicht derselbe Trainingsplan nur
1,90 %. In einem Zusatzversuch mit neuen Graphen gelingt die
Übertragung auf eine neue zyklische Reihenfolge nur eingeschränkt.

[H70-L](docs/benchmarks/h70-repetition.md) misst bei gleich häufigen
Schlüsseln, wie sich Schreibbeiträge auf jeder Synapse überlagern.
Bei 16 identischen Viererblöcken steigt der gleichgerichtete Anteil
von 28,18 % auf 50,36 %. Die vollständigen Änderungsfälle sinken von
60,11 % auf 2,60 %. Die beiden lokalen Dämpfungsregeln vermeiden in
der Stichprobe die Sättigung, verfehlen aber das Leistungsziel.
`SynapticWriteGate::with_damping` aktiviert die experimentellen Regeln.
Der Standard bleibt `WriteDamping::Off`.

[H70-M](docs/benchmarks/h70-novelty.md) prüft, wann eine Veränderung
der lokalen Aktivitätsrichtung eine Korrektur anzeigt. Nach 64
gemischten Fülltokens fällt die Rangquote von 83,73 % auf 42,80 %,
wenn der betroffene Schlüssel an zweiter Stelle gelernt wurde.
Die musterabhängige Freigabe erfüllt das Verhaltenskriterium auf
fünf von zehn Graphen bei gemischten Folgen und auf einem bei
periodischen Folgen. Die Regel bleibt auf den Versuch beschränkt.

[H70-N](docs/benchmarks/h70-prediction.md) koppelt die Plastizität
an den Fehler einer lokal gelernten Aktivitätsvorhersage. Alle zehn
Graphen unterscheiden Korrektur und Bestätigung sofort und nach
Wiederholungen. Nach 64 ablenkenden Schlüsseln verfehlen alle zehn
das Kriterium. Das Wiederherstellen der früheren Erwartung erhöht
bei gemischten Folgen die Quote beider Korrekturen um 6,50
Prozentpunkte. Gleichzeitig sinkt die Quote vollständig erhaltener
übriger Antworten um 6,82 Punkte.

[H70-O](docs/benchmarks/h70-credit.md) verteilt dieselbe Schreibmenge
innerhalb eines Zielneurons nach dem Beitrag jeder Synapse zum
Vorhersagefehler. Nach 64 gemischten Fülltokens gewinnt das laufende
Modell 389 vollständige Fälle und verliert 344. Netto sind das 45
zusätzliche Treffer unter 38.400 Fällen. Keiner der zehn Graphen
erfüllt das vorab festgelegte Kriterium. Der Bericht untersucht
zusätzlich, wie ein einzelnes Synapsenpaar die Zielantwort beeinflusst.

Kontinuierliche Modelle können mit `TokenModel::use_halting` pro Token
nach Konvergenz oder nach Erreichen eines Neuronen-Update-Budgets stoppen.
`TokenConfig::steps` bleibt die harte Obergrenze. Training differenziert
die tatsächlich ausgeführten Übergänge. Trainingsdateien und
Inferenzexporte speichern die Haltebedingung.

Für einen Tanh-Backbone mit langsamem Zustand kann
`calibrate_weighted_continuous_backbone` die Synapsen auf einen gewünschten
Kontraktionsfaktor kalibrieren. Die übergebene Skala legt fest, wie stark
die langsame Zustandsdifferenz in die Schranke eingeht.
`calibrate_continuous_with_auto_scale` leitet die Skala aus dem
Kontraktionsziel ab und gibt sie zusammen mit der geprüften Schranke zurück.

An einer Batchgrenze kann `TokenModel::training_checkpoint` den
Trainingsstand im Speicher sichern. `restore_training_checkpoint` stellt ihn
in einem Modell mit gleicher Konfiguration und Vokabulargröße wieder her.
Die nächste Sequenz beginnt mit zurückgesetzter Aktivität.

Mit einem kontinuierlichen Backbone kann `train_batch_with_growth` pro
Batch einen gradientengetriebenen Relaispfad hinzufügen. Das konfigurierte
Neuronenlimit begrenzt das Wachstum. Der Trainingscheckpoint speichert
auch die veränderte Topologie. Mit `train_batch_with_structure` lässt sich
Wachstum mit gradientenbasiertem Pruning in einem Batch kombinieren. Eingabe-
und Readout-Neuronen behalten ihre Identitäten.

Ein installierter `PhaseScheduler` begrenzt Strukturänderungen und skaliert
die Lernraten. `observe_training_quality` fügt eine Vergleichsmessung zum
aktuellen Beobachtungsfenster hinzu. `enter_inference` fixiert Gewichte und
Topologie bei weiterhin aktivem Routing.

Für den kontinuierlichen Tanh-Backbone leitet
`calibrate_continuous_backbone` Eingabe-, Gewichts- und Readout-Skalen aus
einer externen Maximalamplitude und einer gewünschten Gain-Schranke ab.
Die Kalibrierung startet die Optimizer neu. `ModelSize::backbone_cost`
schätzt die theoretischen Backbone-Kosten, während
`TokenModel::backbone_cost` den aktuellen Graphen zählt.

Für `TokenModel::from_size` berechnet die CLI die Parameterzahl,
Kantenbesuche und den Synapsenspeicher vor dem Modellaufbau. Die sechs Argumente sind
Neuronenzahl, Schichten, Grad, Iterationen, Kontext und
Vokabular. Mit zwei zusätzlichen Obergrenzen sucht sie die größte
passende Neuronenzahl bei unveränderten übrigen Größen.

~~~bash
cargo run --release -- size 1000000 4 64 4 1024 32000
cargo run --release -- size 384 4 8 4 512 27 4500 12288
~~~

Der zweite Aufruf findet 206 Neuronen mit 4.485 Parametern
und 6.592 Kantenbesuchen pro Token. Die Speicherangaben
beziehen sich auf Synapsenmagnituden. Die Parameterzahl
enthält auch Embedding, Readout mit Bias und die beiden gemeinsamen
Zellparameter. Der Schätzwert berücksichtigt weder optionale Erweiterungen
noch die verfügbare Speichergröße des Rechners.

Mit Cargo-Feature `cuda` und `TokenModel::use_cuda(0)` lassen sich
Zellübergänge auf der NVIDIA-GPU ausführen. Training und Checkpoint-Restore
behalten die Geräteauswahl bei. Der Rückwärtslauf verwendet die CPU-Referenz.

`train_batch_parallel` verarbeitet unabhängige Sequenzen mit der
angegebenen Worker-Anzahl und führt ihre Gradienten in Eingabereihenfolge
zusammen. Unterschiedliche Worker-Anzahlen reproduzieren denselben
Parallel-Batch aus demselben Checkpoint. Der sequenzielle Trainingspfad
verwendet bei stochastischen Zellen einen fortlaufenden Zufallsstrom.

Mit Cargo-Feature `checkpoint` stehen versionierte Trainingsarchive und
Inferenzexporte zur Verfügung. Beim Laden wird das gespeicherte Vokabular
übernommen. Trainingsdateien enthalten zusätzlich Optimizer und Phasenstand.
Die geladenen Modelle beginnen an einer Sequenzgrenze auf der CPU.

~~~bash
cargo run --features checkpoint -- save 10 training.nt model.nt
cargo run --features checkpoint -- resume training.nt 5 continued.nt
cargo run --features checkpoint -- generate model.nt 'nerva ' 40
~~~

Für kontinuierliche Inferenzmodelle ermöglicht
`--sample-seed` reproduzierbares Sampling. Ein deklaratives
Archiv lädt mit `--archived-readout` sein gespeichertes Readout,
auch bei Greedy-Ausgabe. Temperatur und Wiederholungsstrafe
sind beim Sampling optional. Die Strafe berücksichtigt
die letzten 24 Tokens. Ein abschließendes ASCII-Leerzeichen
kann beim ersten Subword-Token als Präfix dienen.

~~~bash
cargo run --release --features checkpoint -- generate model-with-context.nt \
  'the door opened slowly ' 64 --archived-readout --sample-seed=73 \
  --temperature=0.8 --repetition-penalty=1.4
~~~

`generate-stream` lädt ein Archiv einmal und liest je Zeile
einen Prompt von stdin. Jede Ausgabe ist eine einzelne
Rust-escaped Zeichenkette mit Prompt und Fortsetzung.
Jede Anfrage startet mit frischem Zustand und demselben
gegebenen Sampling-Seed. Leerzeichen am Promptende bleiben erhalten.

~~~bash
printf '%s\n' 'the door ' 'the river ' | \
  cargo run --release --features checkpoint -- generate-stream model-with-context.nt \
    64 --archived-readout --sample-seed=73 --temperature=0.8
~~~

Im Release-Build auf der CPU wurden je 20 Prosaprompts
mit 32 neuen Tokens verarbeitet. Ausgewiesen ist der
Median von drei Wiederholungen einschließlich Laden
und Prozessstart. Der Einzelmodus startete je Prompt
einen Prozess. Beide Modi lieferten dieselben Texte.

| Archiv, Seed 17 | 20 Einzelaufrufe | Ein Stream |
| --- | ---: | ---: |
| Attention | 1.075,6 ms | 421,1 ms |
| Delta-Gedächtnis | 1.092,4 ms | 429,0 ms |
| Mehrskalen-Gedächtnis | 1.073,3 ms | 404,2 ms |

Die Messung verwendet Sampling-Seed 73, Temperatur
0,8 und Wiederholungsstrafe 1,4. Der Stream verarbeitet
die Anfragen nacheinander.

Die CLI trainiert auf dem eingebauten Demo-Korpus. Für eigene Daten stehen
`save_training_file`, `load_training_file`, `export_model` und
`load_exported_model` als Bibliotheks-API bereit.

Für Inferenz kann `quantize_inference` Embedding und Readout-Matrix auf
INT8 mit einer Skala pro Zeile umstellen. Die lineare Projektion verwendet
die komprimierte Matrix direkt. Der wiederkehrende Backbone bleibt in
FP32. `quantization_report` vergleicht den Speicherbedarf dieser beiden
Matrizen. Die CLI erstellt einen kompakten Export aus einem FP32-Export.

~~~bash
cargo run --features checkpoint -- quantize model.nt model-int8.nt
cargo run --features checkpoint -- generate model-int8.nt 'nerva ' 40
~~~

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
| Neuronenanzahl | nach dem Pretraining fest | Wachstum ist in der Entwicklungsphase pro Batch zuschaltbar und budgetiert |
| Netzwerkstruktur | nach der Konsolidierung fest | Der Phasen-Scheduler fixiert die Topologie im Fine-Tuning |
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

## BPTT über Tokengrenzen

Beim kontinuierlichen Backbone kann
`train_batch_through_sequence` den Rückwärtspfad über die gesamte
Trainingssequenz verlängern. Jeder Token steuert seinen eigenen Verlust bei.
Der Rückwärtslauf addiert dazu die Gradienten späterer Tokens aus Aktivität
und langsamem Zustand. Dieser Modus hält alle Tapes einer Sequenz bis zum
Rückwärtslauf im Speicher. Die API für das tokenweise Training verarbeitet
ein Tape zur Zeit.

## Architekturbenchmark

Der [Kopierbenchmark](docs/benchmarks/architecture-copy.md) vergleicht den
kalibrierten zyklischen Tanh-Backbone und einen kleinen kausalen Transformer
bei nahezu gleicher Parameterzahl auf einem getrennten Testsplit. Er erfasst
Kreuzentropie, Verlust auf den Kopierpositionen und CPU-Durchsatz.

Der [Dokumentationspilot](docs/benchmarks/architecture-prose.md) ergänzt
einen zusammenhängenden Testabschnitt aus technischer Dokumentation und
vergleicht drei Parameterbudgets bei zwei Trainingslängen.

## Nächste Schritte

1. Antriebsschranke statt Gewichtsschranke: den Drive während des Trainings
   messen und begrenzen.
2. Skalierungsregeln für Schwellen, Lernraten und Routingfaktoren ableiten und
   in Lean prüfen.
3. Gedächtnisvarianten auf einem eigenen Validierungssplit vergleichen.
4. Architekturvergleich auf größere Korpora und Parameterbudgets ausweiten.
5. Vorwärtsgraph und zyklischen Graph bei gleicher Parameterzahl vergleichen.

`use_readout_normalization` kann die Standardzentrierung durch RMSNorm
oder LayerNorm aus dem Framework ersetzen. Die Auswahl gilt für
Training und Inferenz. Die optionale Normalisierung verwendet Gain 1
und keinen affinen Bias. Trainingsarchive und Inferenzexporte
speichern die Auswahl samt Epsilon.

Eine `AttentionReadout`-Konfiguration aktiviert kausale Attention
über ein begrenztes Fenster von Readout-Zeilen. Die optionale
RoPE-Positionierung erfordert eine gerade Readout-Breite. Über
`greedy_with_attention` und `predict_context_with_attention` lässt sich
dieser Inferenzpfad mit demselben trainierten Backbone ausprobieren.
Mit `train_batch_with_attention` kann derselbe Readout im
Sequenztraining verwendet werden. Die Attention-Konfiguration wird
je Trainingsaufruf oder Inferenzsitzung übergeben. Mit
`enable_trainable_attention_scales` erhält jede Readout-Dimension je
einen lernbaren Faktor für Query, Key und Value. Die Faktoren beginnen
bei 1 und übernehmen die Lernrate des Readouts. Trainingsarchive und
Inferenzexporte sichern diese Faktoren. Auch bei INT8-Exporten
bleiben die Faktoren in FP32.
Mit `enable_trainable_attention_relative_bias` lässt sich zusätzlich
oder separat ein lernbarer Score-Bias nach kausalem Abstand
aktivieren. Der erste Eintrag gilt für den aktuellen Token, der
letzte auch für alle größeren Abstände. Die Tabelle startet bei
null und wird mit der Readout-Lernrate trainiert. Trainingsarchive
und INT8-Inferenzexporte sichern die Tabelle in FP32 ab Formatversion 8.
`initialize_attention_relative_bias` akzeptiert eine explizite,
endliche Starttabelle für kontrollierte Experimente.
Beim Suffixtraining kann
`train_batch_with_attention_on_suffix_and_bias_rate` die
SGD-Lernrate der Tabelle für den jeweiligen Batch setzen. Die
Trainingsphase skaliert diese Rate wie die übrigen Lernraten.
`train_batch_with_attention_parallel` berechnet die Sequenzen mit
einer vorgegebenen Anzahl Worker und reduziert ihre Gradienten in
Eingabereihenfolge. Der Startindex 0 trainiert alle Token-Ziele.
Auf CUDA bündeln die Worker die Backbone-Übergänge aktiver
Sequenzen. Jede Sequenz behält ihren eigenen Attention- und
BPTT-Zustand.
Für lange Sequenzen hält
`train_batch_with_attention_checkpointed` jeweils nur das
Backbone-Protokoll eines Replay-Segments im Speicher.
Dieselbe Segmentlänge begrenzt die Zahl der gleichzeitig
aufgezeichneten Attention-Query-Zeilen. Die Attention
berücksichtigt frühere Keys und Values innerhalb des Fensters,
und rekurrente Gradienten passieren die Segmentgrenzen.

`TokenModel::from_network` kann einen bestehenden NERVA-Graphen mit
expliziten Eingabe- und Auslese-IDs als kontinuierlichen Backbone
übernehmen. Topologie und Synapsengewichte werden beim Import
beibehalten. Embedding und Readout werden neu initialisiert.

### Komprimierter Synapsenblock im Inferenzarchiv

Mit der Funktion `export_model_with_quantized_synapses` oder dem
CLI-Befehl `quantize-synapses` lässt sich ein Inferenzarchiv mit
INT8-Synapsenmagnituden schreiben.

~~~bash
cargo run --features checkpoint -- quantize-synapses model.nt model-synapses.nt
cargo run --features checkpoint -- generate model-synapses.nt 'nerva ' 8
~~~

Der Export lässt sich auf ein bereits mit `quantize` exportiertes
Modell anwenden, um zusätzlich Embedding und Readout in INT8 zu
speichern. Der Netzwerkgraph hält seine FP32-Magnituden.
Die iterative Laufzeit verwendet für ihre Kantenamplituden
einen INT8-Puffer, wenn er kleiner als der FP32-Puffer ist.
Die Aggregation rekonstruiert den einzelnen Wert erst bei
seiner Verwendung.
