# Fragen und Antworten im direkten neuronalen Graphen

`neural_dialog` ist ein Trainingsprogramm für überwachte Beispiele.
Es enthält kein vortrainiertes allgemeines Sprachmodell. Es trainiert
den vorhandenen NERVA-Graphen auf vollständigen Frage-Antwort-Folgen
und kann dessen Antworten selbständig fortsetzen.

Der [Überblick zum Lernfortschritt](learning.md) ordnet die Beispiele,
die kontrollierten Versuche und die Assistentenprüfung ein.

## Eine Regel im laufenden Netz ändern

Mit `chat` kann man einen eingefrorenen Graphen direkt im Terminal
ausprobieren. Die folgenden Befehle trainieren ein bewusst ausgewähltes
[kleines Beispiel](benchmarks/dialog-words-rule-lessons.md) mit
deutschen Anweisungen und den Buchstaben A bis F. Der Versuch braucht
Python 3.11 oder neuer und die CPU-Version von `neural_dialog`.
Das Trainingsskript legt das neue Verzeichnis selbst an.

~~~sh
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_word_rule_demo.py target/regel
target/release/examples/neural_dialog chat target/regel/model.nvt 2 --response-wait 1
~~~

Jede Eingabezeile löst eine Antwort aus. Für dieses Beispiel sind
Buchstabe und Punkt als Länge vorgegeben. Die vier deutschen
Anweisungen sind bekannt. Alle hier verwendeten gerichteten
Buchstabenpaare blieben mit ihren Umkehrungen beim Training ausgespart.

| Eingabe | Beobachtete Antwort |
| --- | --- |
| Gib den ersten Buchstaben aus. F C? | F. |
| A B? | A. |
| Lass den ersten Buchstaben aus. F C? | C. |
| A B? | B. |
| Lass den zweiten Buchstaben aus. A D? | A. |
| E F? | E. |
| Gib den zweiten Buchstaben aus. D E? | E. |
| C B? | B. |

Eine **Leerzeile** setzt das Gespräch zurück. Dateiende
beendet das Programm. Ein unbekanntes Zeichen bei einem eingeschränkten
Alphabet überspringt die ganze Zeile. Eingaben einschließlich
Leerzeichen werden unverändert verarbeitet. Der Zustand zwischen zwei
Eingaben umfasst auch die selbst erzeugten Tokens. Beim Warten auf die
nächste Zeile verstreicht keine simulierte Zeit.

Für UTF-8-Dialogmodelle erkennt `chat` die Antwortmarken aus dem
gespeicherten Tokenizer. Die Zahl hinter dem Modell begrenzt dann die
Antwortlänge einschließlich Abschluss. Bei einfachen Textmodellen
werden genau so viele Tokens ausgegeben. Die Zeitoptionen sind
optional und folgen der angegebenen Reihenfolge. `--prompt-wait`
betrifft nur Dialogmodelle. Auf GPU steht `--device 0` vor `chat`.

~~~text
chat MODELL.nvt GRENZE [--input-wait N] [--prompt-wait N] [--response-wait N] [--output-wait N]
~~~

Auf dem Entwicklungsrechner reproduzierte das Training ohne
Zwischenexport den ursprünglichen Graphen bytegenau in 91,4 Sekunden
(83,0 CPU-Sekunden, 50.352 KiB Prozessspitze). Die 232.320 Byte große
Modelldatei hatte SHA-256
`4c4f507acc000a13001fba1e4ab725d5982bb262498117a1d058aec5ebcd6062`.
Für die acht Zeilen oben lieferten CPU und CUDA dieselben Antworten.

Die Terminalfunktion verarbeitet nur die aktuelle Zeile und verwendet
die normale gierige Auswahl an allen Ausgabeneuronen. Das deutsche
Beispiel zeigt eine begrenzte erlernte Regel. Andere Formulierungen
oder ein anderer Trainingsstart können scheitern.

## Einen ersten Graphen trainieren

Vom Stammverzeichnis des Token-Repositories aus erzeugt dieser Versuch
kurze deutsche Fragen zur Wortposition. Wähle ein freies Verzeichnis.
Der erste Befehl erzeugt es bei Bedarf.

~~~sh
python3 -B docs/benchmarks/tools/dialog_position.py versuch
cargo build --locked --release --example neural_dialog --features checkpoint,cuda
programm=target/release/examples/neural_dialog
"$programm" --device 0 train versuch/train.tsv versuch/position.nvt 16 16 256 128 32 4 0.008 16451 plastic
"$programm" ask versuch/position.nvt 'Nenne das letzte Wort. Dose Sand' 8
python3 -B docs/benchmarks/tools/dialog_position.py versuch --model versuch/position.nvt
~~~

Für die CPU reichen `--features checkpoint` und der Aufruf ohne
`--device 0`. Bei CUDA zeichnet die GPU Vorwärtslauf und Ableitungen
auf. Die CPU führt unter anderem die strukturellen Eingriffe durch.
Die angegebene Frage ist ein Testfall. Der kleine Versuch kann
falsche Antworten liefern.

## Eigene Trainingsdaten

Eine Zeile pro Beispiel, UTF-8 ohne Kopfzeile. Frage und Antwort
trennt ein echter Tabulator. Innerhalb der Felder stehen `\n`, `\r`,
`\t` und `\\` für Zeilenumbruch, Wagenrücklauf, Tabulator und
Rückstrich. Vermeide identische Fragen in Training und Prüfung.
Jeder Aufruf von `train` beginnt mit einem neuen Graphen und
verweigert das Überschreiben des Ziels.

~~~text
train PAARE.tsv MODELL.nvt EPOCHEN BATCH MERGES KERN GRAD TAKTE LERNRATE SEED plastic|fixed [--temperature T] [--initial-memory FAKTOR] [--input-feedback ANZAHL] [--turns N[,N...] [--between-turns TAKTE]] [--cell-gate REKURRENT STROM BIAS] [--separate-spaces] [--lexicon INDIZES] [--prompt-merges GRENZEN] [--target-prefix LÄNGEN] [--writes SKALA BIAS AKTIVITÄT BETRAG ÜBEREINSTIMMUNG] [--background DATEI MAXIMUM [--cutpoints POSITIONEN]]
ask MODELL.nvt FRAGE MAXIMALE_ANZAHL_TOKENS
complete MODELL.nvt TEXT ANZAHL_TOKENS [--input-wait N] [--response-wait N] [--output-wait N]
~~~

| Argument | Bedeutung |
|---|---|
| EPOCHEN | Zahl vollständiger Durchgänge, zusammen mindestens vier Updates |
| BATCH | Maximale Zahl unabhängiger Folgen je Update |
| MERGES | Obergrenze für zusammengefügte Bytepaare im Trainingsvokabular |
| KERN | Anfängliche Zahl innerer Neuronen |
| GRAD | Kontakte pro Eingabe in den Kern und pro Ausgabe aus dem Kern |
| TAKTE | Positive Schrittzahl pro Token. Unter drei Schritten gelten Verzögerungen. |
| LERNRATE | Anfangsrate für die langfristige Optimierung |
| SEED | Reproduzierbare Initialisierung und Durchmischung |
| plastic | Lokale Oja-Regel, Neurogenese, neue Kontakte und Pruning gemäß Phase |
| fixed | Kontrollbedingung mit unveränderter Topologie und ohne lokale Oja-Regel |

## Laufzeit und Lernen

Der [Dialogtokenizer](../src/tokenizer/dialog.rs) ordnet jedes
UTF-8-Byte einem Basistoken zu. Häufige Wortteile aus dem Training
können weitere Tokens erhalten. Die beiden Ereignisse für Antwortbeginn
und Antwortende lassen sich durch Nutzereingaben nicht auslösen.
Der gespeicherte Graph enthält das Vokabular und beide Listen der
Port-IDs. Zu jedem Token gibt es ein eigenes Eingabe- und
Ausgabeneuron. Alle trainierbaren Verbindungen liegen im Graphen.

Die Folge besteht aus der Frage, einem Antwortbeginn, der Antwort und
einem Endereignis. Der Sprachverlust gewichtet nur die vorherzusagenden
Antworttokens einschließlich Ende. Die Ableitungen reichen durch die
Frage zurück. Die lokale Plastizität sieht auch die Frage. Es gibt
keine Rücksetzung am Antwortbeginn oder bei der Ausgabe. Jede
unabhängige Frage startet mit einem frischen Zustand. Ein
fehlender Abschluss nach der vorgegebenen Anzahl wird gemeldet.

Im ersten Viertel der Updates kann das Netz wachsen. Bei einem
Strukturschritt wählt das Framework unter anderem fehlende Kontakte
vom Kern zu den Ausgängen anhand zeitversetzter Aktivitätskovarianz.
Im zweiten Viertel endet die Neurogenese, Kontakte können bei
reduzierter Rate hinzukommen und schwache Verbindungen entfallen.
In der zweiten Hälfte ist die Topologie fest. Die drei
Lernratenfaktoren sind 1, 0,5 und 0,2. Der Export enthält eingefrorene
Langzeitparameter. Bei der Generierung bleiben die [lokal ausgelösten
synaptischen Spuren](../src/model/event_stream/activity.rs) aktiv.
Für den Start verwenden wir die [geprüfte Zellkonfiguration](benchmarks/direct-local-cell.md)
mit stärkerer positiver Übertragung. Die Eignung für Dialoge ist offen.

## Temperatur der Ausgabeneuronen

`--temperature T` legt eine gemeinsame positive Temperatur vor dem
Training fest. Ohne Option gilt weiterhin `0.02`. Für die Wahrscheinlichkeit
eines Tokens wird die Aktivität seines Ausgabeneurons durch T geteilt
und der Softmax über alle Ausgänge gebildet. Eine kleinere Temperatur
verstärkt die Unterschiede und verändert die Gradienten während des
Lernens. Bei unveränderten Aktivitäten bleibt die
[mathematische Reihenfolge der Wahrscheinlichkeiten](https://github.com/SirGator/NERVA_Math/blob/main/Token/Memory/DirectPorts.lean)
gleich. Das unterscheidet den Versuch von einer bloßen
[Kalibrierung nach dem Training](benchmarks/direct-calibration.md).

Die Temperatur wird mit den Gewichten exportiert. Beim Fortsetzen eines
Trainings muss derselbe Wert gesetzt sein. Das bisherige Standardformat
ohne Option bleibt lesbar. Die Temperatur eines zusätzlichen
`--contrast-prefix`-Verlusts bleibt ein eigener Parameter.

## Stapelauswertung

`batch MODELL.nvt` liest von der Standardeingabe zeilenweise das
Tokenlimit und die hexadezimal kodierten UTF-8-Bytes der Frage,
getrennt durch einen Tabulator. Es antwortet mit Abschlussgrund,
Präfixlänge, Anzahl erzeugter Tokens, Antwortbytes in Hex und einer
kommagetrennten Liste der Token-IDs. Auch das vorhergesagte Endereignis
zählt als Schritt. Ungültige UTF-8-Folgen oder ein unerwarteter
Antwortbeginn erhalten die Kennzeichnung `invalid`. Der getrennte
Modus `raw` verwendet die gleiche Stapelschnittstelle für Zeichen-
und Prosamodelle ohne Grenzsymbole.

Die [unabhängige Prüfung](benchmarks/assistant-protocol.md) ist vom
Übungsdatensatz getrennt. Zur Beurteilung einer neuen Einstellung
zuerst deren eigene Validierungsdaten verwenden.

## Verzögerung und Rückkopplung

Drei Schritte sind die früheste Möglichkeit, auf einen gerade
gewechselten Reiz unmittelbar zu antworten. Die Versuche mit
einem oder zwei Schritten prüfen die [Verzögerungsgrenze](https://github.com/SirGator/NERVA_Math/blob/7a22816/docs/answer-delay.md).
Bei der ersten Antwort kommt zum letzten Eingabetoken noch der
Antwortmarker hinzu. Die Option `--initial-memory` setzt den Startwert
der Eigenrückkopplung der anfänglichen Kernzellen zwischen 0 und 1.
Vorgabe ist 0,3. Der Startwert der Ports bleibt bei 0,3. Während des
Trainings können die Werte individuell weiterlernen.

Für die Rückkopplung verwenden wir zellweise AdamW. Für den
intrinsischen Versatz gilt standardmäßig SGD. `--bias-adam 1` wählt
auch für diesen Versatz den [vorhandenen AdamW-Optimierer](../src/model/cell_updates.rs).
Die positive Zahl ist der Faktor relativ zur Lernrate der aktuellen
Phase. Sie wird beim Fortsetzen eines Trainings geprüft. Am Format
des eingefrorenen Graphen ändert sich nichts.

## Reizabstände im Training

`--input-pauses uniform 2 1` setzt ab dem ersten Update genau zwei
Leertakte in jede Lücke zwischen Eingabereizen. Vier Ziffern und
ein Fragezeichen erhalten damit vier Pausen, insgesamt acht Takte.
Ein einzelner Reiz erhält keine Pause. Für dieselbe Taktung bei der
Ausgabe `--input-wait 2` vor den übrigen Zeitoptionen angeben.
Der Antwortmarker im Dialog zählt als letzter Eingabereiz.
Die Pausen vor der ersten Antwort und zwischen den Antwortzeichen
lassen sich weiterhin mit `--response-wait` und `--output-wait`
getrennt festlegen.

Mit `--input-pauses random 4 1909` fügt das Training ab einschließlich
Update 1.909 vier einzelne stille Takte zwischen den Eingabeereignissen
eines Beispiels ein. Die Stellen sind je Update neu verteilt.
`--input-pauses even 4 1909` verteilt dieselbe Zahl regelmäßig
über die Zwischenräume. Bei kurzen Eingaben erhält höchstens jeder
Zwischenraum einen stillen Takt. Der erste Reiz und die Zeitschritte
ab der ersten Antwort behalten ihre normale Dauer. Die zusätzliche
`--response-wait` vor der ersten Vorhersage bleibt unabhängig davon.

Bei `random`, `even` und `choose` erhalten gleich lange Eingaben
eines Batches dasselbe Zeitmuster.
Die Stichprobe hängt von Startwert, Updatenummer und Zahl der
Zwischenräume ab. Tokenidentitäten und Sollantworten gehen nicht in
die Ziehung ein. Beim Dialog zählt der Antwortmarker zur Eingabe,
auch etwaiger Hintergrund wird mitbehandelt. Das Netz läuft in jedem
stillen Takt einschließlich der lokalen synaptischen Dynamik weiter.
Die zusätzlichen Takte zählen weder als Trainingsziel noch als
Tokenübergang. Rechenkostenvergleiche müssen sie eigens berücksichtigen.
Der Trainingscheckpoint bindet alle drei Angaben. Bei der Generation
gilt die gewöhnliche Taktung. Für einen [Vergleich kontrollierter
Verschiebungen](benchmarks/dialog-words-rhythm.md) eignet sich `timeline`.

Für gezielte Vergleiche wählt `--input-pauses choose 0,3,5 1909`
ab Update 1.909 pro Batch entweder keine Pause (0) oder einen einzelnen
stillen Takt nach dem dritten oder fünften Eingabeereignis. In jedem
Block von drei Updates kommt jeder Listeneintrag genau einmal vor.
Die Reihenfolge innerhalb eines Blocks hängt nur von Startwert und
Blocknummer ab. Eine Liste mit Wiederholungen verändert die Häufigkeit.
Mindestens ein Eintrag muss ungleich null sein. Negative Stellen
zählen die Lücken vom Ende des Prompts. `--input-pauses choose 0,1,-1 1909`
wechselt zwischen dem normalen Takt, einer Pause nach dem ersten
und einer direkt vor dem letzten Eingabeereignis. Im Dialog zählt das
Ereignis für Antwortbeginn zum Prompt. Alle benannten Zwischenräume
müssen bei jedem betroffenen Beispiel existieren. Die folgenden
Ausgabetokens bleiben unverändert getaktet. Der Trainingszustand bindet
auch die genaue Reihenfolge der Liste, damit ein Neustart innerhalb
eines Blocks reproduzierbar ist.

Bei `--input-pauses within 0,3,-1 1909` verteilt sich dieselbe Liste
von Zeitmustern über die Beispiele **innerhalb** jedes Batches.
Bei 24 Beispielen und drei Einträgen erhalten jeweils acht Zeilen
ein Zeitmuster. Allgemein unterscheiden sich die Anzahlen pro
Listenindex um höchstens eins. Bei gleichbleibender Batchgröße
besucht jede Zeilenposition in einem Block von drei Updates jeden
Eintrag genau einmal. Auch die Zuordnung zu den Zeilen wird je
Block neu gemischt. Der Ablauf verwendet nur Startwert, Updatenummer,
Batchgröße und Liste. Die Zeilen können in aufeinanderfolgenden
Batches unterschiedliche Beispiele enthalten. Die Verteilung
garantiert daher keine gleiche Zahl von Pausen pro einzelner Frage.
Die Moduswahl ist im Trainingscheckpoint gebunden.

Bei `choose` und `within` kann die Liste zusätzlich die Dauer
in einzelnen neuronalen Takten angeben. Beispielsweise variiert
`--input-pauses within 0,2:4,2:8 1` ab dem ersten Update die Pause
nach dem zweiten Eingabeereignis zwischen null, vier und acht Takten.
`-1:3` legt drei freie Takte vor das letzte Eingabeereignis.
Ohne Dauer bleibt es bei einem Takt. Eine Null in der Positionsliste
ist immer ein Beispiel ohne Pause und darf keine Dauer enthalten.

Mit `--quiet-start 0,1,3 1` entwickelt sich der Graph vor dem ersten
Eingabereiz eines unabhängigen Trainingsbeispiels für null, einen
oder drei Takte ohne äußeren Reiz. Die letzte Zahl bezeichnet das
erste betroffene Update. Alle Beispiele im Batch erhalten denselben
Vorlauf. Eine eigene, reproduzierbar gemischte Folge deckt in jedem
Block alle Listeneinträge genau einmal ab. Mindestens ein Eintrag
muss positiv sein. `--quiet-start 2 1909` ergibt einen festen Vorlauf
von zwei Takten ab Update 1.909.

Die Option lässt sich mit `--input-pauses` und `--response-wait`
kombinieren. Der Vorlauf zählt zur entwicklungswirksamen Zeit und zum
Gradientenpfad. Er erzeugt weder einen Token noch ein zusätzliches
Lernziel. Die Werte werden beim Fortsetzen des Trainings geprüft. Die
normale Generierung bleibt unverändert. Für gezielte Tests mit Vorlauf
versteht `timeline` ein leeres erstes Textfeld. In der Bibliothek
übergibt `StimulusTiming { onset, gaps }` diese Zeitstruktur an
`NeuralTokenModel::train_activity_language_timed` auf CPU und CUDA.

## Erste Ergebnisse

[Wortposition und Verzögerung](benchmarks/dialog-position.md) sowie
[acht gemeinsam trainierte Aufgaben](benchmarks/dialog-practice.md)
enthalten die Auswertungen und reproduzierbare Trainingsaufrufe.

## Zustandsabhängige Aktualisierung

`--cell-gate -1 4 -0.5` aktiviert die vorhandene
[Zellregel im gemeinsamen Framework](https://github.com/SirGator/NERVA/blob/7f6a501/docs/research/cuda-activity.md).
Mit alter Aktivität x, aggregiertem Reiz z und drei gemeinsamen
Parametern gilt pro Zelle und Zeitschritt

~~~text
u = sigmoid(r x + a z + c)
y = (1 − u) x + u tanh(m x + z + b)
~~~

Die Parameter r, a und c starten bei den drei übergebenen Werten
und lernen mit der jeweiligen Graphlernrate per SGD.
`--cell-gate 0 0 0` beginnt bei halber Aktualisierung. Ohne diese
Option bleibt die volle Aktualisierung aktiv. Für Ein- und
Ausgabeneuronen gilt dieselbe Regel wie für innere Zellen.
Der lokale Freigabedetektor entscheidet weiterhin gesondert über
kurzfristige synaptische Spuren. Die zusätzliche Zeile der
integrierten Ströme pro Zeitschritt wird beim Training mit
aktiver Zellregel oder zweitem Zustand benötigt.

Der Trainingsbericht enthält bei aktivierter Regel die drei
gemeinsamen Koeffizienten zu jedem Messzeitpunkt. Für die
Fortsetzung der Optimierung dient der Trainingscheckpoint der
Bibliothek. Das Beispiel schreibt ein Inferenzmodell mit
eingefrorenen Koeffizienten.

## Rückkopplung zu den Eingabezellen

`--input-feedback 4` ordnet jeder Eingabezelle zum Start vier
verschiedene Neuronen aus dem Kern als Signalquellen zu. Das
[regionale Modell](../src/model/neural_token/regions.rs) verwendet den
vorhandenen Kontaktsammler des Frameworks. Bei V Eingängen und K
Rückverbindungen pro Eingang werden genau V × K Kontakte aus dem Budget
Kern → Kern in die Projektion Kern → Eingang verlegt. K darf die
Kernbreite und V × K das Budget der inneren Kontakte nicht übersteigen.
Ohne Option bleibt die bisherige Topologie erhalten. Die positiven und
negativen Einflüsse ergeben sich aus den Quellneuronen. Der Reiz eines
Tokens trifft weiterhin ausschließlich sein eigenes Eingabeneuron.
Die zusätzlichen Pfade wirken mit der gleichen Dynamik wie die übrigen
Synapsen. Weiteres Strukturlernen kann die Verteilung verändern.
Für `--resume` ist dieselbe Wahl erforderlich.

Für den Vergleich auf einem eingefrorenen Modell kann unmittelbar nach
dem Modellpfad `--block-contacts feedback` stehen. Ein frischer Versuch
sperrt alle aktiven amplitudenübertragenden Kontakte aus dem Kern
zu den Eingabezellen. `--block-contacts core:17` sperrt ebenso viele
zufällig ausgewählte Kontakte innerhalb des Kerns mit Startwert 17.
Ohne Rückverbindungen oder mit zu wenigen Kontrollkontakten für den
Vergleich gibt es eine Fehlermeldung. Die Sperre gilt für diese Sitzung
und verändert keine Datei. Die Modi `timeline`, `population`,
`population-dialog`, `batch` und `raw` unterstützen die Diagnose.

Die bisherige [Einzelzellmessung](#zeitverhalten-der-eingabezellen)
ignoriert eingehende Ströme. Steht in der Spalte `incoming` eine
positive Zahl, muss der Vergleich mit der Aktivität im vollständigen
Netzwerk diese Rückkopplung berücksichtigen.

## Lernen und Eingriff an Eingabezellen

`--shared-input memory` beim Training belässt den Gedächtnisfaktor
aller Eingabezellen beim gemeinsamen Wert 0,3. `--shared-input bias`
belässt ihren intrinsischen Bias bei null. `--shared-input both`
kombiniert beides. Ohne die Option lernen die Eingabezellen beide
Werte individuell. In allen Fällen bleiben die Zellaktivität, die
gemeinsame Update-Regel und die ausgehenden Synapsen erhalten.
Die internen Zellen und Ausgabezellen lernen weiterhin ihre eigenen
Faktoren. Bei `--resume` muss dieselbe Auswahl verwendet werden.

Für eine isolierte Messung an einem regulär trainierten Graphen
kann `raw` oder `batch` direkt nach dem Dateinamen beispielsweise
`--probe-input memory 8,11` erhalten. Nur die beiden Eingabezellen zu
den Token-IDs 8 und 11 verwenden dann den gemeinsamen Gedächtniswert.
Alternativ gelten auch hier `bias` und `both`. Die Messung erfolgt in
einer frischen Kopie und verändert das Modell auf der Platte nicht.
Die IDs müssen eindeutig und vorhanden sein und müssen noch die
betreffenden individuellen Parameter besitzen. `--response-wait`
folgt hinter dem Eingriff. [Erste Ergebnisse](benchmarks/dialog-words-input-ablation.md).

## Zeitverhalten der Eingabezellen

`neural_dialog input-pulse MODELL.nvt 3` betrachtet jede Eingabezelle
einzeln am CPU-Modell. Die Zahl am Ende ist die Anzahl stiller Takte
vor dem Reiz. Nach dieser Vorlaufzeit erhält die Zelle einmal die
gespeicherte Eingabestärke für eine Tokenperiode und während der
anderen Periode keinen Reiz. `old` bezeichnet den Endwert bei Reiz
in der ersten Periode, `fresh` den bei Reiz in der zweiten. Alle
Läufe verwenden den vorhandenen Zellübergang samt optionalem langsamem
Zustand. Stochastische Zellen werden abgelehnt.

Die Ausgabe enthält pro Port die stabile Zell-ID, Anzahl eingehender
Kanten, Takte, Reizstärke, Gedächtnisfaktor und Bias. Die letzten
sechs Spalten zeigen die gleiche Rechnung mit gemeinsamer
Gedächtniskomponente, gemeinsamem Bias und beiden gemeinsamen Werten.
Dabei entfällt jeweils die zellspezifische Abweichung. Diese
isolierte Rechnung kann die tatsächlichen Zellwerte genau vorhersagen,
wenn es keine eingehenden Kanten und keine weiteren Reize an diesem
Port gibt. [Prüfung an den dreisilbigen Namen](benchmarks/dialog-words-pulses.md).

Mit `input-pulse MODELL.nvt 3 --three` folgen auf die acht Metadatenfelder
die drei Endwerte `early`, `middle` und `late`. Die Zelle wird genau
einmal in der ersten, zweiten oder dritten von drei Perioden gereizt.
Alle drei Werte verwenden die individuellen Parameter.
[Reihenfolge bei wechselndem Takt](benchmarks/dialog-words-order-spacing.md).

## Langsamer Zustand einer Zelle

Mit `--slow-state 0.95 0.05 -0.75` aktiviert man den zweiten
Zustand des [Frameworks](https://github.com/SirGator/NERVA/blob/f2d7326/docs/research/cuda-slow-cell.md).
Die drei Werte initialisieren die gemeinsame Retention, den
Eingangsgewinn und die Kopplung an den Aktivierungskandidaten.
Auch ohne `--cell-gate` ist die Option nutzbar.

~~~
s' = retention s + gain z
y  = (1 − u) x + u tanh(m x + z + b + coupling s')
~~~

Der Eingang für `u` bleibt unverändert. Die Freisetzung der
synaptischen Spuren folgt weiterhin der Aktivitätsänderung. Die
drei gemeinsamen Koeffizienten lernen per SGD. Nach jedem Update
begrenzen wir die Retention im direkten Modell auf [0,1]. Der
Eingangsgewinn und die Kopplung sind davon unabhängig.
Die [Schranke für vertauschte Reize](https://github.com/SirGator/NERVA_Math/blob/491bb9a/docs/slow-cell.md)
setzt zusätzlich einen Eingangsgewinn von eins minus Retention
und gleiche spätere Ströme voraus. Sie ist keine allgemeine
Leistungsgarantie.

Sowohl CPU als auch GPU differenzieren durch den langsamen Zustand.
Seine Speicherung wächst bei der Generierung mit der Zellzahl um
vier Bytes je Zelle. Für das Training wird je internem Schritt eine
weitere Zustandsreihe benötigt. Der Verlauf führt drei zusätzliche
Spalten. Bei `--resume` sind dieselben drei Startwerte anzugeben.
Der fertige Graph enthält die gelernten Werte und startet jeden
unabhängigen Dialog im Ruhezustand.

Optional begrenzt `--slow-drift 0.02` beim Training die gemeinsame
Änderung der drei Werte. Ausgehend von den bisherigen Parametern
$\rho,\beta,\gamma$ und einem Vorschlag $\sigma,b,c$ prüft das
[Framework](https://github.com/SirGator/NERVA/blob/196e200/src/core/continuous/drift.rs)

$$
\frac{|\sigma-\rho|\,|\beta\gamma|/(1-\rho)+|bc-\beta\gamma|}{1-\sigma}\le D.
$$

Hier ist $D=0{,}02$ ein Versuchsparameter. Überschreitet der Schritt die
Grenze, wird seine Länge bis zur Einhaltung wiederholt halbiert.
Diese Option setzt `--slow-state` mit Retention unter eins voraus.
Der [Beweis](https://github.com/SirGator/NERVA_Math/blob/fa3e172/docs/slow-drift.md)
gilt für identische begrenzte Eingangsströme und Ruhestart.
Die rückgekoppelten Ströme können sich beim Lernen verändern.
Die Begrenzung greift nach der Gradientenberechnung und betrifft
ausschließlich die drei gemeinsamen Werte. Der Trainingsstand bindet
die Grenze für eine spätere Fortsetzung. Zur Generierung genügen die
eingefrorenen Parameter.

Mit `--fine-slow-drift 0.02` gilt dieselbe Schranke ausschließlich in
der Feinabstimmung. Die vor dem jeweiligen Schritt aktive Phase
entscheidet. Entwicklung und Stabilisierung bleiben unverändert.
Eine Retention von genau eins beim Eintritt in die Feinabstimmung
liegt außerhalb der Voraussetzung. In diesem Fall bricht das Training
mit einer Fehlermeldung ab. Die beiden Optionen schließen einander
aus. Die gewählte Phase ist zusammen mit dem Grenzwert an den
Trainingsstand gebunden.

## Wortgrenzen bei der Kodierung

Die ursprüngliche Bytepaar-Regel kann ein vorangehendes Leerzeichen
mit einem Wort zusammenfassen. Dadurch können der Name in einer
Frage und der gleiche Name am Anfang der Antwort unterschiedliche
Token-IDs haben. `--separate-spaces` hält das Leerzeichen beim
Vokabulartraining getrennt. Das gleiche Wort verwendet dann an
beiden Stellen dieselben IDs. Das kann die Zahl der Schritte erhöhen
und die Menge der tatsächlich genutzten Tokens ändern. Alle Bytes
einschließlich der Leerzeichen bleiben exakt rekonstruierbar.
Die gespeicherten Zusammenführungen reichen zur Dekodierung aus.

## Ein gemeinsamer Wortschatz für unterschiedliche Trainingssätze

Bei einem Datenvergleich können sich schon die Zuordnungen von Wörtern
zu Eingangsneuronen verschieben. Mit `--lexicon INDIZES` wählt man
für die Teilwortbildung ausschließlich Zeilen aus derselben
Trainingsdatei. Pro Zeile der Indexdatei steht eine Zeilennummer,
beginnend mit null, streng aufsteigend. Die Datei enthält mindestens
einen Index. Der Pfad ist relativ zur Datei der Trainingspaare.

Für zwei Versuche mit identischen Fragen und Antworten auf den
Zeilen 0, 3 und 7 und beliebigen anderen Zeilen genügt zum Beispiel

~~~sh
printf '%s\n' 0 3 7 > versuch/wortschatz.txt
"$programm" corpus versuch/train.tsv 256 --separate-spaces --lexicon wortschatz.txt
~~~

Dieselben Optionen gelten bei `train`. `corpus` zählt und `train`
verarbeitet weiterhin sämtliche Zeilen entsprechend dem Lernplan.
Die Wahl der Indizes wird an den Trainingsstand gebunden.
Die Generierung verwendet wie bisher die eingefrorenen Zuordnungen.
Sie benötigt die Indexdatei und die Trainingspaare nicht.

## Welche Ausgaben wurden im Training verlangt?

`corpus PAARE MERGES [--separate-spaces|--alphabet SYMBOLE] [--lexicon INDIZES] [--prompt-merges GRENZEN] [--target-prefix LÄNGEN] [--encode]` berechnet vor dem
Training dieselbe Tokenzerlegung aus den Frage-Antwort-Paaren. Der
Befehl zählt jede Zeile einmal. Er benötigt weder GPU noch
Modellgewichte. Bei einem individuellen Wiederholungsplan gibt er die
Häufigkeiten in der Grunddatei an. Eine Zeile pro Port enthält

1. die numerische ID,
2. die Zahl der Vorkommen in Fragen einschließlich Antwortmarke,
3. die Zahl der positiven Zielpositionen einschließlich Stopp,
4. den Tokeninhalt als Hex-Bytes, leer für die beiden Protokollereignisse.

Mit `--encode` folgt nach der Zeile `--` für jede zusätzliche Eingabe
von der Standardeingabe eine Folge von IDs. Diese Texte sind
hexadezimal kodiert und beeinflussen die Zerlegung des Trainings
nicht. [`dialog_coverage.py`](benchmarks/tools/dialog_coverage.py)
prüft zusätzlich alle möglichen Zerlegungen eines Worts in schon
einmal positiv trainierte Tokeninhalte.

~~~sh
python3 -B docs/benchmarks/tools/dialog_coverage.py \
  versuch/train.tsv 256 beispiel name wert --binary "$programm"
~~~

Der Auswerter nimmt standardmäßig `--separate-spaces` an. Für
zusammengefasste Leerzeichen ist `--join-space` erforderlich.
Fehlende positive Ziele sind ein Hinweis auf die Trainingsverteilung.
Der Ausgaberaum enthält nach wie vor jedes Byte. Auch Ausgabeneuronen
ohne positives Ziel erhalten bei der Softmax-Optimierung Gradienten.

## Getrennte Diagnosen

Das [Experiment mit Zellregel](benchmarks/dialog-gate.md) misst
vollständige Antworten. Der [Kontrastversuch](benchmarks/dialog-contrast.md)
nutzt zusätzlich den separaten Befehl `probe`. Dort wird ein Teil der
richtigen Antwort vorgegeben, um eine einzelne Entscheidung gezielt
zu untersuchen. `ask` und `batch` erzeugen weiterhin alles selbst.

`teacher` beobachtet alle Entscheidungen einer Referenzantwort. Jede
Eingabezeile enthält Modus, Frage und Antwort, getrennt durch Tabulatoren.
Frage und Antwort sind hexadezimal kodierte UTF-8-Bytes. Der erste
Ausgabewert zählt die Tokens der Frage einschließlich Antwortmarke.
Für jedes Antworttoken und abschließend das Endsignal folgt eine
Spalte `Ziel-ID,beste-ID,Rang,NLL,Abstand`. Der Rang ist eins plus die
Zahl echt größerer Logits. NLL ist der negative natürliche Logarithmus
der Zielwahrscheinlichkeit. Der Abstand misst das größte Logit minus
Ziellogit. Die Wahl der besten ID bei Gleichstand entspricht `ask`.
Die Option `teacher dialog.nvt --signals` ergänzt pro Entscheidung
die Aktivität der Zielzelle und die der stärksten Ausgabezelle
vor der gemeinsamen Temperaturskalierung.

`teacher dialog.nvt --diagnose-slow R G C` verwendet eine frische
Kopie des eingefrorenen Modells. Nur in dieser Kopie werden die
gemeinsame Retention, Eingangsverstärkung und Kopplung des
vorhandenen langsamen Zustands ersetzt. Alle Werte müssen endlich
sein und R im Intervall [0,1] liegen. Modelle ohne diesen Zustand
werden abgelehnt. `--signals` kann nach den drei Werten folgen.
Die Option ist ausschließlich für `teacher` vorgesehen. Sie dient
dazu, die Wirkung einzelner Parameteränderungen bei identischen
Gewichten und Aufgaben zu prüfen.

~~~sh
printf 'intact\t416263\t31393930\n' | "$bin" teacher dialog.nvt
~~~

Der Modus `intact` lässt den Zustand vor der Antwortmarke unverändert.
`cells` löscht die synaptischen Spuren, `traces` die Zellaktivität und
`empty` beides. Erst nach der Messung erhält der Graph jeweils das
richtige Token als nächsten Reiz. Ab der zweiten Entscheidung messen
wir also bedingt auf den richtigen Anfang. Das ist eine Diagnose des
eingefrorenen Graphen ohne Training.

## Empfindlichkeit des letzten Antwortfehlers

Mit `gradient` lässt sich für ein eingefrorenes Netz messen, wie sich
der Fehler **einer** Entscheidung ändert, wenn ein früherer Reiz
minimal variiert wird. Dazu gehören die normale Frage, eine zweite
Frage mit derselben Tokenanzahl und zwei mögliche Antworten. Alle
vier Spalten sind durch Tabs getrennte hexadezimale UTF-8-Bytes.

~~~sh
# ab gegenüber ba, Ziel 12 und Alternative 13
printf '6162\t6261\t3132\t3133\n' | "$bin" gradient dialog.nvt
~~~

Nur die erste Frage, die Antwortmarke und der gemeinsame Anfang
der beiden Antworten gelangen als Reiz in den Graphen. Gemessen
wird die Kreuzentropie des ersten verschiedenen Tokens der ersten
Antwort. Wenn diese mit dem gemeinsamen Anfang endet, ist das
Stoppzeichen das Ziel. Die zweite Frage bestimmt lediglich die
Richtung, in der wir die Wirkung des Eingabestroms untersuchen.

Die ersten vier Felder der Ausgabe enthalten die Länge der ersten
Frage einschließlich Antwortmarke, die Länge des gemeinsamen
Antwortanfangs, die Ziel-ID und den Verlust. Anschließend folgt pro
Eingabeereignis ein Feld `id,alternative,h,s,slow,amplitude,wechsel`.

* `h` ist die L2-Norm des Gradienten an den Zellaktivitäten beim
  letzten Schritt des Ereignisses einschließlich der Wirkung auf die
  gleichzeitigen synaptischen Schreibvorgänge.
* `s` ist die L2-Norm am synaptischen Zustand nach dem Schreiben.
* `slow` ist die L2-Norm am weitergegebenen langsamen Zellzustand,
  wenn die gegenwärtige Aktivität festgehalten wird. Das letzte
  Ereignis hat keine späteren Schritte. Dort sind `s` und `slow` null.
* `amplitude` ist die vorzeichenbehaftete Ableitung nach der
  Reizstärke an diesem einzelnen Vorkommen. Alle Schritte desselben
  Reizes werden aufsummiert.
* `wechsel` ist die Ableitung bei einem Anteil null in Richtung des
  alternativen Reizes mit derselben Gesamtstärke. Bei gleicher
  Port-ID ist dieser Wert exakt null.

`NeuralTokenInference::final_sensitivities` verwendet die existierende
Rückwärtsrechnung mit einer einzigen Zielentscheidung. Sie hält die
diskreten Schreibzeitpunkte und aktiven Pfade fest. Große Änderungen
können diese Annahme verletzen. Der Vergleich mit dem tatsächlich
vertauschten Reiz bleibt erforderlich. Wenn ein laufender Gradient
den Betrag 2⁶⁰ erreicht, werden die gemeinsam weitergereichten
Ableitungen um diesen Faktor verkleinert. Die Ausgabe rechnet in
FP64 auf die ursprünglichen Einheiten zurück. Beim Training bleibt
die Rechnung unverändert.

Der Diagnosemodus läuft auf der CPU und zeichnet die Trajektorie
für die Ableitungen auf. Seine Kosten wachsen mit der Eingabelänge.
Ein gewöhnlicher Dialog führt diese Aufzeichnung nicht aus. Das
Netz beginnt jede Prüfzeile in Ruhe und behält seine festen Gewichte.

## Schreibparameter und Kontrolle der Vorgeschichte

`--writes 0.65 -0.5 12 9 8` entspricht den bisherigen Einstellungen.
Die fünf Werte steuern die Stärke und die vier gemeinsamen Koeffizienten
der [lokalen Schreibentscheidung](benchmarks/dialog-writes.md).
Bei abweichenden Werten schreibt `train` die Signatur `NVTDYNA1` und
die fünf `f32`-Werte in Little-Endian vor das bisherige Graphenarchiv.
`ask` und `batch` verwenden die archivierte Regel. Bestehende
Graphen bleiben unverändert lesbar und die bisherige Standardregel
benötigt keinen zusätzlichen Header.

`history` verzweigt einen diagnostischen Lauf nach einem vorgegebenen
Störtext. `activity` misst die beteiligten Zellen und Spuren auf der
CPU vor einer möglichen Frage. Nur diese beiden Diagnosemodi erlauben
abweichende Schreibparameter an einem eingefrorenen Modell. Das
[Protokoll](benchmarks/dialog-history.md) beschreibt die Eingriffe.

## Kurze Fragen mit zusätzlichem Hintergrund trainieren

`--background background.txt 32` liest eine UTF-8-Datei mit einem
unabhängigen Dokument pro Zeile. Relative Pfade beziehen sich auf das
Verzeichnis der Frage-Antwort-Datei. Die maximale Länge muss mindestens
16 und durch acht teilbar sein. In jedem vollständigen Block von acht
Updates beginnen vier direkt mit den Fragen. Je eines erhält ein
Achtel, ein Viertel, die Hälfte oder das ganze Maximum an zusätzlichen
Tokens pro Beispiel. Die Auswahl der Ausschnitte erfolgt unabhängig
von der Aufgabenreihenfolge und endet mit einem Zeilenumbruch.
Alle Ausschnitte sind gültiges UTF-8.

Diese Tokens werden wie die übrige Frage verarbeitet und erhalten kein
direktes Vorhersageziel. Das Modell lernt aus den Antworten über die
ganze zeitliche Folge. Das Trainingsvokabular bleibt unabhängig vom
Hintergrund. Bei der Generierung wird keine Hintergrunddatei benötigt.
Der [Versuchsplan](benchmarks/dialog-background-protocol.md) beschreibt
die Kontrollen. Die [Ergebnisse](benchmarks/dialog-background.md) trennen
Robustheit gegen einen Vorspann von der [Nutzung früherer Angaben](benchmarks/dialog-interruption.md).

Mit `--cutpoints offsets.txt` lässt sich für jedes Trainingsbeispiel
festlegen, wo der zusätzliche Text eingefügt werden darf. Die Datei
enthält pro Frage eine Zeile mit der Zahl der UTF-8-Bytes vor der
Einfügestelle. Null bedeutet ganz vorne. Das Programm lehnt Schnitte
innerhalb von Zeichen, Wortteiltokens und nach dem Fragetext ab.
Die ursprünglichen Tokens und Zielgewichte bleiben in ihrer Reihenfolge
erhalten. Auswahl und Länge des Zusatztextes sind von den Positionen
unabhängig. Das [Vergleichsexperiment](benchmarks/dialog-cutpoints-protocol.md)
verschiebt nur bei ausgewählten Trainingsfragen die Position. Die
[Auswertung](benchmarks/dialog-cutpoints.md) enthält die Ergebnisse je Abstand.

## Die Auswahl der Beispiele über die Zeit verändern

`--lessons plan.txt` liest eine Zeile pro Epoche. Jede Zeile enthält
einen oder mehrere durch Leerraum getrennte Bereiche `START..ENDE`.
Die Zählung beginnt bei 0 und die Obergrenze ist ausgeschlossen.
Die Datei liegt relativ zur Trainingsdatei. Dieses Beispiel nimmt
vier Fragen mit Batchgröße zwei an.

~~~text
0..2 0..2
2..4 2..4
0..4
0..4
~~~

Die ersten beiden Fragen erscheinen in der ersten Epoche je zweimal,
die übrigen Fragen in der zweiten Epoche je zweimal. Die letzten
beiden Epochen enthalten alle vier Fragen. Wie bisher werden die
ausgewählten Indizes gemischt und nach Länge gebündelt. Die Reihenfolge
der Bereiche innerhalb einer Zeile erzwingt keine direkte Abfolge der
Fragen. Jede Frage bleibt ein eigener kontinuierlicher Strom.

Alle Zeilen der Trainingsdatei müssen mindestens einmal vorkommen.
Der Wortschatz wird einmal aus der gesamten Trainingsdatei erstellt,
unabhängig von Wiederholungen im Plan. Somit sind auch Wörter späterer
Lektionen von Anfang an darstellbar. Der Aufbau der Tokenports und die
Initialisierung bleiben vergleichbar. Die drei Phasen richten sich
nach der Summe der tatsächlichen Updates einschließlich des letzten
eventuell kleineren Batches jeder Epoche. Unterschiedlich große
Epochen können deshalb die Lage der Phasenübergänge verschieben.

Der Trainingsstand bindet die Bereiche einschließlich ihrer Reihenfolge
und Wiederholungen. Bei der Wiederaufnahme prüft das Programm zusätzlich
die Zahl der Updates bis zum Ende der letzten vollständigen Epoche.
Der [Test](../examples/neural_dialog/snapshot.rs) vergleicht den Export
bei wechselnder Datenmenge, Zusatztexten und Zelloptimierung nach einem
Neustart bytegenau. Ohne Plan bleiben Auswahl und bisherige
Prüfsummen für die Wiederaufnahme erhalten.

## Die letzten Lernschritte einzeln prüfen

Die normale Verlustkurve mittelt über mehrere Batches. Jede
Vorhersage entsteht vor dem entsprechenden Update. Gerade das
allerletzte Update kann die freie Ausgabe verändern, ohne dass
dies in der Kurve sichtbar wird.

Mit `--inspect-tail 2 auslauf` beim Training erhält man im neuen
Verzeichnis `auslauf` die drei eingefrorenen Graphen vor, zwischen
und nach den beiden letzten Updates. Die Zahl im Namen
`step-00000018.nvt` ist die Anzahl bereits ausgeführter Updates.
`updates.tsv` nennt das Update, die Epoche, die Anzahl gewichteter
Ziele, den mittleren Verlust des Batches vor der Änderung und die
gemeinsamen Zellparameter danach. Leere Felder bezeichnen deaktivierte
Mechanismen. Die Datei enthält keine Eingabe- oder Antworttexte.

Die Beobachtung funktioniert auch mit `--resume`. K muss positiv
sein und darf die verbleibende Anzahl Updates nicht übersteigen.
Ein vorzeitiges Ende über `--stop-at` ist damit unvereinbar. Es
entstehen K + 1 zusätzliche Modelldateien. Für große Graphen die
entsprechende Plattenkapazität berücksichtigen. Der
[Regressionstest](../examples/neural_dialog/snapshot.rs) vergleicht den
letzten Stand bytegenau mit dem ununterbrochenen Lauf ohne Beobachtung.

## Längeres Training unterbrechen und wiederaufnehmen

`--save-every 2 verzeichnis` erzeugt nach jeder zweiten und nach der
letzten vollständigen Epoche einen eigenen Trainingsstand. Mit
`--stop-at 3` hält das Programm zusätzlich nach Epoche 3 an und
sichert diese, auch wenn sie außerhalb des Intervalls liegt. Ein
vorzeitiger Stopp erzeugt noch keinen eingefrorenen Export. Beispiel
für die CPU ab vier Trainingspaaren in `fragen.tsv`.

~~~sh
bin=target/release/examples/neural_dialog
set -- train fragen.tsv dialog.nvt 8 4 64 48 16 3 0.008 16459 plastic \
  --initial-memory 0.65 --cell-gate -1 4 -0.5 --writes 0.65 -0.5 12 -6 -12 \
  --separate-spaces --save-every 2 staende
"$bin" "$@" --stop-at 3 > anfang.tsv
"$bin" "$@" --resume staende/epoch-000003.nvs > fortsetzung.tsv
"$bin" freeze staende/epoch-000003.nvs nach-epoche-drei.nvt
~~~

`freeze` prüft die Integrität eines beliebigen Zwischenstands und
exportiert dessen eingefrorenen Graphen mit der damaligen
Tokenisierung und Schreibregel. Dafür genügen die `.nvs` und ein
neuer Dateiname. Es gibt keinen Lernschritt. Die Ausgabe lässt sich
mit `batch` und `ask` wie der Endstand verwenden.

Bei CUDA steht `--device 0` jeweils vor `"$@"`. Die Gesamtzahl der
geplanten Epochen bleibt beim Fortsetzen gleich. Ein vorhandener
Endstand lässt sich mit `--resume` unter einem neuen Ausgabepfad
erneut als `.nvt` exportieren. Die Berichte jeder Ausführung besitzen
eine eigene Kopfzeile. Schrittzahlen, Verlustfenster, Strukturzähler,
Lernziele und Übergänge laufen weiter.

* Eine `.nvs` enthält Graph, Optimierer, Lernphase, Tokenreihenfolge,
  Trainingsparameter, Zähler und beide Zufallsfolgen. Die ursprünglichen
  Textdateien werden wieder benötigt. Eine SHA-256-Prüfsumme bindet die
  geordneten Frage-Antwort-Paare, die tatsächlichen Einfügepositionen,
  die kodierten Hintergrundtexte und die Ausschnittgröße. Die
  wiederhergestellte Tokenisierung muss exakt übereinstimmen.
* Jeder Stand wird im gleichen Verzeichnis fertig geschrieben,
  synchronisiert und erst dann als harter Link veröffentlicht. Das
  Dateisystem muss dies unterstützen. Ein vorhandener Stand bleibt
  erhalten. Bei einem Abbruch mitten in einer Epoche startet man
  vom letzten abgeschlossenen Stand. Die Integritätsprüfung erkennt
  beschädigte Dateien. Für das Laden nur eigene oder vertrauenswürdige
  Stände verwenden.
* Die `.nvt` für Antworten bleibt separat. Sie enthält weder Trainings-
  noch Optimiererfortschritt. Die Sitzungen besitzen weiterhin ihre
  eigene laufende Aktivität und kurzfristige synaptische Dynamik.

[Tests](../examples/neural_dialog/snapshot.rs) prüfen zwei
Unterbrechungen bei aktiver Strukturentwicklung und wechselnden
Zusatztexten. Der eingefrorene Export bleibt je Backend bytegleich
zum durchgehenden Lauf. In einer zusätzlichen CUDA-Prüfung mit
37 Paaren, acht Epochen, 80 Updates, 12.776 Übergängen und Stopp nach
Epoche 3 stimmen Export und sämtliche Kurvenwerte außer der Laufzeit
auch mit dem älteren Programm aus `4cc9334` überein. Das prüft die
Wiederaufnahme auf derselben Maschine. Ein Wechsel zwischen Geräten
oder Programmversionen kann Rundungsunterschiede verursachen.

## Synapsenwerte gemeinsam lesen

`--cuda-interleave` verwendet beim Training mit `--device 0` die
[gemeinsame Kantenanordnung](https://github.com/SirGator/NERVA/blob/966a514/docs/research/cuda-activity.md)
für 8, 16, 32 oder 64 zeitgleich aufgezeichnete Folgen. Andere
Gruppengrößen verwenden die bisherige Anordnung. Bei `--turns 4`
und 64 Fragen im Batch entstehen zum Beispiel 16 Folgen. Bei
unterschiedlich langen Folgen bestimmt `--cuda-pad`, welche davon
die GPU zusammenfasst. Der Export und die laufende Generierung
behalten ihr Format. Die Ausführungsoption kann sich bei einer
Fortsetzung ändern. Der [erste Vergleich](benchmarks/dialog-interleave.md)
und die [Prüfung aller vier Größen](benchmarks/dialog-interleave-widths.md)
vergleichen Lernverlauf, Export, Rechenzeit und Speicherverbrauch.

`--device 0 profile MODEL.nvt TRAIN.tsv ROUNDS [BATCH]` stellt ein
einzelnes festes Trainingspaket nach. `ROUNDS` muss ein positives
Vielfaches von vier sein. Ohne `BATCH` werden 32 Folgen verwendet.

## Unterschiedlich lange Beispiele gemeinsam auf der GPU rechnen

Mit `--device 0` vor `train` und `--cuda-pad 128` am Ende des
Trainingsaufrufs kann die GPU zwischen zwei aufeinanderfolgenden
Beispielen bis zu 128 Perioden Längenunterschied ausgleichen. Die
Grenze gilt über die **gesamte Gruppe** innerhalb des Batches.
Der Standardwert null bündelt wie bisher nur gleich lange Folgen.

Die Reihenfolge bleibt gleich. Nach dem letzten Ziel eines kürzeren
Beispiels folgen interne Schritte ohne Reiz. Sie haben keine
Ausgabeableitung, erzeugen weder lokale Gewichtsänderungen noch
Kandidaten für neue Verbindungen und zählen nicht als Lernschritte.
Der nächste Strom beginnt unabhängig. Echte Pausen innerhalb eines
Beispiels und unbewertete Teile der Frage bleiben lernwirksam.
Für unbewertete Übergänge entfällt die Softmax-Berechnung auf der CPU,
sofern kein zusätzliches Kontrastziel anliegt.

Die Option verwendet die [begrenzten Aufnahmen im Framework](https://github.com/SirGator/NERVA/blob/8818f9e/docs/research/cuda-activity.md).
Jeder Batch bewirkt genau einen Optimiererschritt. Die Rückrechnung
summiert Gradienten weiterhin getrennt für aufeinanderfolgende
Beispiele derselben Länge. Das erhält die Gruppierung der
Gleitkommasummen des Standardlaufs. Die Obergrenze und das
Summenverfahren sind Teil der Prüfsumme des Trainingsstands.

Bei älteren Ständen mit positivem `--cuda-pad` aus `5c5e01a` muss man
für eine identische Fortsetzung die damalige Programmversion nutzen.
`freeze` kann auch diese Stände auslesen. Stände ohne Auffüllung
bleiben mit `--resume` kompatibel. Größere gemeinsame Aufnahmen
benötigen zusätzlichen Grafikspeicher. Bei knappen Ressourcen zuerst
die Batchgröße oder die zulässige Erweiterung reduzieren.

Der [CUDA-Test](https://github.com/SirGator/NERVA/blob/6dfdff7/tests/cuda_activity.rs) des Frameworks und
[die Sprachtests](../src/model/fast_training/language/resident.rs)
prüfen den Umgang mit Masken und lokaler Plastizität. In der
Sprachprüfung mit fünf Folgen, elf echten Übergängen und Grenzen
von 0, 1 und 3 lag die größte absolute Abweichung gegenüber der CPU
über die gemessenen Verlustwerte, Zellparameter, Kantengewichte und
Momente bei 1,49 · 10⁻⁸. Die [Zeitmessung an ganzen Absätzen](benchmarks/german-padding.md)
vergleicht Durchsatz, Speicher und Identität der Exporte.

## Pausen im direkten Training

`NeuralTokenModel::train_activity_language_paused` erhält pro Folge
eine Liste von Wartezeiten. Der Eintrag an Index `i` ist die Anzahl
freier Netzwerktakte nach dem Reiz für `sequence[i]` und vor der
Beobachtung für `sequence[i+1]`. Beispielsweise bedeutet `[0, 6, 0]`
bei `AB1A` sechs freie Takte zwischen B und dem Auswahlreiz 1. Mit
Zielgewichten `[0, 0, 1]` ist nur das abschließende A überwacht.
Die Pause hat weder ein Token noch ein Lernziel. Der Rückwärtslauf,
die lokalen Lernregeln und das Entwicklungsbudget erfassen diese
Takte. Bei der Generierung entspricht jeder davon einem Aufruf von
`tick_without_input()`. Eine reine Nullliste führt denselben Code
wie das reguläre Training aus.

Auf der GPU zeichnen Durchläufe mit Pausen die Ausgänge in jedem
Takt auf. Das steigert den temporären Speicherbedarf im Training.
Die Beispiele werden in ihrer Reihenfolge mit höchstens einer
Reizdauer Füllung gruppiert. Die normale Inferenz speichert dafür
keinen Verlauf. Siehe [Versuchsplan](benchmarks/dialog-roles-silence-protocol.md).

## Lernstufen mit kleinen Alphabeten

Bei `train ... --alphabet 'ABCDEF12?|.' --ordered` und `MERGES=0`
bekommt jedes Zeichen einen festen Eingangs- und Ausgangsport in der
angegebenen Reihenfolge. `--ordered` hält die Reihenfolge der Übungsfälle
fest und kann auch unabhängig vom Alphabet verwendet werden. Mit
`--alphabet` entfällt jedes automatische Frage-, Antwort- oder Endezeichen.
Die Spalten in der Trainingsdatei geben den zusammenhängenden
Zeichenstrom und die überwachten Positionen vor. `AB?` und `AB.`
bilden zum Beispiel den Strom `AB?AB.`. Nur die letzten drei Zeichen
sind Lernziele. Für die freie Ausgabe dient `complete` mit direkt
eingegebenem Text oder `raw` für Stapel. `timeline` misst die Wirkung
von Pausen. Außerhalb des Alphabets liegende Zeichen führen bei
`complete` zu einem Fehler. Ein Punkt ist ein gewöhnliches Zeichen.
Das Modell erzeugt genau die angeforderte Anzahl an Tokens. Ein
abschließendes Leerzeichen in der Eingabe zählt als Reiz.

Ein positiver Wert von `MERGES` begrenzt die Zahl zusätzlicher Portpaare.
Die vorhandene BPE-Zerlegung lernt häufige Zeichenfolgen innerhalb
alphabetischer Wörter. Leerzeichen, Zahlen und Satzzeichen behalten
eigene Ports. Das Alphabet muss auch seltene Zeichen abdecken und darf
kein Zeichen doppelt enthalten. `--separate-spaces` entfällt. Jede
Spalte wird für sich zerlegt. Bei der Generierung bekommt der Graph die
von ihm ausgegebenen IDs direkt wieder als Eingabe.

`--lexicon INDIZES` beschränkt die Herleitung der Wortteile auf
ausgewählte Trainingszeilen. Alle Zeilen bleiben im Trainingsplan.
Das gilt auch bei `corpus` für die Messung der tatsächlich stimulierten
Ports und der Zielhäufigkeiten. `--encode` zeigt die Zerlegung eigener
Proben. Die Zeilennummern beginnen bei null und müssen streng steigen.
Eine vorhandene ID mit null beobachteten Eingaben ist kein Beleg dafür,
dass das Netz den zugehörigen Reiz bereits kennt.

~~~sh
ziel=$(mktemp -d)
printf 'AB?\tAB.\nBA?\tBA.\nAA?\tAA.\nBB?\tBB.\n' > "$ziel/train.tsv"
printf '0\n1\n' > "$ziel/wortteile"
# ABBA? und AA? als UTF-8 in Hexdarstellung
printf '414242413f\n41413f\n' | target/release/examples/neural_dialog \
  corpus "$ziel/train.tsv" 2 --alphabet 'AB?.' --lexicon wortteile --encode
~~~

Die beiden Proben ergeben `4,5,2` und `0,0,2`. Auch bei Fortsetzung
des Trainings aus einem Snapshot bleiben Reihenfolge, Basiszeichen und
Auswahl der Wortschatzzeilen gebunden.

### Dasselbe Wort in verschiedener Zerlegung üben

Mit `--prompt-merges GRENZEN` erhält jede ursprüngliche Zeile der
Trainingsdatei eine eigene Obergrenze für die Eingabe. Die Datei enthält
je Zeile eine ganze Zahl von null bis einschließlich `MERGES`. Sie liegt
wie die Wortschatzdatei relativ zur Trainingsdatei. Die Zahl legt fest,
wie viele der **ersten** BPE-Regeln das Programm auf den gesamten
Fragetext anwendet. Bei null bleiben nur Grundzeichen bzw. Bytes übrig.
Mehrfach verwendete Zeilen behalten ihre Grenze. Für verschiedene
Zerlegungen desselben Textes kann man ihn in mehreren Zeilen aufführen.
Die Lerndaten für die BPE-Regeln ändern sich durch die Grenzen nicht.

~~~sh
ziel=$(mktemp -d)
printf 'Hase\tHase\nHase\tHase\n' > "$ziel/train.tsv"
printf '0\n3\n' > "$ziel/grenzen"
printf '48617365\n' | target/release/examples/neural_dialog \
  corpus "$ziel/train.tsv" 3 --alphabet Hase --prompt-merges grenzen --encode
~~~

Jedes Grundzeichen kommt damit einmal als Eingabe vor, der Wortport
einmal als Eingabe und zweimal als Ziel. Die Ausgabe hinter `--`
zeigt die reguläre Zerlegung für die Inferenz. Die Antwort verwendet
stets den vollständigen Wortschatz. Die Zuordnung der IDs und die
eindeutige Dekodierung bleiben erhalten. Es gibt keinen zusätzlichen
Hinweis an den Graphen. Hintergrundtext nutzt seine reguläre Zerlegung,
ein Einfügepunkt muss zur jeweiligen Zerlegung der Frage passen.

Die Grenzen sind Teil des Trainingsplans. `--resume` prüft ihren
Inhalt, die eingefrorene Inferenz benötigt diese Datei nicht. Der
Standard ohne Plan bleibt unverändert.

### Zunächst nur den Antwortanfang üben

`--target-prefix LÄNGEN` begrenzt die tatsächlich durchlaufenen Ziele
im Training. Die Datei enthält pro ursprünglicher TSV-Zeile entweder
`*` für die vollständige Folge oder eine positive Anzahl kodierter
Zieltokens. Die Zahl darf die verfügbare Länge nicht überschreiten.
Ein Dialog hat als letztes Ziel ein Endezeichen. Bei einer kürzeren
Übung entfällt es mit dem übrigen Rest. Der Graph lernt so auch bei
einer Teilantwort keine künstliche Stoppstelle. Der Modus `--alphabet`
behält seine Folge ohne Endezeichen.

~~~sh
ziel=$(mktemp -d)
printf 'A\txy\nA\txy\nA\txy\n' > "$ziel/train.tsv"
printf '1\n2\n*\n' > "$ziel/laengen"
target/release/examples/neural_dialog corpus "$ziel/train.tsv" 0 \
  --target-prefix laengen | awk '$1 == 0 || $1 == 1 || $1 == 122 || $1 == 123'
~~~

Die drei Zeilen üben `x` dreimal, `y` zweimal und das Endezeichen
einmal. Insbesondere kann ein Token mehrere Zeichen oder ein einzelnes
Byte enthalten. Das Limit bezieht sich auf die Tokenfolge. Die BPE-
Regeln entstehen wie bisher aus dem vollständigen Text der für den
Wortschatz zugelassenen Zeilen. Das muss bei der Bewertung der
Datenmenge berücksichtigt werden.

Wie die Eingabegrenzen gelten die Längen vor dem Mischen und vor der
Auswahl der Lektionen. Um das Ziel schrittweise zu verlängern, dieselbe
Zeile mit unterschiedlichen Längen wiederholen und die Blöcke über
`--lessons` auswählen. `corpus` zählt nur durchlaufene Ziele je Zeile.
`--resume` bindet die gewählten Längen an den Snapshot. Die freie
Generierung nutzt weiterhin alle Ausgabeports und benötigt keinen
Lehrplan.

### Aktivität der einzelnen Zellen

`population MODELL.nvt` und `population-dialog MODELL.nvt` protokollieren
auf der CPU den gesamten Graphen, auch die internen Zellen. Pro Zeile stehen
drei durch Tabulatoren getrennte Felder auf der Standardeingabe. Auf die
UTF-8-Folge in Hex folgen eine Pausenangabe und die Anzahl stiller Takte
am Ende. `-` überspringt die Pause. `n` fügt einen stillen Takt nach n
vollständigen Eingabeperioden ein, `n:k` fügt k stille Takte ein.
Bei `0:3` läuft das Netz schon drei Takte vor dem ersten Reiz.
Eine Liste wie `0:3,4,9:2` fügt zusätzlich einen Takt nach dem vierten
Token und zwei nach dem neunten ein. Die Positionen müssen streng steigen.
Sie zählen nur Tokens, unabhängig von früheren Pausen. Die Dialogvariante
schließt das Antwortsignal in die Eingabefolge ein. Jede Zeile beginnt
in einem frischen Sequenzzustand. Mit `--probe-write-scale 0` lässt sich
die Bildung kurzfristiger Spuren im eingefrorenen Netz ausschalten.

Die Ausgabe beginnt mit je einer Zeile `cell ID Gruppe Port` in
Ausführungsreihenfolge. Interne Zellen tragen als Port `-`. Danach nennt
`contact Eingabeport Ziel-ID Amplitude` die aktiven amplitudenführenden
Verbindungen ab Eingabezellen mit ihrem vorzeichenbehafteten Grundgewicht.
Der tatsächliche Strom hängt zusätzlich von Aktivität, Weiterleitung und
synaptischem Zustand ab. Nach `--` folgt pro Anfrage eine Zeile mit der
Taktzahl und den Aktivitäten in Reihenfolge der `cell`-Zeilen. Diese
Beobachtung greift weder in die Gewichte noch in die Tokenwahl ein.

### Zellgruppen im Gegenversuch

`transfer MODELL.nvt` für reine Tokenfolgen und `transfer-dialog MODELL.nvt`
für Dialogfragen vergleichen zwei Vorgeschichten A und B auf demselben
eingefrorenen Graphen auf der CPU oder mit `--device 0` auf CUDA.
Beide Zweige beginnen an einem gemeinsamen gespeicherten Zeitpunkt.
Jede Eingabezeile beginnt mit vier durch Tabulatoren
getrennten Feldern. Zuerst kommen A, B und die gemeinsame Fortsetzung als
hexadezimales UTF-8. Danach folgt die Zahl stiller Takte vor der ersten
Antwort. Beim Dialog folgt auf die Fortsetzung automatisch das
Antwortereignis. Beide Anfänge müssen gleich viele Tokens enthalten.
Ein Schnitt innerhalb eines zusammengeführten Tokens ist unzulässig.

Optional folgen zwei weitere Tabulatorfelder. Die beiden ganzen Zahlen
geben für A und B getrennt an, nach wie vielen vollständigen Tokenperioden
im jeweiligen Anfang genau ein stiller Takt eingefügt wird. Dabei bedeutet
0 vor dem ersten Token und die Länge des Anfangs direkt vor dem Transfer.
Die Schreibweise `n:k` legt auch hier die Dauer in Takten fest. Wie
bei `population` sind mehrere Pausen pro Feld möglich. Über die
gesamte Liste müssen die Zweige gleich viele stille Takte erhalten.
`4,9,14` und `3:3` erlauben etwa drei getrennte Antwortpausen
in A und eine einzige längere Pause in B. Mit `0:2` und
`2:2` etwa läuft A zwei Takte vor dem ersten Token, B hat nach dem
zweiten Token zwei stille Takte. Beide Zweige bleiben gleich lang.

Standardmäßig enthalten die 16 Ausgabezeilen pro Versuch Takt, Maske und
die vollständigen Logits in Portreihenfolge. Mit `--generate LIMIT` hinter
dem Modellpfad erzeugt jeder Verlauf stattdessen eine eigene Fortsetzung.
Der Takt vor der ersten Auswahl und die Maske stehen vor den üblichen
fünf Antwortfeldern von `batch`. Die Länge der Eingabe zählt die ganze
Vorgeschichte, die gemeinsame Fortsetzung und bei Dialogen das
Antwortereignis. Der Graph erhält jedes selbst gewählte Token unmittelbar
als nächsten Reiz. Jedes gesetzte Bit wählt B für eine Gruppe.

| Wert | Zustand aus B |
|---:|---|
| 1 | Eingabezellen |
| 2 | Innere Zellen |
| 4 | Ausgabezellen |
| 8 | Übriger Zustand, darunter Synapsenspuren und lokale Freisetzungshistorien |

`0` und `15` ergeben die beiden unvermischten Verläufe. Bei einem
Zelltransfer wechseln aktueller Aktivitätswert und gegebenenfalls der
langsame Zustand. Auf der CPU wechselt auch der vorangehende Zellwert,
auf der GPU wird der entsprechende Arbeitspuffer vor dem nächsten Lesen
neu beschrieben. Das Routing hängt von der kombinierten Aktivität ab. Die
[gemeinsame Runtime](https://github.com/SirGator/NERVA/blob/40d006b/docs/research/cell-transfer.md)
prüft die zeitliche Ausrichtung. Der Test erzeugt gezielt Mischzustände,
die bei natürlicher Eingabe unerreichbar sein können. Er gehört allein
zur Diagnose. Bei normaler Generierung werden keine Vergleichsverläufe
gespeichert.

Ein abschließendes Tabulatorfeld `single` wählt gezielte Zellwechsel.
Die Ausgabe beginnt dann mit den vier Kontrollmasken `0`, `15`, `2` und
`13` für beide unvermischten Verläufe und den vollständigen Austausch
der internen Zellen in beiden Richtungen. Danach folgt in
Ausführungsreihenfolge ein Zeilenpaar pro interner Zelle. `a/ID`
ersetzt diese Zelle in A durch ihren Zustand aus B, `b/ID` arbeitet
umgekehrt. Die ID ist die stabile Neuronenkennung aus `population`.
Die Kontrolle mit Tauschen der ganzen Gruppe erlaubt Wechselwirkungen
zwischen mehreren ersetzten Zellen. Ihre Wirkung muss sich daher nicht
aus den Einzelwirkungen addieren.

Das Abschlussfeld `sets=22,25/25,27,41` prüft zwei vorgegebene Gruppen
nach denselben vier Kontrollzeilen. Die Kennungen müssen interne
Neuronen des geladenen Modells bezeichnen. Innerhalb einer Gruppe
sind sie eindeutig, zwischen Gruppen darf es Überschneidungen geben.
`a/set/0` und `b/set/0` tauschen die Zellen 22 und 25 gemeinsam,
`a/set/1` und `b/set/1` die zweite Gruppe. Der Rest des Zustands wird
vor jedem einzelnen Eingriff aus dem jeweiligen Originalverlauf
wiederhergestellt. Die beiden Listen von Pausen können auch hier
direkt vor dem Abschlussfeld stehen. Eine [Messreihe zur Regelkorrektur](benchmarks/dialog-words-rule-order.md)
vergleicht Zellen nach ihrer Aktivität bei einer bestätigten Anweisung
mit zufällig ausgewählten Gruppen gleicher Größe.

### Beispiel für neue Namen

Das [Beispiel mit neuen Namen](benchmarks/dialog-words-german.md)
lässt sich ohne Modell-Download nachtrainieren. Es nutzt die
Zeichenzuordnung, enthält keine Antwortliste zur Laufzeit und stellt
dem Graphen die beiden Rollen in vertauschter Reihenfolge vor.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint
programm=target/release/examples/neural_dialog
ziel=$(mktemp -d)
python3 -B docs/benchmarks/tools/dialog_word_demo.py names "$ziel/namen" --train
"$programm" complete "$ziel/namen/model.nvt" 'AB1|BA2?AB' 2 --response-wait 2
"$programm" complete "$ziel/namen/model.nvt" 'AB2|BA1?AB' 2 --response-wait 2
~~~

`--ordered` lässt die angegebene Reihenfolge der Trainingszeilen
oder der mit `--lessons` ausgewählten Bereiche unverändert. Ohne
diese Option mischt und gruppiert der Trainer nach Länge. Beide
Varianten unterstützen dieselben Phasen, Exporte und Wiederaufnahmen.
Siehe [Versuchsplan zu unbekannten Namen](benchmarks/dialog-words-protocol.md).

## Mehrere Dialogrunden ohne Neustart

`train ... --ordered --turns 2` verbindet jeweils zwei aufeinanderfolgende
Frage-Antwort-Zeilen zu einem durchgehenden Verlauf. Beide Antworten
werden trainiert. Der Gradient der späteren Antwort erreicht auch die
frühere Runde. Es gibt keinen Zustandswechsel durch den Versuchsleiter
zwischen den Zeilen. Während des Trainings ist das letzte Zielzeichen
der ersten Runde die nächste Eingabe. Im Dialogformat ist dies `END`.
Die Vorhersage des ersten Tokens der folgenden Frage bekommt Gewicht
null. Beim freien Lauf gelangt stattdessen das tatsächlich gewählte
Zeichen zurück ins Netz.

`--turns N` erwartet mindestens zwei Runden. Batchgröße und Zeilenzahl
jeder Epoche müssen durch N teilbar sein. Bei `--lessons` zählt die
zusammengesetzte Reihenfolge einer Epoche. Ohne `--ordered` werden
die Runden erst nach dem üblichen Mischen und Sortieren verbunden.
Die Anzahl der Updates und der regulären Zielgewichte bleibt gleich.
Je Gruppe kommen N−1 Übergänge hinzu. Mit `--ordered` und
`--contrast-prefix` lassen sich auch zwei Verläufe paarweise vergleichen.
Auf CPU und GPU gilt derselbe Verlauf. Eine Wiederaufnahme prüft
Rundenzahl und Abstand.

Mit `--turns 1,4,4,2` durchlaufen die Updates einen festen Zyklus.
Das erste Update verarbeitet jede Zeile einzeln, die beiden folgenden
gruppieren jeweils vier Zeilen, das vierte gruppiert zwei. Dann beginnt
der Zyklus von vorn. Eine 1 ist innerhalb einer solchen Mischung
erlaubt. Mindestens eine Gruppengröße muss größer als 1 sein.
Alle Größen müssen die Batchgröße und die Zeilenzahl jeder Epoche
teilen. Der Zähler läuft über Epochen- und Phasengrenzen weiter.
Ein Checkpoint bindet die ganze Folge einschließlich ihrer Reihenfolge.
Bei einer Wiederaufnahme bestimmt die Zahl abgeschlossener Updates
die nächste Gruppengröße. Die Gruppierung ist eine Eigenschaft des
Trainingsmaterials. Sie fügt dem neuronalen Netz keine Steuerzeichen
hinzu.

`--quiet-start` gilt für den gesamten Verlauf einmal. `--input-pauses`,
`--response-wait` und `--output-wait` gelten pro Runde. Mit
`--turns 2 --between-turns 4` liegen nach Verarbeitung des letzten
Antworttokens vier stille Takte vor der zweiten Frage. Der Standard
ist null. Hintergrundreize bleiben jeder Zeile einzeln zugeordnet.

Bei `batch` und `raw` setzt `--carry` die nächste Zeile im selben Netz
fort. Eine Leerzeile beginnt ein neues Gespräch. Ohne `--carry` ist
jede Frage unabhängig. Die Option und ein optionales
`--between-turns N` stehen vor den üblichen Zeitangaben. Diese
Einstellung wird bei der Inferenz getrennt vom Training gewählt.

~~~sh
printf '2\t41423f4142\n2\t41423f4241\n' |
  neural_dialog raw vergleich.nvt --carry --between-turns 4 --response-wait 2
~~~

Das Beispiel stellt `AB?AB` und anschließend `AB?BA`. Die Antwortlänge
beträgt jeweils zwei Zeichen. Man kann den Erfolg beider Fragen getrennt
prüfen und zugleich erkennen, ob die zweite von der ersten beeinflusst wird.

## Zwei Antworten gemeinsam trainieren

Mit `train ... --ordered --contrast-prefix 2 4 1` erhalten zwei aufeinanderfolgende
Beispiele zusätzlich eine gemeinsame Lernaufgabe. Das Netz soll bei beiden
Fragen in Summe den zugehörigen Zielzeichen höhere Logits geben als bei einer
Vertauschung dieser Zeichen. Die drei Zahlen sind die maximale Anzahl
verglichener Antwortpositionen, das ganzzahlige Gewicht und die Temperatur
dieser Zusatzaufgabe. Alle drei müssen positiv sein.

Für eine Antwortposition mit Ziel a in Zeile 1 und b in Zeile 2 gilt

~~~text
D = (z1[a] − z1[b]) + (z2[b] − z2[a])
Zusatzverlust = Gewicht × log(1 + exp(−D / Temperatur))
~~~

Das sind die gewöhnlichen Ausgabelogits. Der Vergleich zählt nur überwachte
Positionen und verwendet in jeder Zeile den eigenen Beobachtungszeitpunkt.
Gleiche Ziele verbrauchen eine Position ohne Zusatzverlust. Überzählige Ziele
der längeren Antwort tragen nur zum normalen Sprachverlust bei. Ein positives
D allein garantiert weder beide richtigen Entscheidungen noch einen Sieg
gegen die anderen Ausgabeneuronen.

Der Standard `--contrast-loss assignment` entspricht dieser Summe.
Mit `--contrast-loss separate` bewertet der Trainer die beiden
Vorsprünge einzeln. Eine sichere erste Antwort kann so das
[Signal einer falschen zweiten Antwort](benchmarks/dialog-words-serial-margins.md)
weniger leicht verdecken. Für $x=(z_1[a]-z_1[b])/T$ und
$y=(z_2[b]-z_2[a])/T$ mit Vergleichstemperatur $T$ gilt

~~~text
p(t) = log(1 + exp(−t))
Zusatzverlust = Gewicht × (p(2x) + p(2y)) / 2
~~~

Bei $x=y$ stimmen Verlust und beide Ableitungen mit dem Standard
überein. Für $y\le 0$ erhält der zweite Vorsprung vor Gewichtung
und Normierung einen Ableitungsbetrag von mindestens 0,5.
[Herleitung und Lean-Prüfung](https://github.com/SirGator/NERVA_Math/blob/48fc58d/docs/response-margins.md).

Beide Verfahren zählen je Unterschied genau einmal das gewählte
Zusatzgewicht. Diese Option setzt `--contrast-prefix` voraus.
`train_activity_language_response_pairs_with_loss` nimmt dafür als
letzten Parameter `ResponsePairLoss::Assignment` oder
`ResponsePairLoss::Separate`. Die Wahl ist an den Trainingsstand
gebunden. Alte Stände lassen sich im Standardmodus fortsetzen.
Der exportierte Graph erhält keine zusätzliche Ausgabefunktion.

Ohne `--turns` und ohne explizite Paarung halten gerade Batchgröße und `--ordered` die Paare zusammen.
Die Trainingsdatei muss eine gerade Zahl von Beispielen enthalten. Alle
Grenzen in `--lessons` liegen zwischen Paaren.

Bei `--ordered --turns 2 --contrast-prefix 1 2 1` bilden vier Zeilen
ein Paar von Verläufen. Zeile eins und zwei sind das erste Gespräch,
Zeile drei und vier das zweite. Verglichen wird das erste Zieltoken von
Zeile eins mit dem von Zeile drei und das von Zeile zwei mit dem von
Zeile vier. Eine längere erste Antwort verschiebt den zweiten Vergleich
nicht. Bei der Standardpaarung müssen für N Runden die Batchgröße und die zusammengesetzte
Zeilenzahl jeder Epoche durch 2N teilbar sein. Das gilt auch für jeden
Eintrag eines gemischten Zyklus.

Die Methode `train_activity_language_turn_responses` erkennt jede
zusammenhängende Folge positiver Zielgewichte als eine Antwort.
Mindestens ein Übergang mit Gewicht null trennt die Antworten.
Die Anzahl der Antworten muss in beiden Verläufen gleich und positiv
sein. `train_activity_language_responses` behält für Einzelantworten
die bisherige Zählung über Lücken in der Maske hinweg bei.

Bei CUDA müssen beide Verläufe eines Paars in dieselbe
Aufzeichnung passen. Die zulässige Zeitdifferenz steuert `--cuda-pad`.
Auf der CPU durchläuft das Training beteiligte Präfixe einmal zusätzlich.
Diese Wiederholung beeinflusst weder die Entwicklungszeit noch das lokale
Lernen. Der GPU-Pfad verwendet die bereits gemessenen Ausgaben.

`train_objective` ersetzt hier `train_nll` und bezeichnet die Summe beider
Verluste geteilt durch `interval_mass`. Diese Masse enthält die beobachteten
Zielgewichte des Berichtsintervalls und einmal das Zusatzgewicht je aktivem
Vergleich. `targets` zählt weiterhin nur reguläre Ziele seit Trainingsbeginn.
Ein Trainingscheckpoint bindet alle drei Einstellungen an die Wiederaufnahme.
Das eingefrorene Modell erhält weder die zweite Vergleichsfolge
noch zusätzliche Information über die Zielzeichen.

### Vergleichspartner wechseln und die Datenreihenfolge beibehalten

`--contrast-order` legt ausschließlich die Paare der Zusatzaufgabe fest.
Die Abfolge der Trajektorien im Batch, die Reihenfolge der Gradientenbeiträge
und die Reihenfolge der lokalen Beobachtungen bleiben erhalten. Die
Lernsignale und die daraus entstehenden Netze dürfen sich unterscheiden.
Die Option setzt `--ordered` und `--contrast-prefix` voraus.

~~~sh
--ordered --contrast-prefix 1 1 1 --contrast-order 2@0,3,2,1/0,1,2,3
~~~

Jede Liste ist eine Permutation der Indizes ab null und enthält eine
gerade Anzahl von Einträgen. Im Beispiel vergleicht das Netz für zwei
Updates (0,3) und (2,1) in jedem Viererblock. Im dritten Update sind es
(0,1) und (2,3). Danach beginnt der Zyklus von vorn. Ohne `N@` gilt die
Liste einen Schritt lang. `--contrast-order 0,1` entspricht der bisherigen
Paarung. Für einen Anordnungsversuch auf der GPU empfiehlt es sich, die
Listenbreite für alle Bedingungen gleich zu halten. So bleiben auch die
Grenzen der gemeinsamen Aufzeichnungen vergleichbar.

Bei `--turns` zählt ein ganzes Gespräch als ein Eintrag. Geprüft werden
die tatsächlich gebildeten Batches jeder Epoche einschließlich kürzerer
letzter Batches. Jede Liste muss den betreffenden Batch ohne Rest
aufteilen. Auf der GPU muss der ganze Block innerhalb von `--cuda-pad`
aufgezeichnet werden können. Auch der Zyklus ist an den Trainingsstand
gebunden. Die Wiederaufnahme verwendet die absolute Zahl abgeschlossener
Updates. Die Bibliotheksmethode `train_activity_language_response_pairs`
nimmt je Update die Indizes als Slice entgegen. Am eingefrorenen Graphen
ändert sich das Dateiformat nicht.

## Zeit vor und während der Antwort

`--response-wait N` fügt nach dem vollständigen Prompt genau einmal
`N` freie Netzwerktakte ein. `train` setzt sie vor die erste
überwachte Entscheidung. Bei `ask`, `complete`, `raw` und `batch` steht die
Option nach den Eingabeoptionen. Der Abstand zwischen späteren
Entscheidungen bleibt gleich. Ein Beispiel mit einer zusätzlichen Zeiteinheit ist
`neural_dialog ask modell.nvt 'Frage' 32 --response-wait 1`.

Mit `--output-wait K` läuft der Graph nach jedem zurückgespeisten
Ausgabetoken noch K Takte ohne äußeren Reiz, bevor er die nächste
Entscheidung trifft. Die Dauer der Eingabereize bleibt unverändert.
Nach dem letzten Token der Generation folgen keine weiteren Pausen.
Beide Zeitangaben sind auch bei `probe` und `teacher` verfügbar.
Ein Beispiel für zwei Takte vor der ersten und je einen zusätzlichen
Takt vor jeder Folgeentscheidung ist
`neural_dialog ask modell.nvt 'Frage' 32 --response-wait 2 --output-wait 1`.
Bei der Inferenz steht `--output-wait` als letzte Option.

Bei `train` zählt `--output-wait` auch vor der Entscheidung über
das Ende einer Antwort. Bei N positiven Zielpositionen einer
zusammenhängenden Antwort lernt das Netz über K(N−1) zusätzliche
Takte. Jede Antwort beginnt mit dem ursprünglichen Eingabetakt,
gegebenenfalls ergänzt um `--response-wait`. Beide Wartezeiten sind
im Trainingscheckpoint gebunden. Bei der Inferenz mit einer
`.nvt`-Datei sind sie ausdrücklich anzugeben, sonst gelten null Takte.

`--input-wait N` lässt die Dynamik zwischen zwei Eingabereizen um N
Takte ohne äußeres Signal weiterlaufen. Die Option gilt für `chat`,
`ask`, `complete`, `batch`, `raw`, `probe` und `teacher`. Sie steht vor den anderen
Zeitoptionen. Ein Prompt aus L Ereignissen erhält genau L−1 solcher
Zwischenräume, auch bei aufeinanderfolgenden identischen Zeichen.
Der Beginn der Antwort ist bei Dialogmodellen das letzte
Eingabeereignis. Eine zusätzliche Pause vor diesem Ereignis addiert sich
zum letzten Zwischenraum. Bei jedem neuen Prompt beginnt die Zählung
von vorn. Der neuronale Zustand bleibt bei `chat` und `--carry` erhalten.
Bei `probe` und `teacher` liegt ein möglicher diagnostischer Eingriff
nach dem letzten Zwischenraum, unmittelbar vor dem Antwortmarker.

Für einen Takt Reiz und einen Takt ohne Reiz pro Eingabe- und
Ausgabeereignis lässt sich bei höchstens vier Zwischenräumen im
Trainingsprompt ein Takt je Token mit `--input-pauses even 4 1
--response-wait 1 --output-wait 1` trainieren. Die passende Inferenz nutzt
`--input-wait 1 --response-wait 1 --output-wait 1`. Die Obergrenze im
Training muss alle vorkommenden Zwischenräume abdecken, wenn die Abstände
in beiden Betriebsarten gleich sein sollen.

Bei Dialogmodellen kann `ask` oder `batch` zusätzlich
`--prompt-wait N` vor `--response-wait M` erhalten. Diese N
freien Takte liegen zwischen dem letzten Textreiz und dem internen
Ereignis für Antwortbeginn. Die M Takte liegen zwischen dem
Antwortbeginn und der ersten Entscheidung. Beide Werte sind
standardmäßig null. Beispiel mit zwei Takten vor und einem danach
ist `neural_dialog ask modell.nvt 'Frage' 32 --prompt-wait 2 --response-wait 1`.
Der [Positionsversuch](benchmarks/dialog-identifier-pause.md)
vergleicht so gleich lange Reize und Pausen. `--prompt-wait` ist
ein Eingriff bei der Inferenz.

Die Wartezeit dient zur Untersuchung der Signallaufzeit. Sie geht
in den Abgleich bei der Trainingswiederaufnahme ein. Bei der freien
Ausgabe wird sie explizit gewählt, der Standard bleibt null. Die
`.nvt`-Datei legt den Eingabetakt fest und enthält keine Vorgabe
über den Zeitpunkt der ersten Beobachtung. Bei variabler Zeit und
`--cuda-pad N` darf die Füllung bis zu `max(1,N)` Reizdauern betragen.

Bei `timeline modell.nvt --response-wait N` ist die Wartezeit
unabhängig von der Pause in jeder Diagnosezeile. Die vier
tabgetrennten Felder sind Präfix in Hex, stille Takte, Eingriff und
Suffix in Hex. Nach dem Suffix folgen `N` weitere Takte bis zur
Beobachtung. `intact` lässt den Zustand unverändert. `traces` löscht
die synaptischen Spuren, `cells` setzt die Zellaktivität zurück und
`empty` kombiniert beides. Für eine unveränderte Frage ohne
zusätzliche Störung kann das Suffix leer bleiben. Die Beobachtung
liefert die Taktzahl und die Logits aller Ausgangszellen in
Portreihenfolge.

Weitere Tabulatorfelder sind optional. `onset=M` lässt das Netz
direkt nach Beginn der Zeile für M Takte ohne Reiz laufen. Damit
kann der Abstand zum ersten Reiz unabhängig von der Pause zwischen
Präfix und Suffix variiert werden. `generate=K` für ein positives `K`
wechselt zur freien Fortsetzung. Beide Angaben dürfen in beliebiger
Reihenfolge je einmal vorkommen. Bei freier Ausgabe liefert die Zeile den Takt
vor der ersten Wahl und die `K` gierig gewählten Token-IDs.
Jede davon gelangt über ihren Eingangsport zurück in den Graphen.
Die zusätzliche Wartezeit `N` gilt nur vor der ersten Ausgabe.
Der Zustand läuft über den Eingriff, das Suffix und die gesamte
Antwort fort. Standardmäßig beginnt die nächste Zeile einen unabhängigen Fall.

`carry` übernimmt einmal pro Zeile den gesamten Stream der vorigen
Zeile samt Uhr und allen selbst erzeugten Tokens. In der ersten Zeile
ist das Feld ungültig. Auch bei Fortsetzung liegt `onset=M` vor dem
neuen Präfix. Nach dem Präfix und der Pause aus Feld zwei können
weitere Reize folgen. Jedes Feld `stimulus=HEX/K` fügt in der
angegebenen Reihenfolge eine nichtleere Eingabe mit normaler
Reizdauer und anschließend K stille Takte ein. Erst dann folgen
Eingriff und Suffix. Für einen Störreiz mit derselben Gesamtdauer
wie eine stille Pause ist seine Reizdauer von der stillen Zeit
abzuziehen. Ein [Beispiel mit zwei Fragen und Störreizen](benchmarks/dialog-words-intervening.md)
prüft die Wirkung dieser Eingriffe bei eingefrorenen Gewichten.

## Rückwirkung eines ausgegebenen Tokens messen

`feedback modell.nvt` und `feedback-dialog modell.nvt` vergleichen
zwei mögliche nächste Tokens auf demselben eingefrorenen CPU-Graphen.
Pro Zeile stehen fünf tabgetrennte Felder für den Eingabetext in Hex,
zwei verschiedene gültige Portindizes i und j, die Stille vor der
ersten Entscheidung und die Zahl zusätzlicher Takte nach dem
zurückgespeisten Reiz. Ein optionales sechstes Feld gibt die Zahl der
Leertakte in jeder Lücke zwischen Eingabeereignissen an. Der Standard
ist null. Bei `feedback-dialog` zählt der Antwortmarker zum Präfix. Im eigentlichen Modell entscheidet das Netzwerk selbst.
Die zwei extern vorgegebenen Alternativen gelten nur für diesen Eingriff.

Takt 0 zeigt die ursprüngliche Entscheidung. Ab Takt 1 erhält der
erste Zweig i und der zweite j für eine Reizdauer. Anschließend laufen
beide ohne weitere Eingabe weiter. Jede Zeile enthält Takt, Anzahl
veränderter Logits, quadratischen Mittelwert der Differenzen als RMS,
größte absolute Differenz, beide Gewinnerindizes und die Logits an
i und j des ersten und dann des zweiten Zweigs. Die Messung belegt
Speicher für zwei Vergleichszustände unabhängig von der Textlänge.

## Zwei Verläufe am selben Zeitpunkt vergleichen

`separation modell.nvt` liest auf der CPU je Zeile zwei hexadezimal
kodierte Eingaben eines direkten Alphabets und eine Wartezeit in Takten.
Tabulatoren trennen die drei Felder. Beide Eingaben müssen dieselbe
positive Tokenzahl haben. Nach dem letzten Zeichen folgen die angegebenen
Takte ohne Reiz. Jede Folge startet mit zurückgesetzten Zuständen.

~~~sh
printf '4142\t4241\t1\n' | target/release/examples/neural_dialog separation modell.nvt
~~~

Die Antwortzeile beginnt mit der Taktzahl eines Verlaufs. Danach
folgen je Größe und quadratischer Mittelwert der Differenzen mit
abschließender Wurzel für Eingabezellen, innere Zellen, Ausgabezellen
und Synapsenspuren. Größe null bedeutet, dass es keine entsprechenden
Komponenten gibt. Die Diagnose speichert für den Vergleich eine Kopie
dieser Aktivitäten des ersten Verlaufs. Die [Auswertung für neue
Namen](benchmarks/dialog-words-separation.md) ordnet die Abstände
den separat erzeugten Antworten zu.

## Einzelne Lernverfahren vergleichen

Die Option `--plasticity` wählt bei `plastic` eine nichtleere,
kommagetrennte Teilmenge von `oja,growth,formation,pruning` aus.
Ohne Angabe sind bei `plastic` weiterhin alle vier aktiviert. Bei
`fixed` entfällt die Option. Das gemeinsame Training der Gewichte
und die kurzfristigen Spuren bleiben separat geregelt.

| Auswahl | Wirkung innerhalb der freigegebenen Phasen |
|---|---|
|`oja`|Lokale Gewichtsänderung nach Oja, in der Stabilisierung reduziert|
|`growth`|Neue Relaiszellen mit zwei Verbindungen während der Entwicklung|
|`formation`|Aktivitätsabhängige neue Synapsen zwischen vorhandenen Zellen|
|`pruning`|Entfernung schwacher Verbindungen mit geringer Wichtigkeit|

`--plasticity formation,oja` erlaubt beispielsweise neue Verbindungen
bei gleichbleibender Neuronenzahl und ohne Pruning. Die Phasen des
Frameworks begrenzen die Verfahren weiterhin. Im Fine-Tuning bleiben
die Struktur und das lokale Langzeitlernen nach Oja eingefroren.
Die Auswahl geht in die Prüfung beim Wiederaufnehmen ein. Ein alter
Trainingsstand mit `plastic` entspricht der vollständigen Auswahl.
Der Export für die Inferenz behält das bisherige Format.

## Schreibstärke bei eingefrorenem Graphen prüfen

Die Messmodi `raw` und `batch` akzeptieren direkt nach dem Dateinamen
`--probe-write-scale S` mit einer endlichen Stärke zwischen null und
eins. Eine optionale `--response-wait N` folgt dahinter. Das Experiment
ändert nur den Faktor des lokalen Schreibvorgangs für die Dauer des
Prozesses. Die übrigen Koeffizienten und die trainierten Parameter
bleiben unverändert. Ohne die Option gilt die gespeicherte Stärke.
Der Graph wird nicht neu exportiert. Bei unabhängigen Fragen mit
Anfangszustand null erzeugt `S=0` keine neue synaptische Spur.
Bestehende Zeichen dürfen weiterhin über die Zelldynamik nachwirken.

~~~sh
printf '2\t4142317c4241323f4142\n' | target/release/examples/neural_dialog \
  raw modell.nvt --probe-write-scale 0 --response-wait 2
~~~

Das Beispiel fragt `AB1|BA2?AB` ab. Für einen fairen Vergleich müssen
alle weiteren Einstellungen und die Eingaben identisch bleiben.
Der [Messcode](benchmarks/tools/dialog_word_trace_swap.py) kontrolliert
zusätzlich die Prüfsumme des eingefrorenen Graphen und reproduziert
die ursprünglichen Antworten mit der gespeicherten Stärke.

## Zeitpunkte der Phasenübergänge

Mit `train … --phase-ends A B` endet die Entwicklung nach dem
A-ten Update, die Stabilisierung nach dem B-ten. Gezählt wird ab
eins über alle Epochen. Die Änderung des Lernprofils greift jeweils
für das nächste Update. Es muss `0 < A < B < Gesamtzahl der Updates`
gelten. Der Gesamtumfang folgt aus den tatsächlich eingeplanten
Batches einschließlich möglicher kleiner letzter Batches.

Ohne diese Option bleiben die bisherigen Grenzen bei einem Viertel
und der Hälfte der Updates, jeweils abgerundet. Explizite Standardwerte
sind beim Fortsetzen gleichwertig mit weggelassenen Werten. Andere
Grenzen fließen in die Prüfung des Trainingsstands ein. Ein Wechsel
der Grenzen bei einer Wiederaufnahme wird abgelehnt. Die Übergänge
nutzen weiterhin den Phasenregler des Frameworks. Der Inferenzgraph
und sein Exportformat bleiben unverändert.
