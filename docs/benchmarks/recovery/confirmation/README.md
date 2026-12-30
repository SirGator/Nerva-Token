# Daten zur Bestätigung von Erhalt und Wiedererlernen

[Ergebnisse der 24 Starts](../../recovery-confirmation.md) · [Prüfsummen](SHA256SUMS) ·
[Vorabprotokoll in NERVA][protocol] · [Entwicklung][pilot] ·
[Zweigplan][plan] · [Zeitmessung][timing] · [Einzelfall mit Zeitverlauf](../../recovery-case.md) ·
[Gemischte Namenspaare](../mixed-names.md) · [Einzelne Buchstaben](../spelling.md)

Der vorab festgelegte Versuch umfasst 24 unabhängig initialisierte Starts.
Pro Start gehören zwei Lernwelten, 29 Trainingszweige je Welt und alle
eingefrorenen Kopien zusammen. Drei Starts bilden jeweils einen
Dateiblock. Die Zahl im Namen ist seine erste Startnummer. Für die
Hauptauswertung müssen alle acht Blöcke vorliegen. Blockgrenzen sparen
Speicher und erlauben die Wiederholung der technischen Prüfungen.

| Datei je Block | Inhalt |
|---|---|
| `study-*.json.gz` | Trainingspläne, Exporte als Prüfsummen, Lernkurven und freie Antworten auf Validierung und Test |
| `probes-*.json.gz` | Aktivitätsauslesen mit Kontrollen, Margen, Graphen, Dosen und Rohantworten |
| `checks-*.json.gz` | Abruf ohne Updates, Gegenproben, Wiederherstellung, Verweise und zusätzliche Namen mit doppeltem Buchstaben |
| `summary-*.json.gz` | Neu berechenbare Zusammenfassung je Start samt SHA-256 der drei Eingaben |
| `cells-*.json.gz` | Getrennter Eingriff an genau denselben Zielen zweier innerer Zellen, mit Kontakten, Kontrollantworten und Aktivität |
| `mixed-*.json.gz` und `transfer-*.json.gz` | Ergänzende Testantworten auf gemischten Namenspaaren und Vergleich mit der Validierung |
| `spelling-*.json.gz` | Neue Kombinationen zweier regulärer Namen und Verweise mit gleichem Anfang oder Ende |
| `output-*.json.gz` | Beide Ziffernwerte vor der freien Ausgabe für den [Vergleich der Lernwelten](../output.md) |

`summary` enthält Erhalt, Übergänge, Kontrollzweige, Schwellenzeiten,
Flächen, vollständige Störkurven und Kosten. `tests`, `validation`,
`b_tests` und `b_ends` verwenden je Aufgabe die Folge
`[richtige Antworten, Antworten, vollständige Gruppen, Gruppen]`.
`null` bedeutet, dass es für eine Rate keinen auswertbaren Nenner gibt.
Eine nicht erreichte Zeit bleibt mit `observed=false` und der gemeinsamen
Beobachtungsgrenze erhalten. Die Zeit bezieht sich auf Lernbeispiele.

## Auswertung im Wurzelverzeichnis von Nerva_Tokens

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/confirmation
python3 -B "$tools/recovery_results.py" "$p" --raw "$p"
python3 -B "$tools/recovery_results.py" "$p" --table interventions --task new-rule
python3 -B "$tools/recovery_results.py" "$p" --table probes --task new-rule
python3 -B "$tools/recovery_results.py" "$p" --table speed
python3 -B -m unittest discover -s "$tools" -p 'test_recovery*.py'
~~~

Der erste Befehl überprüft die Prüfsummen und gibt die zwei Hauptvergleiche,
Einzelwerte, Nenner und Sensitivitätsanalysen als JSON aus. Die Tabellen
`endpoints`, `transitions`, `speed`, `interventions`, `probes` und `cross`
liefern jeweils ein JSON-Objekt pro Zeile. Die 97,5-%-Intervalle gehören
zu den beiden Hauptvergleichen. Alle weiteren Intervalle sind deskriptiv
mit 95 %. Die Unsicherheit wird mit 99.999 Ziehungen ganzer Starts berechnet.

Mit Matplotlib lassen sich die neun Abbildungen aus den vollständigen
Archiven erstellen. Die Tabellen selbst benötigen kein Matplotlib.

~~~sh
python3 -B "$tools/recovery_study_figures.py" "$p" "$p/figures"
~~~

`contrasts` zeigt die beiden Hauptvergleiche je Start. Gefüllte
Punkte kennzeichnen gleichzeitigen Erwerb von A und B nach ihren
jeweiligen Kriterien. Die Rauten und Intervalle beruhen auf allen
definierten Werten. Die Schattierung entspricht den vorab bestimmten
Relevanzgrenzen. `retention` zeigt den Erhalt bereits richtiger
Antworten während B.
`short-items` und `short-groups` zeigen die zwei Bestandteile des
Wiederlernziels getrennt. Ihre Zeitachse verwendet eine Wurzelskala.
`full` enthält die fünf Verläufe der langen Übung. Für `dose-a`,
`dose-ab`, `dose-groups` und `dose-ab-groups` sind die Bezugspunkte
die vor dem jeweiligen Eingriff richtigen Testantworten oder Gruppen.
Jeder Start erhält dasselbe Gewicht. Eine Kurve enthält immer dieselben
Starts über alle Stärken und Messzeitpunkte. Hat ein Start keine
Ausgangstreffer, ist der Erhalt für ihn undefiniert. Er bleibt für
die Auswertung von Ersterfolgen und absoluten Trefferquoten verfügbar.

## Lernbudget und Messaufwand

~~~sh
python3 -B "$tools/recovery_budget.py" "$p" --starts 18440
python3 -B "$tools/recovery_budget.py" "$p"
python3 -B "$tools/recovery_budget.py" docs/benchmarks/recovery/assignments --variables
~~~

Die [Abrechnung](../../tools/recovery_budget.py) vergleicht jeden
Block mit den Summen der zugehörigen Startfamilien. Sie trennt
Training, Export, Messung im Trainingsprogramm, ergänzende Diagnosen,
Zellversuche, gemischte Namen, einzelne Buchstaben und die erneute
Messung beider Ziffernwerte. Mit `--core` entfallen die vier letzten
Untersuchungen. `arms` summiert die Lernbudgets
und Trainingskosten eines Zweigs über alle ausgewählten Starts und
beide Welten. Die gemeinsamen Vorgeschichten zählen nur einmal.

Im Training besteht ein Update aus 24 Beispielen. Jedes hat zwei
Zielzeichen. Ein Vorwärtsdurchlauf verarbeitet die Eingabe, wartet
zwei Takte und liest das erste Zielzeichen ein, um den Punkt
vorherzusagen. Die Trainingszeit in Netztakten ist daher die Zahl
der Übergänge plus zwei Takte je Beispiel. Das entspricht hier
zufällig der Summe aus `transitions` und `targets`. In der
freien Prüfung gibt das Netz beide Zeichen selbst aus.

| Lernabschnitt je Welt | Beispiele | Zielzeichen | Takte, erste Form | Takte, Variablenform |
|---|---:|---:|---:|---:|
| A oder A′ mit 48 Durchgängen | 294.912 | 589.824 | 4.055.040 | 4.939.776 |
| B mit acht Durchgängen | 49.152 | 98.304 | 675.840 | 823.296 |
| Kurze Regelübung | 12.288 | 24.576 | 196.608 | 233.472 |

Die Variablenform braucht drei Eingabezeichen mehr. In der kurzen
Übung wechseln direkte Fragen und Verweise mit jedem Update. Alle
gespeicherten Zeitpunkte liegen nach geraden Updatezahlen. Eine
Differenz von 1.536 Beispielen in der begrenzten Wartezeit entspricht
hier 24.576 oder 29.184 Takten. Die Gleichheit der drei kurzen Dosen
innerhalb jeder Aufgabenform wird pro Welt und Vorgeschichte
geprüft, ebenso der Kontakt mit geübten Namen und Kategoriezeichen.
Der technische Start 18704 verwendet nur acht Durchgänge für A und A′.

Das Feld `cpu_s` summiert die erfassten Nutzer- und Systemzeiten
abgeschlossener Kindprozesse. `elapsed_s` ist die Summe ihrer
Laufzeiten, auch wenn sie parallel liefen. `peak_rss_kib` ist
der größte von [wait4](../../tools/assistant_run.py) gelieferte
Einzelwert. Er erfasst weder den gemeinsamen Spitzenbedarf aller
Prozesse noch den Speicher des Modells isoliert. `answers` zählt
freie Ausgaben von zwei Zeichen einschließlich aller Fehlantworten
und Kontrollwiederholungen. Ausführung der Python-Steuerung,
unvollständige Versuche, spätere technische Wiederholungen und
Auswertung sind gesonderter Aufwand.

## Einen Block bis auf Fall- und Modellebene prüfen

Eine [zweite Rechnung](../../tools/recovery_raw_audit.py) benötigt
nur die Python-Standardbibliothek. Sie erzeugt die geordneten
Namenspaare über Kreisindizes, prüft die Hashwerte der vollständigen
Fragefolgen und ordnet jeder korrekten Zwei-Zeichen-Antwort ein Bit
zu. 16 gesetzte Bits pro Gruppe bedeuten, dass beide Welten und alle
Gegenproben stimmen. Diese Rechnung arbeitet unabhängig vom Generator
und den sonstigen Bewertungsfunktionen. Sie prüft beide Hauptwerte
pro Start, die Scheinkontrolle, die Schwellen für Erwerb, Verlust,
B-Lernen und Transfer sowie alle acht beteiligten kurzen Wartezeiten
einschließlich Zensierung. Für alle Blöcke entfällt `--starts 18440`.

~~~sh
python3 -I -S -B "$tools/recovery_raw_audit.py" "$p" --starts 18440
~~~

~~~sh
root=$(mktemp -d)
python3 -B "$tools/recovery_compile.py" "$p" "$p" --starts 18440 --deep
python3 -B "$tools/recovery_study_check.py" "$p/study-18440.json.gz" \
  --seed 18440 --arm AB --expand "$root/ab.jsonl" --experiment confirmation --revision ae583f6
python3 -B "$tools/recovery_probe_check.py" "$p/probes-18440.json.gz" \
  "$p/checks-18440.json.gz" --all > "$root/probes.jsonl"
python3 -B "$tools/recovery_review.py" "$p/checks-18440.json.gz" --all > "$root/returns.jsonl"
~~~

Der erste Befehl erzeugt die Lektionen erneut, überprüft ihre Reihenfolge,
alle Elternzustände, Abfragen und Exporte und vergleicht die neu
berechneten Kennzahlen mit der vorhandenen Zusammenfassung. Ohne
`--starts` bearbeitet er alle acht Blöcke. Der zweite Befehl rekonstruiert
die einzelnen Anfragen und beide freien Zeichen für den gewählten Zweig.
Die Rohdaten enthalten auch die fehlgeschlagenen Fälle. Auf dem Test
liegen die Endpunkte vor, auf der Validierung zusätzlich die Lernkurven.

Die kurze Regelübung schreibt 16 Trainingsprotokollzeilen im Abstand
von 32 Updates. Die gespeicherten **Modelle** liegen zu anderen Zeiten
vor. So gehört die erste Protokollzeile zum siebten gespeicherten
Zeitpunkt nach dem Start, während der erste gespeicherte Fortschritt
bereits bei zwei Updates liegt. Der folgende Aufruf gleicht sämtliche
Phasen, Updatezahlen und Zielmengen im Protokoll mit dem vorgesehenen
Plan ab. Bei `--models` liest er zusätzlich jeden lokalen Zustand mit
dem Trainingsprogramm, prüft dessen eigene Updatezahl und exportiert
ihn zum Bytevergleich neu. Die Kosten dieser Nachprüfung sind separat.

~~~sh
python3 -B "$tools/recovery_grid.py" "$p"/study-*.json.gz
python3 -B "$tools/recovery_grid.py" "$p"/study-*.json.gz --models "$samples" --binary "$training"
~~~

`points` zählt alle gespeicherten Modelle einschließlich der
Ausgangszustände, `irregular` die Teilmenge der kurzen Lernzweige.
Die Prüfsumme über alle Zustände entsteht aus den binären
Zweigprüfsummen wie beim Kontrolllauf, in der Reihenfolge Start,
Welt und Zweig des Archivs. Ohne lokale Modelle bleibt sie leer.

Für diagnostische Kopien rekonstruiert `recovery_cases.py` zusätzlich
die an das Instrument gesendeten Zeichen, Pausen, Zustandswechsel und
Optionen. Es vergleicht den Hash der kompletten Eingabe mit dem Archiv,
einschließlich der vorgeschalteten B-Folge im Zweig `no-learning`.
Bei einer technischen Rückübertragung steht die Prüfsumme des Spenders
in `donor`. Bei mehrdeutigen Verweisen bleibt `target` leer. Das Feld
`reference` enthält den Zielwert des zugehörigen vollständigen Falls.

~~~sh
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 retrieval AB pause4 --prompt 'CBM|FHM!CB'
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 robustness AB pulse --dose 0.1 --draw 1 \
  > "$root/pulse.jsonl"
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 reconstruction AB chain > "$root/chain.jsonl"
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 signals AB evaluation > "$root/signals.jsonl"
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 final AB-A doubled > "$root/final.jsonl"
~~~

## Spielt der Zeitpunkt der Wiederholung eine Rolle?

~~~sh
python3 -B "$tools/recovery_rehearsal.py" "$p"
python3 -B "$tools/recovery_rehearsal.py" "$p" --all > "$root/order.jsonl"
python3 -B "$tools/recovery_rehearsal.py" docs/benchmarks/recovery/assignments --variables
~~~

Der [Vergleich](../../tools/recovery_rehearsal.py) zieht für jeden
Start die geblockte von der verteilten Wiederholung ab. Beide Varianten
ersetzen ein Achtel der B-Übung durch A. Die [Anordnung](../../tools/recovery/history.py)
erhält in jeder Lernphase die Reihenfolge innerhalb der jeweiligen
Aufgabe und den letzten A-Zeitpunkt. Gegenüber `AB` ändert sich auch
die Menge der B-Übung. Nur `refresh-minus-refreshBlock` isoliert
die zeitliche Verteilung bei gleichem Inhalt.

`retained` zählt die anfangs richtigen A-Fälle, `A` und `B` geben
die absoluten Trefferquoten auf dem jeweiligen Test an. Das ist bei
Starts ohne vollständige Ausgangsgruppen wichtig. Für sie ist der
Gruppenerhalt unbestimmt, die absolute Leistung bleibt messbar.
`both` verlangt für denselben Start das B-Lernziel auf Validierung
und den A-Transfer auf neuen Testnamen. Die Tabelle
`both_after_acquisition` beschränkt sich zusätzlich auf die Starts
mit erworbenem A. Die Zelle `10` enthält die Fälle, in denen nur die
erste Lernfolge beide Bedingungen erfüllt. Alle Intervallschätzungen
zu diesen Varianten sind deskriptiv. Es gelten dieselben Kriterien
und Zeitpläne für beide Aufgabenformen.

## Ununterbrochener Erhalt und spätere Rückkehr

~~~sh
python3 -B "$tools/recovery_lineage.py" "$p" --all --starts 18440 > "$root/lineage.jsonl"
python3 -B "$tools/recovery_lineage.py" "$p" > "$root/all-paths.jsonl"
~~~

Die ergänzende [Verlaufsprüfung](../../tools/recovery_lineage.py)
verfolgt Fragen und vollständige Gruppen über dieselben IDs. Sie wurde
während des Hauptlaufs entwickelt. Für die Validierung enthält
`retained` an jeder der 17 Messungen die Zahl der zu Beginn und
jetzt richtigen Fälle. `uninterrupted` verlangt zusätzlich alle
dazwischenliegenden Messungen. `regained` ist die Differenz der
beiden Endquoten unter den zu Beginn richtigen Fällen. Ein Rückfall
zwischen den Messpunkten wäre unsichtbar. `minimum` und
`first_minimum` beruhen auf dem jeweils ersten Tiefpunkt pro Start,
einschließlich Zeitpunkt null. Die jeweiligen Flächen sind auf die
Zahl der Lernbeispiele des Abschnitts normiert. Für `delayed` ist
der Beginn das Ende der vollständigen Wiederübung.

Für den **Test** gibt es vier aufeinanderfolgende Endpunkte nach A,
AB, ABA und ABAB. In `counts` steht etwa `1011` für einen Treffer
nach A, einen Verlust nach B und eine richtige Antwort nach beiden
weiteren Lernabschnitten. Bei einer B-Frage bezeichnet das erste Bit
die Antwort vor der ersten B-Übung. `third_and_final_given_loss`
teilt die Zahl `1011` durch alle mit `10` beginnenden Muster.
`final_given_return` verwendet nur die mit `101` beginnenden
Muster als Nenner. Der erste Quotient erfasst, wie häufig nach
einem Verlust beide späteren Messungen gelingen. Der zweite erfasst,
wie oft eine bereits zurückgekehrte Antwort die erneute B-Übung
übersteht.

Die Zähltabelle summiert über Starts. Die Quoten und ihre
beschreibenden Intervalle verwenden gleich gewichtete Starts mit
positivem Nenner. `--all` gibt jeden Start einzeln aus. Ohne diese
Option muss die vollständige Stichprobe vorliegen. Die
[zweite Grammatik](../assignments/README.md) lässt sich mit
`--variables` prüfen. Dort ersetzen die 16 B-Durchgänge in einem
eigenständigen Zweig die zweite B-Phase in der Kurvenanalyse. Da
keine Folge ABAB gemessen wird, entfällt dort die Vierertabelle.

## Ergänzende Auswertung von Gegenproben

~~~sh
python3 -B "$tools/recovery_patterns.py" "$p" --starts 18440 > "$root/patterns.jsonl"
python3 -B "$tools/recovery_patterns.py" "$p" --report > "$root/patterns-all.jsonl"
python3 -B "$tools/recovery_patterns.py" docs/benchmarks/recovery/assignments --variables --report
~~~

Diese nach dem Versuchsstart ergänzte Beschreibung ändert keinen
Hauptvergleich. Sie zählt für dieselben ursprünglich vollständigen
Gruppen, wie viele von 16 Antworten richtig bleiben. Seien G ihre Anzahl
und R die darin erhaltenen Antworten. Dann können mindestens
`max(0, R − 15·G)` und höchstens `⌊R / 16⌋` Gruppen vollständig bleiben.
Die [in Lean geprüften Grenzen][bounds] beruhen auf dem gemeinsamen
Nenner. Die reguläre Einzelerhaltung in D1 schließt zusätzlich frühere
Treffer aus unvollständigen Gruppen ein.

Für direkte Regelfragen prüft das Programm jeweils beide Antworten nach
einer einzelnen Veränderung. Es wechselt die Kategorie des gefragten
Namens (`relevant`), die des anderen Namens (`irrelevant`), den Bezug
bei gegensätzlichen oder übereinstimmenden Kategorien (`switch` und
`constant`), die Bedeutung der Kategorien bei gleicher Eingabe
(`assignment`) oder die Reihenfolge der beiden Prämissen bei gleichem
Bezug (`order`). Nur `relevant`, `switch` und `assignment` müssen die
Lösung ändern. Jede Paarung zählt in ihrem Vergleich einmal.

Die nach Sichtung eines Einzelfalls ergänzte Spalte `components` trennt
innerhalb der ursprünglich vollständigen Einzelantworten den erhaltenen
Treffer, die richtige Ziffer ohne Punkt, die falsche Ziffer, einen
vorzeitigen Punkt und sonstige erste Zeichen. `wrong_both` zählt als
überlappende Zusatzinformation die Fälle mit zwei falschen Zeichen.
`first_given_full` misst den Ziffernerhalt unter früheren Volltreffern.
`first_given_first` nimmt auch richtige erste Zeichen mit fehlerhaftem
Abschluss in den Ausgangsnenner auf. Hauptmaß bleibt die vollständige
freie Antwort.

Mit `--report` werden die vollständigen 24 Starts benötigt. Die
Zählungen und die Häufigkeiten von 0 bis 16 Treffern summieren über
Starts. In die Mittel und ihre 95-%-Intervalle geht jeder Start mit
definiertem Anteil einmal ein. `rule-minus-fact` vergleicht die
direkten Fragen auf bekannten Namen im selben Start. Die Differenz
beim Ziffernerhalt unter früheren Volltreffern ist genau die Summe
aus der Differenz beim Erhalt vollständiger Antworten und der
Differenz beim ausschließlichen Verlust des Punktes. Die Intervalle
werden jeweils aus den gepaarten Differenzen neu geschätzt. `low` und
`high` addieren die Grenzen für die einzelnen Starts. Ein möglicher
Überschuss richtiger Antworten in einem Netz gleicht dadurch keine
fehlenden im anderen aus.

## Erneute Erzeugung

Verwendet wurden die [CPU-Trainingsversion][train], die [Diagnoseversion][diag]
und das [Framework][framework]. Die Festlegungen und das Startprogramm lagen
[vor dem ersten Training][scripts] vor. Die [Diagnosen][measure] arbeiten
an unveränderten Kopien. Für die Beispiele werden die lokalen Klone von
Nerva_Tokens und NERVA nebeneinander und ein befüllter Cargo-Cache
vorausgesetzt. Die folgenden Exporte ändern keinen Arbeitsbaum.

~~~sh
tools=docs/benchmarks/tools
root=$(mktemp -d)
mkdir -p "$root/NERVA" "$root/training" "$root/instrument"
git -C ../NERVA archive 5f3adc71fa04ccbeb41382b559caef0af9703c8c \
  -- src Cargo.lock Cargo.toml examples tests | tar -xf - -C "$root/NERVA"
git archive ae583f6389a89c6a87726f587718945393ca75a8 \
  -- src Cargo.lock Cargo.toml examples tests | tar -xf - -C "$root/training"
git archive f1eb83e7ab11d5d199c23de4d46db008e28be27e \
  -- src Cargo.lock Cargo.toml examples tests | tar -xf - -C "$root/instrument"
for program in training instrument
do
  cargo build --manifest-path "$root/$program/Cargo.toml" --offline --locked \
    --release --example neural_dialog --features checkpoint
done
training="$root/training/target/release/examples/neural_dialog"
instrument="$root/instrument/target/release/examples/neural_dialog"
samples="$root/samples"
export OPENBLAS_NUM_THREADS=1
python3 -B "$tools/recovery_confirm.py" "$samples" --describe
python3 -B "$tools/recovery_confirm.py" "$samples" --binary "$training" --jobs 6
~~~

`--blocks 1` begrenzt das Training auf die ersten drei Starts. Für die
Diagnose dieses Blocks reicht dann `for first in 18440`. Der folgende
Ablauf setzt abgeschlossene Trainingszweige und ein neues Ausgabeverzeichnis
für die zusammengefassten Diagnosen voraus.

~~~sh
set -- A AB onlyB priorB AB-A onlyB-A priorB-A continueA delayed
for src in AB priorB onlyB fresh
do
  for target in unseen untrained old
  do
    set -- "$@" "$src-early-$target"
  done
done
for first in 18440 18443 18446 18449 18452 18455 18458 18461
do
  python3 -B "$tools/recovery_diagnostics.py" "$samples" --binary "$instrument" \
    --seeds "$first" "$((first+1))" "$((first+2))" --split test --jobs 2 \
    --kinds signals robustness --output "probes-$first.json.gz"
  python3 -B "$tools/recovery_diagnostics.py" "$samples" --binary "$instrument" \
    --seeds "$first" "$((first+1))" "$((first+2))" --split test --jobs 2 \
    --kinds retrieval reconstruction final --branches "$@" --output "checks-$first.json.gz"
  python3 -B "$tools/recovery_compile.py" "$samples" "$samples" --starts "$first" --deep
done
python3 -B "$tools/recovery_results.py" "$samples" --raw "$samples"
~~~

Verwende getrennte Cargo-Zielverzeichnisse für beide Quellstände. Bei
einem gemeinsamen Verzeichnis hat Cargo beim Kontrollbau dasselbe Programm
wiederverwendet. Der ursprüngliche Lauf verwendete zwei bereits getrennt
gesicherte Programme mit unterschiedlichen Prüfsummen.

Der Rechner für den Hauptlauf hat einen AMD Ryzen 9 7900X mit 12 Kernen
und 24 Hardwarethreads. Verwendet wurden Rust 1.101.0, Python 3.14.10 und
NumPy 2.6.0 auf x86-64. Der Hauptlauf verwendete sechs Trainingsprozesse.
Die Diagnosen liefen jeweils mit zwei Prozessen parallel zu bereits
unabhängigen Zweigen. Die lokale Ablage enthält die Optimiererzustände,
die eingefrorenen Modelle und `cells-test.npz` je Welt. Die Prüfsummen
stehen in `snapshots`, `exports` und `signals_sha256`. Zeitmessungen und
Ausführungspfade können sich ändern. Vergleiche bei Wiederholung die
eingefrorenen Modellbytes, Abfrageprüfsummen und freien Antworten. Zähle
Wiederholungen derselben Initialisierung nur einmal.

## Dieselben Ziele an zwei verschiedenen Quellen prüfen

Für den [Zusatzvergleich][cells] dienen 18440 bis 18447 der Entwicklung.
Die beiden Richtungstests verwenden ausschließlich 18448 bis 18463.
Die Aufteilung liegt innerhalb des dritten Dateiblocks. Die Auswertung
ohne `--all` verlangt alle 16 vorgesehenen Starts. Die Hauptstudie
verwendet unabhängig davon alle 24. Für die Kombination beider Studien
gibt es keine 40 unabhängigen Beobachtungen.

~~~sh
# Die ersten drei Entwicklungsläufe aus den Archiven nachrechnen
python3 -B "$tools/recovery_cells_check.py" "$p" --starts 18440 --all > /tmp/nerva-cells.jsonl
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 paired-cells A common-r --prompt 'ECM|BDN?BD'
# Nach Erzeugung aller acht Blöcke die zwei vorab festgelegten Vergleiche auswerten
python3 -B "$tools/recovery_cells_check.py" "$p"
python3 -B "$tools/recovery_cell_details.py" "$p" --figure /tmp/nerva-zellen.svg > /tmp/nerva-zellen.json
# Auf lokalen Graphen nach der Messung von signals und robustness erneut erzeugen
python3 -B "$tools/recovery_cells.py" "$samples" --binary "$instrument" --jobs 2
~~~

Die Auswahl verwendet für jede Welt 128 Faktenantworten und 448
Regelantworten auf der Validierung. Die Rangfolge wird aus ganzzahligen
Trefferzahlen gebildet. Bei Gleichstand entscheidet die kleinere ID.
Jeder der beiden ausgewählten Ausfälle wird auf der Validierung
wiederholt. Erst danach werden die Masken einzeln auf A und AB
angewandt. `common-r` und `common-f` sperren nur die Kontakte mit
gemeinsamen Zielen. `core-*` und `out-*` zerlegen diese Ziele,
`all-*` sperrt alle Kontakte der jeweiligen Quelle. `common-both`
sperrt beide Eingänge je gemeinsamem Ziel. `native` und `release`
müssen die ursprünglichen Antworten exakt reproduzieren.

Die [ergänzende Zerlegung](../../tools/recovery_cell_details.py)
gibt je Zellpaar Zielzahlen, übrige Kontakte, die Summe der gesperrten
Gewichte, die Summe absoluter Gewichtsänderungen und den mittleren
Betrag der Quellaktivität vor der ersten Antwort aus. Zuerst werden
beide Welten jedes Starts gemittelt. Die Intervalle verwenden die 16
Starts. Bei den Richtungsprüfungen stehen die Treffer mit genau einer
gesperrten Quelle einander gegenüber. Die Auswertung trennt richtige
erste Ziffer, Punkt an zweiter Stelle, richtige Gesamtantwort und
vollständige Gruppen. `wrong_stop_only` zählt den Anteil aller
Fragen mit richtiger Ziffer und falschem Abschluss.

Die nachträglichen Kontraste `common_minus_core_and_out` und
`both_minus_single_losses` messen, wie weit die Wirkung einer gemeinsamen
Sperre von der Summe der Einzelwirkungen abweicht. Der erste arbeitet
mit gerichteten Unterschieden zwischen r und f, der zweite mit
Einbußen an der ungestörten Trefferquote. Alle weiteren
Aufschlüsselungen außerhalb der beiden Richtungstests sind deskriptiv.
Matplotlib wird nur für die optionale Abbildung benötigt.

Die beiden Spalten in `signals.columns` stammen aus der lokalen
Aktivitätsmatrix der Hauptstudie. Ihre Prüfsumme wird vor dem Auslesen
kontrolliert. Sie folgen der ursprünglichen Reihenfolge der 1.664
A-Testfragen je Welt. Der Betrag der Aktivität wird jeweils vor der
ersten Antwort über identische Fragen gemittelt. Die Auswahl erhält
keinen Zugriff auf diese Messung. Die Feldnamen r und f beschreiben
die Auswahlrichtung und setzen keine Spezialisierung voraus.

## Einen Start unabhängig wiederholen

Nach dem Bau beider Programme genügt für den Vergleich mit dem ersten
veröffentlichten Block eine erneute Ausführung auf Start 18440. Der
Vergleich prüft auch die kurzen Lernzweige, sämtliche Kontrollfälle,
die Abstände zu den falschen Ausgängen und die Prüfsummen der
Aktivitätsmatrizen. Die Dateinamen der Programme dürfen abweichen.

~~~sh
p=docs/benchmarks/recovery/confirmation
branches=$(PYTHONPATH="$tools" python3 -B -c "from recovery.confirmation import BRANCHES;print(*BRANCHES)")
python3 -B "$tools/recovery_study.py" "$root/replica" --binary "$training" \
  --seeds 18440 --jobs 2 --style late --passes 48 --b-passes 8 --epochs 16 --test --arms $branches
set -- A AB onlyB priorB AB-A onlyB-A priorB-A continueA delayed
for src in AB priorB onlyB fresh
do
  for target in unseen untrained old
  do
    set -- "$@" "$src-early-$target"
  done
done
OPENBLAS_NUM_THREADS=1 python3 -B "$tools/recovery_diagnostics.py" "$root/replica" \
  --binary "$instrument" --seeds 18440 --jobs 2 --split test \
  --kinds signals robustness retrieval reconstruction final --branches "$@"
python3 -B "$tools/recovery_repeat.py" "$p" "$root/replica" --seed 18440 --probes
~~~

Für den [vollständigen Kontrolllauf](repeat-18440.json) wurden beide
Programme separat gebaut. Trotz verschiedener Binärdateien ergaben
beide Welten über 58 Trainingszweige dieselben 986 eingefrorenen
Modelle, 1.650 Prüfungstafeln und 2.193.408 freie Antworten. Dieses
Antwortvolumen betrifft nur die Trainingsverläufe. Zusätzlich stimmen
die fünf Diagnoseverfahren und der spätere Zellvergleich samt
Aktivitätsdaten überein. Das ist eine technische Wiederholung desselben
Starts auf demselben Rechner. Sie erhöht die Stichprobengröße nicht.

Mit den lokalen Trainingsständen lassen sich auch die Zustände des
Optimierers und des Zufallsgenerators vergleichen. `--states`
prüft zunächst die Dateihashes beider Läufe gegen ihre Manifeste und
die im [NVDSTEP1-Format][format] gespeicherte Prüfsumme. Beim
anschließenden Vergleich bleiben nur die letzten acht Headerbytes
(`State.seconds`) und die bereits geprüfte, davon abhängige Prüfsumme
außen vor. Für jeden Zweig enthält `states_sha256` den SHA-256 der
17 verketteten binären SHA-256-Werte der so verglichenen Zustände.

~~~sh
python3 -B "$tools/recovery_repeat.py" "$samples" "$root/replica" --seed 18440 \
  --probes --states --cells "$instrument"
python3 -B "$tools/recovery_path.py" "$p" "$p/path-18440.json.gz" \
  --models "$root/replica" --binary "$instrument"
~~~

Der Prozess des Hauptlaufs endete im zweiten Block einmal mit SIGTERM.
Die Ursache ist unbekannt. Die erneute Ausführung las die fertigen
Zweige mit ihren Prüfsummen ein und rechnete die unvollständigen
Zweige ab ihrer vorgesehenen Quelle neu. Bei vier abgebrochenen Zweigen
lagen [36 vollständige Zwischenstände](retry-18445.json) vor.
Alle stimmten nach obigem Verfahren überein. Die Funktion `freeze`
exportierte aus jedem alten Zwischenstand auch bytegleich das jeweilige
Vergleichsmodell. Die abgebrochenen Versuche bleiben aus der regulären
Kostenrechnung heraus und zählen als zusätzlicher technischer Aufwand.
Die Prüfung lässt sich bei noch vorhandenen temporären Verzeichnissen
wiederholen.

~~~sh
python3 -B "$tools/recovery_snapshots.py" "$samples" --through 18445 --retry-binary "$training"
~~~

[protocol]: https://github.com/SirGator/NERVA/blob/cb08b836446dbd4e7de68e78c8d5e5dec7aa6064/docs/research/retention-protocol.md
[cells]: https://github.com/SirGator/NERVA/blob/a6a5020705f357abb851032e4cc425f475f42769/docs/research/retention-cells-protocol.md
[format]: https://github.com/SirGator/Nerva-Token/blob/ae583f6389a89c6a87726f587718945393ca75a8/examples/neural_dialog/snapshot.rs
[pilot]: ../../recovery-interference.md
[plan]: ../../tools/recovery/confirmation.py
[timing]: ../../recovery-speed.md
[bounds]: https://github.com/SirGator/NERVA_Math/blob/9c04a537991e4584fc0a02a3fff8c26fde3d68d8/Token/Research/GroupRetention.lean
[train]: https://github.com/SirGator/Nerva-Token/tree/ae583f6389a89c6a87726f587718945393ca75a8
[diag]: https://github.com/SirGator/Nerva-Token/tree/f1eb83e7ab11d5d199c23de4d46db008e28be27e
[framework]: https://github.com/SirGator/NERVA/tree/5f3adc71fa04ccbeb41382b559caef0af9703c8c
[scripts]: https://github.com/SirGator/Nerva-Token/tree/e9c627850e3a9f8873878348e3282ce9e877072c
[measure]: https://github.com/SirGator/Nerva-Token/tree/832c6f6deae8c61707d4e9d9bdfbc3227b545d5c
