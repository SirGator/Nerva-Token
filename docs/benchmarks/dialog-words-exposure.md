# Übung derselben Wörter in verschiedenen Zerlegungen

Bei gleichem Anfangsgraphen und gleichen Trainingszeilen steigt die
Zahl korrekter Zurückweisungen fremder Namen von **0 auf 228 von
264**, wenn die Namen abwechselnd in Teilen und als Ganzes geübt
werden. Nur drei von zwölf Namen bestehen dabei auch alle Einzeltests.
Diese Erkundung verwendet einen Entwicklungsstart.

## Kontrollierte Änderung

In der [vorigen Studie](dialog-words-zaluko-ports.md) änderte sich bei
anderer Zerlegung auch die Graphgröße. Hier verwenden wir in zehn
Läufen identische 109 Eingabeports, 32 innere Neuronen, 109 Ausgänge,
5.943 Synapsen und dieselbe Initialisierung 16530. Während des Trainings
wählt `--prompt-merges` aus den 73 gelernten Regeln des gemeinsamen
Wortschatzes die jeweils ersten 31, 51 oder alle Regeln. Die IDs sind
fest. In der Prüfung gelten überall alle Regeln. Die Antworten werden
immer gleich kodiert.

* **S** zerlegt jeden Trainingsnamen in drei Silben.
* **M** zerlegt 22 von 24 Trainingsnamen in zwei Teile. Zwei bleiben
  ganz.
* **F** verwendet für alle 24 Trainingsnamen je ein Token.

Variierende Darbietung war eine Anregung aus der
[Wortlernforschung](https://pubmed.ncbi.nlm.nih.gov/19143806/).
Dort variieren Sprechende. Hier variieren die Wortgrenzen innerhalb
der Reizfolge. Technisch verwandt ist
[BPE-Dropout](https://aclanthology.org/2020.acl-main.170/).
Unsere Regelgrenzen sind im Voraus festgelegt und der Ablauf ist
deterministisch.

## 32 Durchgänge über dieselben 3.312 Beispiele

`Inaktiv` zählt von zwölf neuen Namen jene, die bei der Prüfung einen
im Training nie angeregten Eingabeport verwenden. `Vollständig`
erfordert je Name zwei richtige Antworten auf passende Fragen und
22 korrekte Abweisungen. Vertraute Namen werden in einem festen
Teiltest mit 144 Fragen geprüft, ebenfalls mit kompletter Zerlegung F.

| Lernfolge | Inaktiv | Passend /24 | Fremd /264 | Vollständig /12 | Vertraut /144 | Übergänge |
|---|---:|---:|---:|---:|---:|---:|
| F |12|23|0|0|144|2.543.616|
| S |10|22|159|0|24|2.967.552|
| M |4|10|197|0|56|2.737.920|
| 16 S, dann 16 M |0|18|242|2|52|2.852.736|
| 16 M, dann 16 S |0|23|156|0|10|2.852.736|
| 16-mal SM |0|21|217|2|50|2.852.736|
| 16-mal SF |10|19|239|0|126|2.755.584|
| 8-mal SMFM |0|22|228|3|142|2.746.752|
| 8 S, 16 M, 8 F |0|12|209|0|144|2.746.752|
| 8-mal SFMF |0|21|205|1|132|2.698.176|

Die beiden Zeilen mit 2.746.752 Übergängen unterscheiden sich
ausschließlich in der Reihenfolge der Zerlegungen. Das abschließende
Training mit ganzen Wörtern ergibt bei vertrauten Namen 144 Treffer,
bei passenden neuen Namen nur 12 von 24. Bei der wiederkehrenden
Folge SMFM steigt dieser zweite Wert auf 22 von 24. Die Anzahl
inaktiver Ports erklärt die Leistung nicht allein. Ohne F im Training
tauchen bei der Prüfung auch vertrauter Namen viele ungeübte Ganzwort-IDs
auf. Die Werte für diese Namen sind dann ein Test der geänderten
Kodierung.

## Kontrolle und Reproduktion

Der Lauf F reproduziert die vier Modellprüfsummen und sämtliche
gespeicherten Ausgaben des früheren Laufs `single-75-t1`. Die
[Antworten und Lernverläufe](dialog-words/exposure.json.gz) enthalten
auch die Portnutzung. Pro Lauf 4.416 Updates und 211.968
Zielentscheidungen. Zusammen 3.228,97 CPU-s Training, 155,68 CPU-s
Antworten, 0,39 CPU-s Export. Größter RSS 112.168 KiB je Prozess
bei bis zu zwei parallelen Läufen.

~~~sh
tool=docs/benchmarks/tools/dialog_word_exposure.py
d=docs/benchmarks/dialog-words
python3 -B "$tool" "$d/exposure.json.gz" --original "$d/zaluko-ports.json.gz"
cargo build --locked --release --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tool" "$root/answers.json.gz" --binary target/release/examples/neural_dialog \
  --train "$root/run" --jobs 2
~~~
