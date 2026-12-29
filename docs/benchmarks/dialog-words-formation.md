# Neue Synapsen bei gleicher Neuronenzahl

Die zusätzliche Bildung von Synapsen während des Lernens mit Ojas
Regel verbessert das Gesamtergebnis von 312 auf 363 vollständige
neue Gruppen. **Die vorab festgelegte Bestätigung scheitert.**
Die Differenz von 51 übersteigt die geforderten 48 Gruppen, aber
nur 21 der 40 neuen Startgraphen verbessern sich. Die [Vorgabe](dialog-words-formation-protocol.md)
verlangt mindestens 24. Bei fünf Starts herrscht Gleichstand, 14
verschlechtern sich. Die zusätzliche Grenze von 32 zuverlässigen
Starts verfehlt OF mit 31 knapp.

## Prüfung

Wie im [Vergleich von 16 Entwicklungsprofilen](dialog-words-plasticity.md)
besteht eine Gruppe aus beiden Fragen zu allen vier Belegungen zweier
Namen. Die Antwort muss mit Punkt stimmen. Ein zuverlässiger Start
löst mindestens 17/18 geübte und 8/12 neue Gruppen. Die 40 Startzahlen
16628 bis 16667 haben jeweils dieselben Daten und Ausgangsgraphen
über die sechs Profile. O bezeichnet Oja, F die Bildung neuer Kanten
und P das Pruning. Die Zahl der Zellen bleibt bei 54.

| Profil | Geübt / 720 | Neue Antworten / 3840 | Neu vollständig bei 1620 / 480 | Neu vollständig bei 2160 / 480 | Zuverlässig / 40 | Kanten |
|---|---:|---:|---:|---:|---:|---:|
| Fest |568|3527|246|297|26|945|
| O |587|3557|270|312|25|945|
| F |618|3631|289|347|30|1033|
| OF |665|3645|325|363|31|1033|
| OP |621|3590|255|317|26|849–850|
| OFP |672|3621|300|331|28|937–938|

Nach 540 und 1.080 Updates gelingt noch keine vollständige Gruppe.
Bis dahin wurden nur verschiedene Merkmale geübt. Die vollständige
Gruppe enthält zusätzlich zwei Belegungen mit gleichen Merkmalen.

## Zusatzvergleiche

| Unterschied | Zusätzliche Gruppen | Besser | Gleich | Schlechter |
|---|---:|---:|---:|---:|
| OF gegenüber fest |66|21|5|14|
| F gegenüber fest |50|21|11|8|
| OF gegenüber F |16|15|8|17|
| OFP gegenüber OP |14|14|7|19|
| OFP gegenüber fest |34|19|4|17|

Mit Oja gewinnt die Bildung von Synapsen 51 Gruppen, ohne Oja
50. Die Differenz dieser Effekte beträgt eine Gruppe bei 480 möglichen.
Im kleineren Suchversuch hatte F allein noch 22 von 240 Gruppen
verloren. Die stärkere Aussage, beide Verfahren müssten zugleich
eingeschaltet werden, ergibt sich aus diesen Daten nicht.

Bei aktivem Pruning ist der Unterschied mit und ohne Neubildung kleiner.
OFP hat einige Kanten weniger als der feste Graph und ein höheres
Gesamtergebnis. Die Frage nach der Platzierung neuer Synapsen bleibt
offen, weil die gleichzeitigen Änderungen an Gewichten und Struktur
diesen Vergleich beeinflussen können. Eine Kontrolle mit gleicher
Anzahl zusätzlich gebildeter Kanten ist dafür nötig.

## Nachprüfung

[Antworten, Messwerte und Verläufe](dialog-words/formation.json.gz).
240 Läufe zu je 2.160 Updates, 51.840 Folgen, 103.680 Zielzeichen,
362.880 Übergängen und 777.600 Takten. Insgesamt 2.889,06 CPU-s
für Training, 28,26 CPU-s für die Ausgabe und 1,79 CPU-s für den
Export, maximal 43.264 KiB RSS je Prozess. Bis zu vier parallele
Prozesse des Versuchs auf dem Ryzen 9 7900X.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_formation.py" docs/benchmarks/dialog-words/formation.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_formation.py" "$root/formation.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run"
~~~
