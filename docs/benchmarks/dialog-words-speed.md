# Die Kopierregel überträgt sich auf neue Zweierfolgen

**465 von 480 neuen Namen** stimmen einschließlich Punkt. Für
226 von 240 Paaren stimmen beide Richtungen. Alle 20 Startgraphen
lösen mindestens zehn ihrer zwölf Paare vollständig und behalten
alle zwölf Einzelzeichen. Der [Versuchsplan](dialog-words-speed-protocol.md)
verlangte dafür 16 bzw. 18 Graphen. Diese Übertragung reicht über
die [Entwicklungsgraphen](dialog-words-development.md) hinaus.
Die Namen bestehen weiterhin aus zwei vertrauten Zeichen im selben
Aufgabenformat.

## Zwei Faktoren

20 neue Startgraphen 16548 bis 16567. Bei jeweils gleichem Graphen
werden die Zahl unterschiedlicher Übungspartner pro Buchstabe und
die Dauer jedes Eingabeereignisses variiert. Bei den Verdopplungen
wird zum Beispiel `DD?` mit `DD.` beantwortet, obwohl DD nie als
Name vorkam. Die Antworten entstehen autoregressiv aus allen 17
Ausgangsaktivitäten. Kein Reiz außerhalb des Alphabets ist nötig.

| Partner | Takte | Geübte Namen | Neue / 480 | Beide Richtungen / 240 | Verdopplungen / 240 | ≥ 10 Paare bei ... von 20 |
|---:|---:|---:|---:|---:|---:|---:|
|3|4|720/720|171|32|193|0|
|3|2|720/720|393|163|239|7|
|9|4|2105/2160|336|118|201|1|
|9|2|2160/2160|465|226|240|20|

Gegenüber neun Partnern mit vier Takten steigt die Zahl vollständig
gelöster Paare bei 19 Graphen und fällt bei einem. Gegenüber drei
Partnern mit zwei Takten verbessert sie sich bei 19 Graphen und
bleibt bei einem gleich. Alle vier Bedingungen erzeugen 240/240
Einzelzeichen mit Abschluss. Bei neun Partnern mit zwei Takten
stimmen 476 von 480 Anfangsbuchstaben. Die 15 Fehler umfassen somit
vier falsche Anfänge und elf Fälle mit richtigem Anfang.

## Lerngeschwindigkeit

Zwischenstände bei neun Partnern mit je 7.776 weiteren Beispielen.
Die Zahlen verlangen beide Richtungen eines bislang nie geübten
Namens. Die Schwelle bei zwei Takten ist ab dem zweiten Messpunkt
erreicht. Wir wählen kein früheres Modell anhand der Prüfdaten aus.

| Updates | 324 | 648 | 972 | 1.296 | 1.620 |
|---|---:|---:|---:|---:|---:|
| Zwei Takte, Paare / 240 |159|218|221|224|226|
| Vier Takte, Paare / 240 |0|44|86|96|118|

Die Aufgabe verlangt stets dieselbe Operation nach demselben
Fragezeichen. Der letzte Hinweis muss hier keine Alternativen
unterscheiden. Weder die richtige Interpretation einer unbekannten
Bedeutung noch das Kopieren einer längeren Folge ist damit belegt.
Die [Wiederholung auf deutschen Python-Aufträgen](dialog-lexicon-speed-protocol.md)
prüft eine weitergehende Übertragung.

## Ressourcen und Wiederholung

[Alle 80 Läufe und 400 freie Prüfungen](dialog-words/speed.json.gz).
50 Zellen und 538 Synapsen. Pro Lauf 38.880 Folgen, 181.440
Übergänge und 110.160 Lernziele, damit je nach Reizdauer 362.880
oder 725.760 Netzwerktakte. Je Export 38.172 Byte. Der Dateiumfang
ist kein Maß für die Größe der Laufzeitpuffer.

| Partner | Takte | CPU-Sekunden aller 20 Trainingsprozesse | Höchster RSS in KiB |
|---:|---:|---:|---:|
|3|4|128,48|37912|
|3|2|66,13|36988|
|9|4|126,01|36496|
|9|2|66,50|36088|

Bis zu fünf gleichzeitige Aufrufe auf dem Ryzen 9 7900X. Zusätzlich
0,55 CPU-Sekunden für Exporte und 3,97 für Auswertungen, jeweils
höchstens 37.912 KiB. Zeit und Speicher umfassen Prozessaufwand.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_speed.py" docs/benchmarks/dialog-words/speed.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$tools/dialog_word_speed.py" "$root/test.gz" --train "$root/run" --binary "$bin"
printf '3\t45423f\n3\t42453f\n' | "$bin" raw "$root/run/nine-2/16548/model.nvt"
~~~

Der letzte Aufruf prüft `EB?` und `BE?` am ersten Startgraphen.
Die beiden Namen waren zurückgehalten. Die gemessenen Antworten
sind `45422e` und `42452e`, also `EB.` und `BE.`.
