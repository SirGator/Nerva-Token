# Das gemeinsame Üben vertauschter Python-Namen reicht nicht

**Beide Reihenfolgen im selben Batch** führen zu keinem einzigen
vollständig gelösten Umkehrpaar von 256. Mit um einen halben
Durchlauf versetzten Gegenbeispielen bleibt es ebenfalls bei null.
Das [vorab festgelegte Kriterium](dialog-mirror-protocol.md) ist
damit verfehlt. Bei der Kombination vertrauter Begriffe gelingen
216/256 und 171/256 Ausdrücke. Die Endpunkte aller Läufe werden
ausgewertet, unabhängig von der Lernkurve.

| Freie Ausgabe | Gemeinsam | Versetzt |
|---|---:|---:|
| Formal lesbarer Ausdruck / 512 |460|371|
| Richtiger Name |12|18|
| Name in umgekehrter Reihenfolge |8|21|
| Einer der beiden Buchstaben verdoppelt |361|284|
| Richtige Operation |439|365|
| Richtige Zahl |457|347|
| Richtiger vollständiger Ausdruck |11|18|
| Identische Ausgabe bei gedrehter Reihenfolge / 256 |203|183|
| Richtiger Ausdruck bei neu geordneten Satzteilen / 256 |206|224|

Die Zeilen messen verschiedene Eigenschaften derselben Antworten.
Ein Einzelbeispiel mit richtiger Operation und Zahl kann einen
falschen Namen tragen. In beiden Läufen bleibt die Verdopplung eines
Buchstabens häufig. Bereits der [Lauf ohne zusätzliche Umkehrungen](dialog-lexicon-speed.md)
hatte 35 Einzelantworten richtig. Dieser frühere Lauf unterschied
sich auch in Datenmenge, Gruppierung nach Länge und Mischung je
Epoche. Der kontrollierte Vergleich hier gilt nur für die zwei
gleich großen Datensätze mit verschobenen Beispielen.

## Kontrolle und Aufwand

Jeder Batch enthält 16 der gemeinsamen Zeilen sowie je acht
ursprüngliche und acht umgekehrte Namensaufgaben. Die
`--ordered`-Option erhält diese Batches. Beide Reihenfolgen
haben dieselbe Multimenge der 10.752 Zeilen. Das Umdrehen
geschieht am Variablenplatz der ursprünglichen Trainingsvorlage.
In `Prüfe, ob ob größer als 3 ist.` bleibt beispielsweise das
deutsche Bindewort intakt. Die Zielausdrücke entstehen allein
aus den Trainingsbeispielen. Die 64 Prüfnamen fehlen im Training.

Ein Startgraph 16464, 514 direkte Ports je Richtung, 18 Epochen,
6.048 Updates, 7.802.658 Übergänge, 1.314.774 Lernziele, zwei
Takte, CUDA mit maximal 128 zusätzlichen Füllperioden, abschließend
1.220 Neuronen und 47.620 Synapsen. RTX 3060. Der Speicher der
GPU wurde beim Training periodisch abgetastet. Der RSS bezieht
sich auf den jeweiligen Prozess.

| Archiv | Training s | RSS KiB | GPU MiB | Freie Prüfung s | RSS KiB |
|---|---:|---:|---:|---:|---:|
|[Gemeinsam](dialog-lexicon/mirror-aligned-16464.json.gz)|596,17|378624|522|5,35|296572|
|[Versetzt](dialog-lexicon/mirror-offset-16464.json.gz)|612,52|377892|330|5,38|296728|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-lexicon
for mode in aligned offset
do
  python3 -B "$tools/dialog_mirror.py" "$d/mirror-$mode-16464.json.gz"
done
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
for mode in aligned offset
do
  python3 -B "$tools/dialog_mirror.py" "$root/$mode.gz" --train "$root/$mode" --arm "$mode" --device 0
done
~~~
