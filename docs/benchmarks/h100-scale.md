# H100 · Feste Token-Eingaben bei einer Million Zellen

Alle vier Eingaben C bis F erlaubten bei 135 Tokens einen gemeinsamen
Fast-Trainingsschritt mit festem Eingang und trainierbarem Sprachkopf.
Bei 32.768 Tokens gelangen mit E und F ebenfalls je ein Update.
Für C beschränkte sich der große Versuch auf Aufbau und Vorhersage.

[Messwerte](h100-scale.tsv) · [Programm](../../examples/token_input_scale.rs) ·
[Eingabecodes](../../examples/fast_language/input_codes.rs) ·
[Versuchsplan der Sprachaufgabe](h100-protocol.md)

## Aufwand pro Prozess

Jede Zeile enthält einen eigenen CPU-Lauf. Die Zeiten betreffen zwei
Vorhersagen und gegebenenfalls einen zusätzlichen Trainingsschritt
mit denselben zwei Zielen. Die Speicherwerte sind die bis zur
jeweiligen Phase erreichten Prozessspitzen einschließlich Aufbau
unter Linux (`VmHWM`). Der Aufbau umfasst Graph, Import, Kalibrierung
und Installation der Eingabe. Die [Rohdaten](h100-scale.tsv)
enthalten seine Dauer separat.

| Vokabular | Code | Eingänge aktiv / gesamt | Vorhersage | Update | Bis Vorhersage | Bis Update |
|---:|:---:|---:|---:|---:|---:|---:|
| 135 | C | 1 / 251 | 0,300 s | 2,792 s | 6,47 GiB | 7,14 GiB |
| 135 | D | 250 / 251 | 0,303 s | 2,759 s | 6,47 GiB | 7,14 GiB |
| 135 | E | 16 / 251 | 0,767 s | 4,318 s | 6,47 GiB | 7,14 GiB |
| 135 | F | 125 / 251 | 0,291 s | 4,548 s | 6,47 GiB | 7,14 GiB |
| 32.768 | C | 1 / 32.768 | 0,350 s | – | 10,62 GiB | – |
| 32.768 | E | 16 / 128 | 0,326 s | 4,285 s | 6,49 GiB | 7,20 GiB |
| 32.768 | F | 64 / 128 | 0,350 s | 3,265 s | 6,49 GiB | 7,20 GiB |

Alle Eingabetabellen liegen dicht in FP32 vor. Bei 135 Tokens kostet
jede Tabelle 135.540 Byte. Bei 32.768 Tokens belegt die Einheitsmatrix C
**4 GiB**. E und F belegen je **16 MiB**, weil ihre Breite 128 beträgt.
Die Zahl aktiver Kanäle ändert bei gleicher Breite den Speicher dieser
Darstellung nicht. Ein direkter Zugriff per Index könnte C ohne dichte
Einheitsmatrix realisieren. Der Pilot verwendet die vorhandene Tabelle.
Der Ausgang mit 64 Merkmalen, Matrix und Bias kostet zusätzlich
35.100 Byte bzw. 8,125 MiB. Diese Tabellenwerte schließen Trainings-
und Arbeitsdaten aus.

## Reichweite und Aussagekraft

Der [Framework-Graph](../../examples/fast_language/scale.rs) hat vier
Millionen gerichtete Kanten. Jede Zelle sendet auf dem Ring an ihre
nächsten vier Nachbarn. Eingang $i$ sitzt auf Zelle $4i$,
Auslesezelle $j$ bei Eingabebreite $W$ auf $4\lfloor jW/64\rfloor+1$.
Die Messung verwendet Seed 13501 und die Folge
$0,\lfloor V/2\rfloor,V-1$ bei Vokabulargröße $V$. Die ersten beiden
IDs sind die Eingaben, die letzten beiden die vorgegebenen Ziele.
Jede Vorhersage umfasst vier Ticks und sämtliche $V$ Logits.

Die erste Eingabe erreicht ihre Zelle im ersten Tick. Bis zur Auslese
bleiben drei Übertragungen über höchstens zwölf Ringpositionen.
Bei C mit 32.768 Eingängen können so nur 190 von ihnen innerhalb
eines Tokens eine Auslesezelle erreichen. Die beiden verwendeten
Eingänge gehören dazu. **Die Probe belegt die Ausführung und den
Speicherbedarf für dieses Layout.** Sie prüft weder die Nutzbarkeit
jedes Tokens noch die Sprachqualität oder das Training langer Folgen.

Wie bei [H99](h99-scale.md) importieren wir den Graphen über
`TokenModel::from_network`. H99 nutzte 64 Eingänge und andere
Zellzuordnungen. In H100 bleiben die Auslesebreite und die
Fast-Regel gleich. Direkt vergleichbar sind C–F bei 135 Tokens
sowie E und F bei 32.768 Tokens. Ein Breitenwechsel verändert
auch die Auslesepositionen, die Zufallsinitialisierung des Kopfes
und die Kalibrierung. Die Wandzeiten auf einem Ryzen 9 7900X
unter wechselnder Nebenlast erlauben keine Rangfolge der Verfahren.
Bei der [vollständigen Wiederholung](h100-scale.repeat.tsv) dauerte
der Schritt mit F und 135 Tokens beispielsweise 2,596 statt 4,548 s.
Alle 13 Felder bis einschließlich der Updateanzahl stimmten in
allen sieben Läufen exakt überein, einschließlich der Verluste.

## Reproduktion

Vom Repository-Stamm mit Bash, Rust und dem benachbarten
[NERVA-Framework](https://github.com/SirGator/NERVA/tree/e12bd0c0f0bd710435e0f4f2c3d8133e4f073889)
unter Linux ausführen. Die Prozesse laufen seriell mit je 28 GiB
virtuellem Adressraum als Obergrenze. Das Programm prüft die
Eingabenorm nach Skalierung, Anzahl und Endlichkeit aller Logits
und beim Update die exakte Übereinstimmung des Ausgangsverlusts
sowie den Erhalt beider genutzten Eingabezeilen. Der Dateivergleich
lässt Zeiten und Prozessspitzen aus.

~~~bash
set -euo pipefail
cargo build --release --locked --example token_input_scale
out=$(mktemp -d)
(
    ulimit -c 0
    ulimit -v 29360128
    for arm in c d e f; do
        target/release/examples/token_input_scale 135 "$arm" > "$out/135-$arm.tsv"
    done
    for arm in c e f; do
        target/release/examples/token_input_scale 32768 "$arm" > "$out/32768-$arm.tsv"
    done
)
awk 'FNR == 1 && NR != 1 {next} {print}' "$out"/135-*.tsv "$out"/32768-*.tsv > "$out/scale.tsv"
for data in docs/benchmarks/h100-scale{,.repeat}.tsv; do
    cmp <(cut -f1-13 "$data") <(cut -f1-13 "$out/scale.tsv")
done
cat "$out/scale.tsv"
~~~
