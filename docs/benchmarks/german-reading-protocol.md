# Vollständige deutsche Absätze als Lesetest

Hier wird der erste Vergleich vor der Generierung festgelegt. Die Frage
lautet, ob ein Modell die richtige Textstelle aus einem vollständigen
deutschen Absatz selbst erzeugen kann. Die [Dialogmodelle](dialog-gate.md)
haben bisher kleine Aufgaben mit kurzen Antworten gelernt. Beide bleiben
für diesen Test eingefroren.

* Direktes Netz, Seed 16452, zwölf Epochen, Gedächtnis 0,65, ohne Zellregel,
  SHA-256 `53e2fed45d1b6a98b2b1f1c22fac204560326b75861a31a9ec49590a0f90b2a4`.
* Gleiches Rezept mit Zellregel (−1, 4, −0,5),
  SHA-256 `9a1bd6926a43a04d11d829632daa15abb93fd484aab6771deade0fae16523a4c`.
* [Lokale Qwen3.8-27B-Referenz](assistant-reference.md) in Q4_K_M,
  ohne Denkmodus. Eine mögliche Vorbelastung durch öffentliches
  Trainingsmaterial ist unbekannt.

## Daten und Auswahl

[GermanQuAD von Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741)
wird laut [Datensatzkarte](https://huggingface.co/datasets/deepset/germanquad)
unter [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) angeboten.
Die [fixierte Parquet-Fassung](https://huggingface.co/datasets/deepset/germanquad/commit/16aa458eef26a021a3ad072f0acce63b129d355a)
liegt außerhalb des Repositorys. Der [Lesetest](tools/german_reading.py)
prüft Dateihashes, 11.518 Trainings- und 2.204 Testeinträge, eindeutige
Kennungen, alle Zeichenpositionen der Referenzen und wortgleiche Fragen
sowie Absätze zwischen den beiden Teilmengen. Das Trainingsmaterial
dient hier ausschließlich der Überschneidungsprüfung.

Aus der offiziellen Testmenge je 24 Fragen mit Absätzen von 1–1.000,
1.001–2.000 und 2.001–3.200 UTF-8-Bytes. Aufsteigend nach
SHA-256 von `NERVA-gqa-1/` gefolgt von der Kennung. Jeder Absatz und
jede Frage kommt höchstens einmal vor. Die Auswahl ist unabhängig von
den Antworten. Der SHA-256-Wert der aneinandergereihten hexadezimalen
Eingabehashes ist `05f285bf6f363e9d265bfe5f4dc81f5c1be61690b4c13fef74471c018b98c842`.

Jede neue Sitzung erhält dieselbe Anweisung, den kompletten Originalabsatz
und die unveränderte Frage im Format der Funktion `prompt`. Keine
Beispielantwort, keine Auswahlvorgabe, kein Nachschlagen und kein
zweiter Versuch. Jedes Modell verwendet seine eigene Dialogsyntax und
greift bis zum Stoppsignal oder bis 96 Ausgabetokens jeweils zum
wahrscheinlichsten Token. Die Tokenmengen sind modellabhängig.

## Bewertung

Primär zählt die Zahl der 72 Antworten, die nach Entfernung von
Leerraum am Rand exakt einer Originalreferenz entsprechen. Sekundär
messen wir die höchste Wort-F1 über alle Referenzen je Frage und
mitteln diese Werte. Wir verwenden Unicode-`casefold`, `\w+` und
zählen Wortwiederholungen. Wenn beide Seiten keine Wortzeichen
enthalten, gilt exakte Übereinstimmung. Ungültiges UTF-8 ergibt
zweimal null. Antworten am Längenlimit werden im vorliegenden Zustand
bewertet. Wir weisen Stopps, Längen, Laufzeit und maximalen residenten
Speicher des Modellprozesses aus.

Das ist eine eigene Stichprobe mit eigener Bewertung. Ein Modell kann
die Bedeutung erfassen und dennoch vom Wortlaut abweichen. Ein kurzer
Treffer allein belegt kein Textverständnis. Die drei Längengruppen
enthalten verschiedene Fragen und erlauben keine isolierte Aussage
über den Effekt der Länge. Spätere Änderungen werden als Entwicklung
gekennzeichnet und separat an neuen Absätzen geprüft.

## Reproduktion

~~~sh
tools=docs/benchmarks/tools
rev=16aa458eef26a021a3ad072f0acce63b129d355a
d=/pfad/ausserhalb/des/repos/germanquad
mkdir -p "$d"
for s in test train
do
  curl -fL "https://huggingface.co/datasets/deepset/germanquad/resolve/$rev/plain_text/$s-00000-of-00001.parquet" -o "$d/$s.parquet"
done
uv venv "$d/.venv" --python python3
py="$d/.venv/bin/python"
uv pip install --only-binary=:all: --python "$py" duckdb==2.0.1
"$py" -B "$tools/german_reading.py" "$d" "$d/base-metrics.json" "$d/base.json" direct dialog-16452-base "$BASE"
"$py" -B "$tools/german_reading.py" "$d" "$d/mixed-metrics.json" "$d/mixed.json" direct dialog-16452-mixed "$MIXED"
"$py" -B "$tools/german_reading.py" "$d" "$d/qwen-metrics.json" "$d/qwen.json" reference "$REFERENCE"
"$py" -B "$tools/german_reading.py" "$d" "$d/qwen-metrics.json" "$d/qwen.json" replay
~~~

`BASE` und `MIXED` zeigen auf die beiden exportierten Dialoggraphen,
`REFERENCE` auf das [Referenzverzeichnis](assistant-reference.md).
Veröffentlicht werden die Messdateien mit Kennungen und Prüfsummen.
Die vollständigen Texte bleiben lokal für `replay`.
