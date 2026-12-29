# Welche Änderung hilft beim Unterscheiden von AB und BA?

[Prüfplan](dialog-words-rates-protocol.md) ·
[Auswertung](tools/dialog_word_rates.py) ·
[320 Trainingsverläufe und freie Antworten](dialog-words/rates.json.gz)

**Beide vorab festgelegten Vergleiche verfehlen ihr Ziel.** Bei fester
Struktur und Schreibstärke 0,65 bringt ein späterer Wechsel mit gleicher
großer Lernratensumme 7 zusätzliche Umkehrungen. Neun Starts gewinnen,
fünf bleiben gleich und sechs verlieren. Mit frühem Wechsel bringt eine
höhere Anfangsrate 76 zusätzliche Umkehrungen. Elf Starts gewinnen,
acht bleiben gleich und einer verliert. Geplant waren jeweils mindestens
48 zusätzliche Erfolge, zwölf verbesserte Starts und 2.280 weitere
vollständige Paare.

## Unbekannte Namen

Jeder Eintrag zählt über 20 Starts die vollständigen Umkehrungen von
240 und die weiteren vollständigen Paare von 2.400. Pro Paar müssen
acht freie Antworten stimmen. Die Änderung der Datenreihenfolge aus
dem [früheren Versuch](dialog-words-names.md) bleibt hier konstant.
Alle Graphen durchlaufen 1.224 Updates mit verschiedenen Zuordnungen,
dann 1.224 mit allen Zuordnungen.

| Wechsel und Summe | Fest mit Schreiben | Fest ohne Schreiben | Plastisch mit Schreiben | Plastisch ohne Schreiben |
|---|---:|---:|---:|---:|
| Früh, 5,814 | 7 / 2381 | 21 / 2393 | 0 / 2317 | 1 / 2382 |
| Spät, 5,814 | 23 / 2399 | 52 / 2398 | 4 / 2380 | 1 / 2375 |
| Früh, 8,262 | 83 / 2385 | 105 / 2382 | 73 / 2371 | 62 / 2396 |
| Spät, 8,262 | 90 / 2400 | 123 / 2398 | 13 / 2388 | 20 / 2399 |

Bei früher Stabilisierung, fester Struktur und aktiven Schreibvorgängen
erklärt die größere nominelle Lernratensumme einen erheblichen Teil
des zuvor [beobachteten Unterschieds](dialog-words-phases.md).
Sie entspricht keiner gemessenen Strecke im Parameterraum. Das Ergebnis
ist empfindlich gegenüber dem Start. Selbst der größte explorative Wert
von 123 erreicht nur bei sieben der 20 Starts mindestens zehn
Umkehrungen und 114 andere vollständige Paare.

**Wachstum** verändert die Wirkung der Zeitplanung. Bei großer Summe und
aktiven Spuren sinkt das Ergebnis mit späterem Wechsel von 73 auf 13.
Die Anzahl zusätzlicher Zellen steigt dabei von 31 auf 62. Zugleich
ändern sich lokale Lernphase, Bildung und Abbau von Synapsen. Der
Versuch isoliert keine dieser Ursachen. Ein Abschalten des Schreibens
bleibt eine Diagnose. Für diese neue Architektur bleibt die
kurzzeitige synaptische Dynamik während der Ausgabe aktiv.

## Nachvollziehen

Jeder Start 16708–16727 verwendet dieselben 58.752 Beispiele pro
Variante. Gemessen wurden 5.759,5 CPU-Sekunden Training, 717,1
CPU-Sekunden freie Ausgabe und 3,4 CPU-Sekunden Einfrieren.
Maximaler gemeldeter RSS je Kindprozess 61.916 KiB. Der feste Graph
behält 54 Neuronen und 945 Synapsen. Der plastische endet mit 85 oder
116 Neuronen und 1.282–1.658 Synapsen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rates.py docs/benchmarks/dialog-words/rates.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
ziel=$(mktemp -d)
python3 -B docs/benchmarks/tools/dialog_word_rates.py "$ziel/rates.json.gz" \
  --binary target/release/examples/neural_dialog --train "$ziel/train" --jobs 4
~~~
