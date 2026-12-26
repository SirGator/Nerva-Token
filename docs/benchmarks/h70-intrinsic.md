# H70 · Intrinsische Schreibentscheidung

Die ausgewertete Regel verwendet die lokale Aktivität und die vorhandene
Kantenspur. Die Retention beträgt 0,9995 pro Token. Die Regel wurde
weder auf die Auswertung abgestimmt noch über den Sprachverlust trainiert.

## Abruf aus einem mehrdeutigen Eingabestrom

Der Vergleich verwendet die zehn Graphinitialisierungen und zwei
Füllfolgen aus [H70-B2](h70-stream.md). Beide Aktivitätsresets bleiben
erhalten. Ein eigener linearer Ausgabekopf liest die Antworten des
intrinsischen Pfads. Er wird mit den vorhandenen Trainingsbelegungen
bei 0 und 16 Distraktoren trainiert. Der Schreibpfad selbst erhält
weder diesen Ausgabekopf noch Rollenlabels oder eine Positionsmaske.
Für die Löschkontrolle wird dieselbe Anfrage nach Entfernen der Spur
mit demselben Ausgabekopf ausgewertet. Schreibanzahlen pro Token
stehen für die intrinsische Regel auf `NA`, weil jede Kante separat
entscheidet.

| Mehrdeutige Füllfolge | Einzelabrufe / 19.200 | Abfragepaare / 19.840 | Schreibpaare / 2.560 |
|---|---:|---:|---:|
| Intrinsische Regel | 5.984 | 1.776 | 0 |
| Intrinsische Spur gelöscht | 6.784 | 1.440 | 0 |
| Gelernte Paarregel aus H70-B2 | 5.808 | 1.712 | 0 |
| Vorgegebene Schreibpositionen | 18.446 | 18.268 | 2.254 |

Die intrinsische Regel löst in keiner der fünf Füllbedingungen ein
Schreibpaar. Auch bei eingestreuten eindeutigen Paaren erreicht sie
6.032 Einzelabrufe, gegenüber 6.784 nach dem Löschen der Spur.
Somit zeigt der Versuch keine zuverlässig nutzbare Speicherung mit
dieser Regel und diesem Ausgabekopf. Welche Fehler auf die Aufnahme,
die Füllstrecke oder den Abruf entfallen, wurde hier nicht isoliert.
Alle 600 älteren Kontrollzeilen stimmen mit H70-B2 überein.
[200 zusätzliche Messzeilen](h70-intrinsic-stream.tsv)

```bash
cargo run --locked --release --example key_value_recall -- --h70-stream 801
```

## Buchtext mit eingefrorenen Gewichten

Zwei bestehende Medium-Exporte nach 4.096 Updates (Seeds 37 und 91).
Je Buch und Seed wurden vier disjunkte Passagen mit 256 Warmup-Tokens
und 128 Zielübergängen ausgewertet. Das entspricht 512 Zielen pro
Tabellenzeile. Alle Bedingungen verarbeiten dieselben Eingaben.
Der Löscharm setzt nur die Spur zwischen Warmup und Auswertung zurück.
Anschließend darf sie sich wieder aufbauen.

| Seed | Buch | Nur Backbone | Intrinsische Spur | Spur am Übergang gelöscht |
|---:|---|---:|---:|---:|
| 37 | PG514 | 5,944409 | 5,944459 | 5,944405 |
| 37 | PG55 | 5,732257 | 5,732358 | 5,732282 |
| 91 | PG514 | 5,953699 | 5,953652 | 5,953702 |
| 91 | PG55 | 5,712284 | 5,712294 | 5,712278 |

Der Verlust ist in Nats pro Ziel angegeben. Die aktive Spur erhöht ihn
in drei der vier Vergleiche geringfügig. Die größte absolute Änderung
gegenüber dem Backbone beträgt rund 0,00010 Nats. Das Löschen der Spur
am Übergang liefert ebenfalls keinen konsistenten Effekt. Dieser Pilot
prüft den unmittelbaren Einfluss auf eingefrorene Sprachmodelle auf
zwei bereits im Projekt verwendeten Büchern. Die nächsten Tokens
stammen jeweils aus dem Buch.

[Einzelpassagen](h70-intrinsic-books.tsv) ·
[Auswertungscode](../../examples/train_text/intrinsic_trace.rs)

```bash
cargo run --locked --release --features checkpoint --example train_text -- \
  --intrinsic-trace-book MODEL.nt BOOK.txt
```

NERVA `80ffe57`. Archivprüfsummen SHA-256 für Seed 37 und 91:

```text
8325fcf32b829c6d6970af1434c8fb04a0e7e104409203b971292d1ed967c6d7
72db3cde5a95cc13cc9b50819d981738d00f261682a2a1012ec269fd51fd5190
```

[H70-C](h70-diagnosis.md) trennt den Sofortabruf, den Zerfall, die Wirkung
späterer Schreibvorgänge und die Anpassung des Lesekopfs.
