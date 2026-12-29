# Wirkt die zustandsabhängige Zellregel bei Kurzantworten?

Die [vorhandene Aktualisierungsregel](../neural-dialog.md) verändert
das Zusammenspiel von alter Aktivität und neuem Reiz in sämtlichen
Zellen. Nur drei gemeinsame trainierbare Zahlen kommen zum Graphen
hinzu. Die Tabelle zeigt den **Entwicklungslauf 16452** bei 951.144
Übergängen und 255.000 überwachten Tokens je Variante. Es gelten
die [Übungsaufgaben](dialog-practice.md) und die dort definierten
Prüfungen auf exakte Fortsetzung.

| Start (r, a, c) | Kombination /786 | Python-Ausdruck /96 | JSON /48 | Änderung /48 | Neuer Wortlaut /738 | Abbruch oder ungültig /1.524 |
|---|---:|---:|---:|---:|---:|---:|
| Ohne |392|4|0|12|178|0|
| (0, 0, 0) |434|4|4|35|50|36|
| (−1, 4, −0,5) |538|87|9|37|43|46|
| (0, 8, −2) |453|47|0|44|20|35|
| (3, −4, 0,5) |231|1|0|22|42|33|

**Das Übertragen der Ausdrucksaufgabe auf neue Formulierungen gelingt
keiner Variante** (jeweils 0/36). Die Ausdrucksaufgabe verlangt nur
Ausdrücke mit einem kurzen Variablennamen und einer Ziffer. Sie ist
keine Prüfung von Programmierfähigkeit im Allgemeinen. Die Wiederholung
ohne Zellregel lieferte denselben Archivhash wie der frühere Lauf vor
der Erweiterung der CUDA-Kerne.

Die zweite Einstellung mit Zellregel endet bei (−1,0701, 4,1389,
−0,9571). Von den 48 JSON-Antworten haben elf das richtige Format,
davon neun auch beide richtigen Werte. Ohne Regel stimmt bei 46
die Form, bei keiner auch der Inhalt. Eine reine Syntaxwertung würde
also eine andere Variante begünstigen. Beim neuen Wortlaut fallen
die Wortaufgaben von 163 auf 10 Treffer von 288.

Die fünf Trainingsläufe dauerten zusammen 1.109,85 s auf der
RTX 3060 mit CPU-Anteilen. Maximal beobachtet wurden 380.084 KiB
Prozess-RSS und 330 MiB GPU-Speicher pro Prozess bei 500 ms
Abtastintervall. Die [Aufzeichnung](dialog-gate.json.gz) umfasst
Einzelantworten, Lernkurven einschließlich der drei Koeffizienten,
Prozesskosten und Prüfsummen. Das [Bestätigungsprotokoll](dialog-gate-protocol.md)
trennt die Auswahl von der Prüfung mit neuen Graphen.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_gate.py" docs/benchmarks/dialog-gate.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint,cuda
python3 -Bu "$tools/dialog_gate.py" vorversuch.gz --train vorversuch
python3 -Bu "$tools/dialog_gate.py" neue-graphen.gz --train neue-graphen --confirm
~~~

## Bestätigung auf sechs zusätzlichen Startgraphen

Die [festgelegte Prüfung](dialog-gate-protocol.md) ist abgeschlossen.
Jeweils links ohne Zellregel, rechts mit Startwerten (−1, 4, −0,5).
Die Zielfragen sind in allen Durchgängen gleich. Die sechs Graphen
bilden die Einheiten für die Beurteilung der Reproduzierbarkeit.

| Seed | Python-Ausdruck /96 | Kombinationen /786 | Neuer Wortlaut /738 | Limit oder ungültig /1.524 |
|---|---:|---:|---:|---:|
| 16453 | 0 → 57 | 393 → 515 | 88 → 56 | 0 → 110 |
| 16454 | 3 → 68 | 392 → 523 | 106 → 52 | 2 → 128 |
| 16455 | 2 → 90 | 387 → 509 | 165 → 52 | 1 → 52 |
| 16456 | 1 → 56 | 381 → 544 | 114 → 84 | 8 → 192 |
| 16457 | 7 → 93 | 380 → 549 | 132 → 33 | 2 → 176 |
| 16458 | 5 → 64 | 370 → 506 | 140 → 84 | 0 → 66 |
| Summe | 18 → 428 | 2.303 → 3.146 | 745 → 361 | 13 → 724 |

Der durchschnittliche Gewinn bei den Ausdrücken ist **68,33 von
96 je Graph**. Alle sechs Unterschiede sind positiv. Damit ist das
primäre Kriterium erfüllt. Die für diese Aufgaben getrennt geforderte
Übertragung auf andere Formulierungen scheitert mit **0 von 216**
in beiden Gruppen.

Bei neuem Wortlaut gehen allein in den Wortaufgaben 443 Treffer verloren
(627 → 184). Bei Änderungen eines Sachverhalts steigt die Zahl dagegen
von 13 auf 76. In den 9.144 Prüfantworten pro Gruppe zählen wir 7 → 678
Längenlimits sowie 6 → 46 ungültige Ausgaben. Die getestete Zellregel
hat damit eine reproduzierbare Stärke und erhebliche Nachteile für
den allgemeinen Einsatz.

Im [Archiv](dialog-confirm.json.gz) liegen alle Antworten,
Prüfsummen, Lernkurven und Einzelkosten. Das Training dauerte
zusammen 2.811,78 s mit maximal 380.432 KiB RSS und beobachteten
330 MiB GPU-Speicher pro Prozess. Ein Teil der CPU-Zeit fiel mit dem
[Lesetest](german-reading.md) zusammen. Keiner der sechs Graphen
ging in die vorherige Auswahl der Startwerte ein.

~~~sh
python3 -B docs/benchmarks/tools/dialog_gate.py docs/benchmarks/dialog-confirm.json.gz --confirm
~~~
