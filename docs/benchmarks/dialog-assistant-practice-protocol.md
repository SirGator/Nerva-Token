# Gemeinsames Training von neun Aufgabenbereichen

Festgelegt nach der Prüfung der Tokenzerlegung und vor dem ersten
gemeinsamen Trainingslauf. Für die [1.888 Prüfaufgaben](dialog-assistant-transfer-protocol.md)
läuft zusätzlich eine getrennte Referenzmessung auf der CPU. Die Auswahl
der Trainingsfragen und Bewertungskriterien ist in `8d9dd6c` festgehalten.
Keine Ausgabe der Referenz geht in die Übungen ein.

## Welche Zeichen kann das Netz überhaupt ausgeben?

Der [Überblick der Tokenports](dialog-assistant/ports.json.gz) verwendet
nur die 12.544 Übungsfragen und ihre Antworten zur Bestimmung der
Zerlegungen. Ausgehend von 256 Bytes und den zwei Ereignissen Antwortbeginn
und Ende führt der Tokenizer wiederkehrende benachbarte Teile innerhalb
lexikalischer Grenzen zusammen. Die Tabelle zeigt die Zahl der verschiedenen
beobachteten Textports ohne die beiden Ereignisse, die Zahl der Übergänge
und die Zahl der Zielereignisse einschließlich Stopp pro Epoche.

| Zusammenführungen | IDs | In Eingaben | In Antworten | Übergänge | Ziele | Neuronen zu Beginn | Synapsen zu Beginn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 258 | 121 | 101 | 845.876 | 95.882 | 708 | 25.770 |
| 128 | 386 | 241 | 181 | 493.020 | 71.997 | 964 | 36.650 |
| 256 | 514 | 364 | 230 | 418.606 | 61.059 | 1.220 | 47.530 |
| **384** | **642** | **470** | **280** | **386.592** | **58.183** | **1.476** | **58.410** |
| 512 | 770 | 596 | 349 | 382.564 | 57.986 | 1.732 | 69.290 |
| 768 | 1.026 | 836 | 433 | 379.691 | 57.780 | 2.244 | 91.050 |
| 1.024 | 1.282 | 1.060 | 479 | 377.996 | 57.677 | 2.756 | 112.810 |

Wir wählen den kleinsten geprüften Wert, bei dem alle 1.536 Wortantworten
und alle 1.536 Antworten auf die zeitlichen Änderungen jeweils nur ein
Texttoken erfordern. Der Wechsel zu 512 spart dann noch 1,04 % der
Übergänge und benötigt 256 weitere Ein- und Ausgabeneuronen.

Für die gewählte Variante haben alle 16 Kunstwörter mindestens eine
Zerlegung ausschließlich in bereits als Ziel verwendete Ports. Dasselbe
gilt für 62 der 64 erwarteten Textstellen. Die [Kontrolle](tools/dialog_assistant_tokens.py)
erlaubt dabei alle Zerlegungen innerhalb des Antwortlimits. Eine solche
Zerlegung garantiert keine erlernte Antwort. Umgekehrt kann ein Neuron
ohne positives Trainingsziel grundsätzlich trotzdem feuern.

## Welche Lernmechanismen helfen gemeinsam?

Die Hauptbedingung `all` verwendet drei Phasen, lokale Lernvorgänge nach
Oja, Zellwachstum, die Bildung neuer Verbindungen und Pruning. Die drei
Vergleiche bilden mit ihr einen vollständigen Zweifaktorenversuch. Alle
starten mit 17034. Die 642 Eingabe- und 642 Ausgabezellen sind feste
Teile des Graphen, 192 weitere Neuronen liegen im Kern. Es gibt keine
trainierbare Einbettung oder externe Ausgabematrix. Jede Frage beginnt
in Ruhe. Während der ganzen Frage und der freien Antwort läuft das
Netz bei zwei Schritten je Reiz durch.

| Lauf | Lokale Gewichtsänderung nach Oja | Strukturelle Entwicklung |
| --- | --- | --- |
| `all` | Ja | Ja |
| `oja` | Ja | Aus |
| `structure` | Aus | Ja |
| `fixed` | Aus | Aus |

Auch bei `fixed` lernen die vorhandenen Grundgewichte und
Zellparameter. Die kurzzeitigen synaptischen Zustände arbeiten in
allen vier Fällen weiter. Den Einfluss der beiden langfristigen
Mechanismen beurteilen wir bei gleichen Übungen, Zielereignissen,
Anfangsgraphen und Lernschritten. Der Rechenaufwand darf sich durch
unterschiedliche Strukturen ändern und wird getrennt ausgewiesen.

24 Epochen mit 196 Updates zu je 64 Fragen, insgesamt 301.056
Präsentationen, 9.278.208 Übergänge und 1.396.392 Zielereignisse.
Die strukturelle Entwicklung und das lokale Lernen nutzen die
[bestehenden Phasengrenzen](../neural-dialog.md#einzelne-lernverfahren-vergleichen).
Nach den Epochen 6, 12, 18 und 24 prüfen wir die freien Antworten
auf 832 feste Übungsfragen und separat auf die 1.888 Entwicklungsfragen.
Der letzte Stand erhält zusätzlich die [frühere Assistentenprüfung](assistant-protocol.md)
als Regressionstest. Für jede generierte NERVA-Antwort werden die
aufgezeichneten Port-IDs gegen den ausgegebenen Text geprüft.

Primär gilt das vorab festgelegte breite Entwicklungsziel für `all`.
Wir prüfen ergänzend, ob `all` gegenüber `fixed` mindestens 20 weitere
Achtergruppen aus 192 erreicht, dabei höchstens vier vollständige
Kunstwortgruppen und höchstens zwei Textstellen verliert. Die Gegenproben
mit nur einem Faktor zeigen, ob ein möglicher Unterschied von seinem
Zusammenspiel mit dem anderen abhängt. Alle Vergleiche bei einem
Startwert bleiben Pilotbeobachtungen.

## Reproduktion

Die lokale Trainingsdatei `train.parquet` von GermanQuAD wird aus
dem [Datenplan](dialog-assistant-transfer-protocol.md) übernommen.
Die Parquet-Abfrage erfordert `duckdb`. Es wird keine Testdatei gelesen.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
d=docs/benchmarks
exe=target/release/examples/neural_dialog
python3 -B "$d/tools/dialog_assistant_tokens.py" work/ports.json.gz \
  --binary "$exe" --data "$GERMANQUAD"
for arm in all fixed structure oja; do
  python3 -B "$d/tools/dialog_assistant_practice.py" "work/$arm-17034.json.gz" \
    --data "$GERMANQUAD" --binary "$exe" --arm "$arm" --train "work/$arm-17034"
done
~~~

Bei einem bereits trainierten lokalen Netz kann `--evaluate` anstelle
von `--train` die gespeicherten Zustände erneut prüfen. Zur Auswertung
eines fertigen Messarchivs genügen dessen Pfad und `--data`.

[Trainingslauf](tools/dialog_assistant_practice.py) · [Prüfung der Portfolge](tools/test_dialog_assistant_tokens.py) · [Prüfung der Bedingungen](tools/test_dialog_assistant_practice.py)
## Gepaarte Auswertung

Die [gemeinsame Prüfung](tools/dialog_assistant_joint.py) liest die vier
Archive `all-17034.json.gz`, `fixed-17034.json.gz`, `oja-17034.json.gz`
und `structure-17034.json.gz`. Sie prüft alle vier mit dem einzelnen
Messprotokoll und vergleicht zusätzlich die Prüfsummen von Trainingsdatei
und ausführbarem Programm. Für jede Kennzahl werden die Gewinne durch
lokales Lernen mit und ohne Wachstum, die Gewinne durch Wachstum mit und
ohne lokales Lernen und die Differenz der Gewinne ausgegeben.

Für denselben Auftrag in zwei Formulierungen zählt `both` die einzelnen
übereinstimmenden Erfolge. `eight` verlangt davon alle vier Varianten pro
Gruppe. Die Spalten `both lost gained neither` beschreiben beim Wechsel
zwischen zwei Zuständen die vorher und nachher gelösten, die verlorenen,
die hinzugewonnenen und die beide Male ungelösten Fälle. Diese ergänzende
Analyse unterscheidet den Erhalt einzelner Fähigkeiten von einer stabilen
Gesamtzahl. Sie ändert keine Erfolgsschwelle.

~~~sh
python3 -B docs/benchmarks/tools/dialog_assistant_joint.py work \
  --data "$GERMANQUAD" --reference work/reference
~~~

Ohne `--reference` werden allein die vier neuronalen Läufe verglichen.
Das Programm startet kein Modell. [Kontrolltests](tools/test_dialog_assistant_joint.py)
