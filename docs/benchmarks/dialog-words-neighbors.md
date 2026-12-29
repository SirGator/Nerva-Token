# Welche Silbe entscheidet?

**Der Graph kann jede einzelne Ersetzung erkennen und trotzdem die
Reihenfolge verwechseln.** In Start 16531 nach früher oder abwechselnder
Übung ähnlicher Namen gelingen alle 1.080 Fälle mit einer geänderten
Silbe. Bei allen 120 Fragen, die nur die beiden letzten Silben
vertauschen, gibt er fälschlich die genannte Eigenschaft aus.

Beispielsweise wird eine Frage nach `Zarafe` wie eine Frage nach
`Zafera` behandelt. Auf allen 14.112 Fragen mit Definition entspricht
das Verhalten dieser beiden Graphen exakt der nachträglich betrachteten
Regel „Gleiche erste Silbe und gleiche ungeordnete Menge der beiden
übrigen Silben“. Diese Beobachtung betrifft das Ausgabeprofil. Die
innere Rechenweise bleibt offen. Die Regel geht zu keinem Zeitpunkt
als Signal in den Graphen ein.

## Warum diese Übungsdaten?

Unter den bisherigen [24 Trainingsnamen](dialog-words-zaluko-ports.md)
gibt es unter 552 gerichteten Paaren nur zwölf Unterschiede allein
an der ersten, zwölf allein an der zweiten und keinen allein an der
dritten Stelle. Selbst ein Vergleich der ersten beiden Silben reicht
dort. Das [Kriterium in Lean](https://github.com/SirGator/NERVA_Math/blob/b2f1e91/docs/context-binding.md)
gibt an, wann eine feste Auswahl von Merkmalen eine Stelle weglassen
kann. Die Trennung von Wiederholung, ähnlicher Ablenkung und neuer
Eingabe orientiert sich an [Bakker et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2829853/).
Die Variation der Reihenfolge greift Versuche zum
[Erlernen feiner akustischer Unterschiede](https://pmc.ncbi.nlm.nih.gov/articles/PMC2664539/)
auf. Beides sind Anregungen für die Versuchsgestaltung.

Jetzt hat jeder der **36 Trainingsnamen** genau eine Alternative pro
Stelle. Die 84 übrigen Namen aus sechs Silben ohne Wiederholung sind
neu. Nach einer Definition mit Wolf oder Rabe fragt der Prüfer jeden
der 84 Namen einzeln ab. Für einen vollständigen Namen müssen alle
168 Antworten samt Punkt stimmen. Bei einer Frage ohne Definition
ist `?.` eine vereinbarte Konvention. In allen Varianten erscheint
eine solche Frage in 1/24 der Trainingszeilen.

## Was hilft?

Drei Entwicklungsstarts 16530–16532. Die Hälfte A enthält sechsmal
alle 1.260 gerichteten Paare verschiedener Trainingsnamen. B enthält
70-mal alle 108 Paare, die sich nur an einer Stelle unterscheiden.
Beide Hälften stellen gleich viele Fragen und exponieren jeden
Eingabeport und jeden Zielport genau gleich oft. Bei der Grundbedingung
A+A werden die beiden Hälften unabhängig angeordnet. Alle Varianten
mit A und B verwenden dieselben Batches, der Versuch mit Entwicklung
übernimmt auch die genaue Reihenfolge der abwechselnden Übung.

| Lernfolge | Treffer /504 | Andere Namen abgewiesen /41.832 | Vollständig /252 | Geänderte Stelle 1 /1.080 | Stelle 2 /1.080 | Stelle 3 /1.080 | Fehler bei Umstellungen /1.656 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A + A | 500 | 37.623 | 8 | 1.047 | 548 | 514 | 388 |
| A vor B | 489 | 34.800 | 1 | 1.017 | 569 | 544 | 461 |
| B vor A | 504 | 39.827 | 28 | 1.034 | 833 | 707 | 360 |
| A und B abwechselnd | 490 | 38.324 | 34 | 740 | 917 | 897 | 437 |
| A und B zufällig gemischt | 504 | 40.108 | 13 | 1.051 | 840 | 754 | 379 |
| Abwechselnd mit Strukturentwicklung | 501 | 34.055 | 12 | 735 | 914 | 899 | 533 |

Ohne vorangehende Definition stimmen bei jeder Variante alle 252
Zurückweisungen. Der abwechselnde Plan erreicht 10, 24 und 0 vollständige
Namen. Keine dieser Reihenfolgen gelingt zuverlässig. Die Ergebnisse
stützen insbesondere keine allgemeine Regel, mit den leichteren Fällen
zu beginnen. Selbst A enthält bereits eng benachbarte Namen.

Nach der späten Übung B gibt es 63, 289 und 309 der jeweils 504
Definitionsfälle, in denen eine einzelne Änderung an Stelle 1, 2 oder
3 mindestens einmal dieselbe Antwort hervorruft. Nach früher Übung B
sind es 44, 144 und 212. Eine unveränderte Antwort kann auch dann
vorkommen, wenn schon die Antwort zum passenden Namen falsch ist.
Jeder solche Fall verhindert den vollständigen Erfolg für diese
Definition. Die [nächste Prüfung](tools/dialog_word_syllables.py)
trennt Ersetzung und Vertauschung. Dort fehlt jede Umstellung eines
Testnamens in sämtlichen Trainingsfolgen.

## Reproduktion

[18 Graphen und alle Antworten](dialog-words/neighbors.json.gz).
31 Verschmelzungen aus 72 Übungstexten ergeben bei jedem Namen genau
drei Reize. 67 direkte Eingänge und 67 Ausgänge, zunächst 32 innere
Zellen und 3.801 Synapsen. Bei Entwicklung am Ende 198 Neuronen und
4.531 Synapsen. Pro Lauf 3.780 Updates mit je 24 Folgen,
2.491.020 Übergänge, 181.440 Zielentscheidungen, ein Takt je Reiz
und zwei freie Takte vor der ersten Antwort. Training 3.847,95 CPU-s,
Antworten 299,73 CPU-s und Export 0,53 CPU-s. Maximaler RSS je
Prozess 241.324 KiB, bis zu sechs parallele Läufe.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_neighbors.py" docs/benchmarks/dialog-words/neighbors.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_neighbors.py" "$root/answers.json.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run" --jobs 6
~~~
