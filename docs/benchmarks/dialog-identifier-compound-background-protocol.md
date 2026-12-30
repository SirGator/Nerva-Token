# Wirken wechselnde Vorspänne beim Lernen neuer Python-Namen?

Vor den neuen Läufen. Das [eingefrorene Netz](dialog-identifier-compound-prefix.md) erreicht 61 von 96 Treffern ohne Zusatz und 21 mit der Bitte, einen Ausdruck ohne Zuweisung und ohne Markdown zu schreiben. Nur neun Aufgaben gelingen in allen fünf sprachlichen Bedingungen. Ein [früherer Versuch](dialog-background.md) mit einfacheren Antworten lieferte Hinweise auf einen Nutzen kurzer, zufällig gewählter Textabschnitte im Training. Hier testen wir diesen Ansatz auf neuen zusammengesetzten Namen.

## Was gleich bleibt

Wir übernehmen die [Übungen](dialog-identifier-compound-protocol.md) von `mix` einschließlich Start 16464, Aufteilung der Namen, Reihenfolge, Phasen, fester Zuordnung der 514 Eingangs- und 514 Ausgangsneuronen und aktiver lokaler Schreibdynamik. Alle Netze erhalten 4.536 Updates zu 32 Fragen mit 999.270 Antwortzielen. Unbekannte Namen, deren Umkehrungen und die fünf Prüfbedingungen bleiben außerhalb der Auswahl der Übungsabschnitte. Das Prüfprogramm kontrolliert, dass kein zusammengesetzter Testname und kein vollständiger sprachlicher Vorspann im Hintergrundtext vorkommt. Einzelne Token dürfen sich überschneiden.

| Bedingung | Vor jeder Übungsfrage | Übergänge im Training |
| --- | --- | ---: |
| `mix` | Ursprünglicher Start aus Ruhe | 6.179.670 |
| `stream` | Je zwei Übungen im selben Gespräch | 6.252.246 |
| `quiet` | Wechselnde Dauer ohne äußeren Reiz | 6.179.670 |
| `spaces` | Leerzeichen, letzter Reiz Zeilenumbruch | 7.268.310 |
| `prose` | Abschnitt aus Fließtext, letzter Reiz Zeilenumbruch | 7.268.310 |

`mix` und `stream` sind bereits trainierte Vergleichsnetze. In den drei neuen Bedingungen kommen je acht Updates vier mit ursprünglichem Start und je eines mit 8, 16, 32 oder 64 zusätzlichen Schritten vor. Das ergibt je Lauf 2.177.280 zusätzliche neuronale Schritte über alle Übungen. Die Reihenfolge für die Ruhezeiten wird gesondert gemischt. `spaces` und `prose` nutzen dieselben Zeitpunkte. Die 4, 8, 16 oder 32 zusätzlichen Tokens je betroffener Frage haben Zielgewicht null, können aber den weiteren Zustand und die Entwicklung beeinflussen. Bei der Prüfung enden die Vorspänne mit Leerzeichen.

Für `prose` verwenden wir dieselben 512 Textabschnitte aus dem Trainingsteil von [GermanQuAD](https://huggingface.co/datasets/deepset/germanquad) von [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741) wie im früheren Versuch. Die [Aufbereitung](tools/dialog_background.py) vereinheitlicht Zwischenräume, wählt kurze Dokumente per Prüfsumme und verwendet weder Fragen noch Antwortmarkierungen. Die Datei wird lokal rekonstruiert.

## Gemeinsame Entscheidung

Der Test verwendet dieselben 96 Aufgaben wie der [Referenzvergleich](dialog-identifier-compound-reference.md). Ein Treffer erfordert einen gültigen Ausdruck mit richtigem Namen, Operation, Zahl und Stopp unter **allen fünf** Bedingungen. Die Bedingungen umfassen die unveränderte Frage, die Präzisierung, ihre Umstellung, einen Satz über Wolken und einen allgemeinen Aufgabenhinweis. Die fünf Versuche beginnen jeweils unabhängig, das Netz läuft zwischen Vorspann und Antwort durch. Zusätzlich berichten wir, wie viele Vierergruppen für beide Namensrichtungen mit und ohne abschließenden Punkt durchgehend gelingen.

Am Ende der 18. Epoche muss `prose` gemeinsam folgende Bedingungen erfüllen.

* Mindestens 40 von 96 Aufgaben in allen fünf Fassungen, mindestens 16 mehr als `mix` und acht mehr als `spaces`.
* Ohne Vorspann mindestens 50 der 96 Aufgaben und 72 von 192 vollständigen Vierergruppen im größeren Test über alle Operatoren.
* Gegenüber `mix` höchstens 103 verlorene Treffer auf 2.048 gemeinsamen Programmieraufgaben.

`stream`, `quiet`, andere Satzstellungen, der Zwischenstand nach Epoche neun und Eingriffe in die Zell- und Synapsenzustände dienen der Diagnose. Ein einzelner Start und ein schon untersuchtes Testfeld dienen der Entwicklung. Die Frage, ob das Netz einen **relevanten** Vorspann nutzen kann, bleibt getrennt.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_background.py" work \
  --arm prose --root work/graph-prose --prose work/background.txt \
  --binary target/release/examples/neural_dialog
python3 -B "$d/tools/dialog_identifier_compound_background.py" "$d/dialog-lexicon"
~~~

[Training und Auswertung](tools/dialog_identifier_compound_background.py) · [Prüfung der Bedingungen](tools/test_dialog_identifier_compound_background.py)
