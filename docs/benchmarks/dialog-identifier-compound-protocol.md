# Python mit unbekannten zusammengesetzten Namen

Vor dem ersten Training. Der [Endungsversuch](dialog-identifier-endings.md) variiert die Position und den letzten Reiz einer Anweisung. Hier prüfen wir die Reihenfolge bekannter Bestandteile unter derselben Veränderung. Alle Ein- und Ausgaben erfolgen an festen neuronalen Ports. Keine Namenstabelle zur Laufzeit, kein Kopieren im Ausgabecode.

## Aufgabe und Ausschluss von Überschneidungen

> Erhöhe den Wert um 3. Nur den Python-Ausdruck. Die Variable heißt preis_gesamt

Erwartet wird `preis_gesamt + 3`. Die Gegenfrage vertauscht nur die beiden Bestandteile. Beide Fragen kommen zusätzlich mit einem Punkt am Ende vor. Jede Antwort wird frei generiert. Der Prüfer zerlegt Python-Ausdrücke syntaktisch und führt sie nie aus.

16 bekannte Teile ergeben 120 ungeordnete Paare verschiedener Teile. Von den 120 bleiben 24 in **beiden** Richtungen vollständig außerhalb des Trainings. Die übrigen 96 tragen je 14 verschiedene Kombinationen aus Operator und Zahl in beiden Richtungen. Der Tokenizer stammt ausschließlich aus den 5.376 gemeinsamen Beispielen. Das Programm prüft vor dem Training für alle 240 Namen die exakte Zerlegung in drei einzeln geübte Ports, einschließlich `_`. Es prüft auch die Trennung der vollständigen Fragen und Antworten von den Tests.

Der Vergleich nutzt 24 neue und 24 bekannte Paare. Jedes Teil steht pro Gruppe dreimal in einem Paar und bei jeder der vier Frageformen je 24-mal an jeder Namensposition. Beide Gruppen erhalten exakt dieselben acht Rechenoperationen und Zahlen pro Paarindex. In der bekannten Gruppe ist die abgefragte Kombination aus Name, Operator und Zahl neu. Insgesamt 3.072 Fragen jeweils nach Epoche 9 und 18. Dazu 2.048 gemeinsame Programmieraufgaben am Ende.

## Versuchsplan

Start 16464, 514 Eingangs- und 514 Ausgangsports, 160 anfängliche interne Neuronen, zwei Schritte pro Token. Alle sieben Modelle verwenden 18 Epochen mit je 8.064 Beispielen, 4.536 Aktualisierungen, Batch 32, 999.270 Antwortziele und dieselbe dreiphasige Entwicklung. Pro Epoche 5.376 gemeinsame und 2.688 zusammengesetzte Aufgaben.

| Arm | Anordnung der zusammengesetzten Aufgaben | Übergänge |
| --- | --- | ---: |
| terminal | Aufgabe, Format, Name ohne Schlusspunkt | 6.155.478 |
| late | Aufgabe, Format, Name mit Schlusspunkt | 6.203.862 |
| mix | beide Endungen in jeder Epoche | 6.179.670 |
| stream | wie mix, je zwei Beispiele in einem fortlaufenden Netz | 6.252.246 |
| fast | wie mix, vier Rückkontakte pro Eingang und geänderte Zelldynamik | 6.179.670 |
| middle | Aufgabe, Name mit Punkt, Format | 6.203.862 |
| early | Name mit Punkt, Aufgabe, Format | 6.203.862 |

In `mix` wechseln beide Orientierungen gemeinsam die Endung, insgesamt neunmal pro Endung. Die Grenze bei Zeile 4.030 hält beide Richtungen im gleichen Abschnitt. `stream` maskiert die Übergänge zwischen den Beispielen. `fast` ändert den initialen Speicherfaktor von 0,65 auf 0,3 und die Zellparameter von (−1, 4, −0,5) auf (−4, 8, −0,5). Diese kombinierte Intervention isoliert keinen Einzelmechanismus.

## Entscheidung

Die Hauptmessung umfasst am Ende 24 neue Paare × 8 Operationen. Eine Gruppe zählt nur bei korrektem Ausdruck für **beide Richtungen und beide Endungen**. `mix` muss mindestens 96 von 192 Gruppen lösen und mindestens 20 mehr als der stärkere der beiden Einzelfälle `terminal` und `late`. Zugleich darf `mix` auf den 2.048 gemeinsamen Aufgaben höchstens 103 Treffer hinter dem dort besseren der beiden zurückliegen. Alle Bedingungen sind erforderlich. Die Zwischenmessung, weitere Positionen, bekannte Namen, Fehlerarten und Zusatzarme sind explorativ. Ein einzelner Start erlaubt keine Aussage zur Zuverlässigkeit über Initialisierungen.

Separater Referenzvergleich mit lokalem Qwen und `mix` auf denselben 96 Fragen. Pro neuem Paar mit nullbasiertem Index i wird die Operation i modulo 8 in beiden Richtungen und beiden Endungen verwendet. Primär gelten die strengen Ausdrücke und die 24 gemeinsamen Vierergruppen. Markdown wird nur ergänzend ausgewiesen. SHA-256 der Aufgabenfolge `3b253b6afaf0b2339bd2851f031f31d9ffc68d23090dd4553b2f7b33d177e9b3`.

Der [Generator und Prüfer](tools/dialog_identifier_compound.py) bindet Trainingsdaten, Portinventar, Messzeitpunkte und Testmenge. Aufruf je Arm mit einer neuen Messdatei und einem neuen Verzeichnis.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound.py mix.json.gz \
  --train work/mix --binary target/release/examples/neural_dialog --arm mix
~~~
