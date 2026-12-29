# Die Jahreszahl im ganzen Absatz

Der erste direkte Dialoggraph beantwortet **0 von 104** Entwicklungsfragen
korrekt. In allen Fällen wiederholt er ausschließlich die Ziffer 1 bis
zur Längengrenze. Auch bei den 421 Trainingsfragen fällt jede Antwort
durch. Damit scheitert bereits das Lernen auf bekannten Beispielen.

Grundlage ist die [festgelegte Auswahl](german-years-protocol.md) nach
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad)
von [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Eine Frage enthält die Anweisung, einen vollständigen deutschen
Absatz und die Frage am Schluss. Gültig ist ausschließlich eine
vierstellige Jahreszahl zwischen 1000 und 2099 mit regulärem Stopp.
Die Entwicklungsauswertung ist vom reservierten Test getrennt.

## Freie Antworten und Stopp

| Direkter Graph | Fragen | Selbst gestoppt | Gültige Jahre | Jahr aus Absatz | Korrekt | s / max. RSS KiB |
|---|---:|---:|---:|---:|---:|---|
| [Epoche 3](german-years/e3-dev.json.gz) |104|0|0|0|0|6,90 / 294260|
| [Epoche 6](german-years/e6-dev.json.gz) |104|0|0|0|0|6,90 / 296728|
| [Epoche 9](german-years/e9-dev.json.gz) |104|52|1|0|0|6,84 / 294508|
| [Epoche 12](german-years/first-dev.json.gz) |104|0|0|0|0|6,94 / 294696|
| [Epoche 12, Trainingsfragen](german-years/first-train.json.gz) |421|1|0|0|0|28,22 / 296552|

Bei den Trainingsfragen enden 420 Antworten mit 16 Einsen und eine
mit zwei Einsen und Stopp. Auch die elf Entwicklungsfragen mit nur einer
einzigen im Text auftretenden Jahreszahl bleiben ungelöst. Zum Vergleich
würde das erste Jahr bei 47 der 104 Fragen stimmen.

[Trainingsverlauf und Kosten](german-years/first.json). Der Graph
beginnt mit 514 Eingängen, 514 Ausgängen, 160 Kernzellen und 46.890
Kanten. Nach 324 Updates mit 4.578.984 Übergängen und 25.260
überwachten Tokens hat er 1.215 Zellen und 47.511 Kanten. 27 Zellen,
54 Relaiskanten und 648 neue Kontakte sind hinzugekommen, 81 Kanten
entfallen. Das letzte Trainingsfenster endet mit 2,229131 Nats je
überwachtem Token. Training und Zwischenstände auf der RTX 3060
benötigten 604,44 Sekunden, 743.240 KiB maximalen RSS und bis zu
1.962 MiB beobachteten GPU-Speicher im Prozess. Während des Trainings
liefen ein kurzer GPU-Vergleich, Regressionstests und die CPU-Referenz.
Der eingefrorene Export ist 3.084.407 Bytes groß. Über `freeze` aus
dem letzten Zwischenstand exportiert ist er byteidentisch.

Für diesen ersten Versuch gilt noch die [erste GPU-Summierung](german-padding.md)
aus `5c5e01a` mit Framework `6dfdff7`. Die neue Summierung ist für
Vergleiche mit dem folgenden Optimiererversuch gesondert zu kontrollieren.
Die [Zwischenstände](../neural-dialog.md) wurden nach dem primären
Entwicklungswert ausgewertet.

## Ist nur die erste falsche Ziffer für den Rest verantwortlich?

Wir geben jede richtige Ziffer erst **nach** ihrer Bewertung als
Eingabe weiter. Die Zelle für 1 gewinnt weiterhin alle 520
Entscheidungen, einschließlich der 104 Entscheidungen nach den
vier korrekten Ziffern. Ihre Aktivität liegt vor der gemeinsamen
Temperaturskalierung in allen 520 Fällen bei mindestens 0,999.
Nach vier Ziffern hat das Endsignal den mittleren Rang zwei.
Der durchschnittliche Abstand im Logit zum Gewinner beträgt dort
nur 0,000145. Auch die Zielzelle ist dann in allen Fällen mindestens
0,999 aktiv.

| Vor der Antwortmarke erhalten | Richtige Ziele /520 | Davon richtige Endsignale /104 | Nats je Ziel | Gewinner ab 0,999 /520 | Exakt /104 |
|---|---:|---:|---:|---:|---:|
| Zellen und Spuren |122|0|2,179750|520|0|
| Nur Zellen |126|76|2,181405|520|0|
| Nur Spuren |117|0|2,571345|416|0|
| Weder Zellen noch Spuren |169|48|3,079995|416|0|

Mehr einzeln richtige Ziele können mit einer schlechteren mittleren
Wahrscheinlichkeit der richtigen Ziele einhergehen. Nach dem
vollständigen Zurücksetzen gewinnt bei der zweiten Stelle immer
das Endsignal. Keine der Interventionen löst die Aufgabe. Die
Häufigkeiten im Trainingsmaterial liefern zwei Orientierungen.
Die Entropie aller Zielzeichen einschließlich des Endes beträgt
2,193415 Nats. Kennt man die Stelle, sind es im Mittel 1,317137.
Diese Werte beschreiben die Trainingsverteilung. Sie sind keine
unteren Schranken für das Modell mit Zugang zum Absatz.

Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/921564b/docs/output-saturation.md)
erklärt zwei Folgen hoher Aktivität. Für den letzten Zellschritt ist
die Empfindlichkeit gegenüber dem aktuellen Strom durch den Abstand
zur Aktivitätsgrenze beschränkt. Und sobald die Zelle des Endsignals
mindestens 0,999 erreicht, kann bei Temperatur 0,02 die Ziffer 1
höchstens 20/39 der Wahrscheinlichkeit erhalten. Ebenso begrenzt
die hohe Aktivität der 1 die Chance des Endsignals. Das ist mit der
beobachteten geringen Trennung vereinbar. Welche Änderung der Gewichte
oder Zellparameter dazu führte, ist damit offen.

[GPU-Diagnose](german-years/first-teacher.json) mit allen vier
Eingriffen, 6,86 bis 6,88 Sekunden pro Bedingung, höchstens
296.788 KiB RSS. Eine [CPU-Wiederholung](german-years/first-teacher-cpu.json)
ohne zusätzliche Aktivitätswerte ergibt dieselbe Trefferzahl an
jeder Stelle. Die Häufigkeit des häufigsten Ausgangs unterscheidet
sich bei einzelnen Eingriffen um einen Fall. Der maximale Unterschied
zwischen den 20 mittleren Stellenverlusten beträgt 0,000103 Nats
aufgerundet. Die CPU-Messung dauerte je Bedingung etwa 69 Sekunden bei
202.832 KiB maximalem RSS.

## Getrennte Referenz auf 95 Testfragen

Die [lokale Qwen3.8-27B-Referenz in Q4_K_M](assistant-reference.md)
erzielt auf der reservierten Testauswahl **92 von 95** korrekten
Antworten. Alle 95 Antworten sind im Absatz genannte Jahre und
enden regulär. Von 89 Fragen mit mehreren Jahren sind 86 korrekt.
Für 17 der 18 Absätze mit verschiedenen Zieljahren beantwortet die
Referenz mindestens zwei Fragen mit verschiedenen richtigen Jahren,
für 16 sämtliche Fragen. Nur das erste Jahr des Absatzes zu wählen
ergäbe 39 von 95 Treffern.

Der [lokale Referenzlauf](german-years/qwen.json.gz) verarbeitet
74.469 Eingabe- und 475 Ausgabetokens in 2.423,33 Sekunden bei maximal
31.014.208 KiB RSS auf der CPU. Die Auswahl ist auf Jahresfragen
beschränkt und ergibt keine offizielle GermanQuAD-Wertung. Der erste
NERVA-Graph bleibt im Entwicklungsvergleich. Auf den 95 Testfragen
gibt es noch keinen direkten Leistungsvergleich beider Modelle.

## Nachprüfung

Die [generierten Bewertungen](tools/german_years.py) enthalten
Prüfsummen und Messwerte. Wir haben jede der sechs Auswertungen
auch aus den lokalen Originalantworten erneut berechnet. Die
[Trainings- und Inferenzaufrufe](german-years-protocol.md) benötigen
die fixierte Datengrundlage. Für eine Prüfung der veröffentlichten
Werte genügt die Python-Standardbibliothek.

~~~sh
d=docs/benchmarks/german-years
python3 -B docs/benchmarks/tools/german_year_train.py "$d/first.json"
for s in first-train first-dev e3-dev e6-dev e9-dev qwen
do
  python3 -B docs/benchmarks/tools/german_years.py "$d/$s.json.gz"
done
for s in first-teacher first-teacher-cpu
do
  python3 -B docs/benchmarks/tools/german_year_teacher.py "$d/$s.json"
done
~~~

Die separate [Kopieraufgabe](dialog-year-copy.md) untersucht die
Übertragung einer einzelnen, eindeutig sichtbaren Zahl.
Der [Vergleich der Zelloptimierer](german-year-bias.md) wiederholt
den Versuch mit korrigierter Summenbildung und prüft das Beenden
der Antwort getrennt von der Auswahl des Jahres.
