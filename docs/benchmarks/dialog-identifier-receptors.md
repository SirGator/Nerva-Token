# Rückwege zu den Eingabezellen beim Schreiben neuer Variablen

Die [vorab gewählte Variante](dialog-identifier-receptors-protocol.md)
mit zwei Rückwegen zu jeder Eingabezelle scheitert an beiden Zielen.
Wie die Kontrolle löst sie am Ende keines der 256 Paare in beiden
Schreibweisen. Auf dem gemeinsamen Panel verliert sie 42 richtige
Antworten, erlaubt waren 41. Die übrigen Kontaktzahlen sind explorativ.

## Was ändert sich an der Ausgabe?

Jedes Modell übt [Anweisungen mit und ohne Punkt](dialog-identifier-endings.md).
Beispielsweise endet der Auftrag auf `Die Variable heißt ud` oder
`Die Variable heißt ud.`. Der ganze Ausdruck muss mit korrektem
Namen, Operator und Zahl enden. Für ein Paar müssen beide Richtungen
wie `ud` und `du` in beiden Schreibweisen stimmen, jeweils bei gleichem
Operator und gleicher Zahl. Ein Paar zählt also vier richtige Ausgaben.

| Rückwege je Eingabe | Ohne Punkt /512 | Mit Punkt /512 | Beide /512 | Ganze Paare /256 | Gemeinsames Panel /2.048 |
|---:|---:|---:|---:|---:|---:|
| 0 | 229 | 196 | 91 | 0 | 751 |
| 1 | 232 | 150 | 57 | 0 | 628 |
| 2 | 225 | 165 | 70 | 0 | 709 |
| 3 | 244 | 201 | 85 | 7 | 767 |
| 4 | 253 | 208 | 88 | 1 | 856 |
| 6 | 246 | 202 | 83 | 0 | 760 |

Bei drei Kontakten steigen die vollständigen Paare auf sieben.
Dabei sinkt die Zahl der einzelnen Aufgaben, die mit beiden Enden
gelingen, auf 85. Bei vier Kontakten gelingen 105 zusätzliche
Aufgaben im gemeinsamen Panel. Keine Variante löst auch nur eine
Aufgabe bei allen vier Positionen und Schreibweisen des Namens.
Die Laufreihe mit einem Start reicht zur Wahl einer optimalen
Rückkopplung nicht aus.

Am Beispiel mit zwei Kontakten zeigt sich die Lücke genauer.
Bei abschließendem Punkt ist der Operator in 496 und die Zahl in
495 Fällen richtig, der Name in nur 165 Fällen. Nach neun Epochen
lösen die Varianten in Tabellenreihenfolge 2, 0, 0, 0, 0 und 0
ganze Paare. Wir bewerten alle am Ende der 18. Epoche.

## Training und Kosten

Sechs Graphen, gemeinsamer Start 16464. Bei gleicher anfänglicher
Synapsenzahl wechseln pro zusätzlichem Rückweg 514 Kanten aus dem
Kern zum Eingabebereich. Die Wirkung kann also auch von der
gleichzeitigen Ausdünnung der Kernverbindungen abhängen.
Je Graph 4.536 Updates mit 6.109.254 Übergängen und 963.486
Zielereignissen. 1.188 auf 1.220 Neuronen, 46.890 auf 47.620
Synapsen. RTX 3060, zusammen 1.961,33 s Training und 134,96 s
Auswertung als Summe der Laufzeiten, 1.953,79 und 134,51 CPU-s.
Höchster Trainings-RSS 386.776 KiB. Größter abgetasteter Bedarf
des Trainingsprozesses auf der GPU 362 MiB.

Ohne Rückwege stimmen beide Modellprüfsummen, beide Sätze zu je
3.584 Antworten und alle 2.048 gemeinsamen Antworten mit dem früheren
`mix`-Lauf überein.

~~~sh
cd docs/benchmarks
for k in 0 1 2 3 4 6
do
  python3 -B tools/dialog_identifier_receptors.py "dialog-lexicon/receptors-$k-16464.json.gz"
done
~~~

[Programm](tools/dialog_identifier_receptors.py) · [Daten](dialog-lexicon/)
