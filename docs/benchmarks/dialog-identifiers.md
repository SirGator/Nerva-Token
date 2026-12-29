# Die Reihenfolge zweier Buchstaben

**Beide Graphen lösen 0 von 256 Umkehrpaaren.** Sie erzeugen
formal gültige Python-Ausdrücke, übernehmen aber keinen der neuen
zweistelligen Namen richtig. In einer Stichprobe aus dem eigenen
Trainingssatz gelingen nur eine bzw. zwei von 512 vollständigen
Folgen. Der Versuch zeigt daher schon eine Schwäche beim Einüben.

## Freie Ausgabe

Alle 26 Kleinbuchstaben kamen als einzelne Ziele vor. Die beiden
Trainingssätze des [Versuchsplans](dialog-identifiers-protocol.md)
stimmen in Bytehäufigkeiten von Fragen und Antworten sowie in den
Einzellängen überein. Sie unterscheiden sich in der Zuordnung der
Buchstabenpaare. `twin` übt Wiederholungen, `pair` verschiedene
Buchstaben in beiden Reihenfolgen. Die Ausgabe verwendet
ausschließlich die 258 festen Ports, ohne Vokabularmaske.

| 512 Fragen mit zwei Buchstaben | twin | pair |
|---|---:|---:|
| Syntax lesbar |512|512|
| Name richtig |0|0|
| Operation richtig |83|172|
| Zahl richtig |224|150|
| Name umgedreht oder ein Buchstabe verdoppelt |0|0|
| Nur einer der beiden Buchstaben als Name |12|0|
| Identische Ausgaben in beiden Richtungen von 256 |251|256|

`twin` schreibt 342-mal `seite` und 170-mal `p`. `pair` schreibt
426-mal `seite`, 72-mal `s` und 14-mal `summe`. Kein Modell
erreicht die geforderten 160 von 256 beim Vergleich mit
[bekannten Bausteinen](dialog-wording.md). Über die sechs weiteren
Gruppen mit je 256 Aufgaben erzielt `twin` keinen Treffer. `pair`
trifft einen Ausdruck in der Gruppe `paraphrase` und keinen in
`combination`, `permutation`, `identifier`, `digits` und `fresh`.

## Zusatzdiagnose zur ersten Entscheidung

Wir vergleichen die Aktivität der beiden möglichen Anfangsbuchstaben
nach dem Antwortsignal. Der richtige Buchstabe muss in jeder Richtung
stärker sein als der andere, um ein Paar als „bevorzugt“ zu zählen.
„Beide gewinnen“ erfordert jeweils die höchste Aktivität im gesamten
Vokabular. „Gewinner gleich“ bedeutet, dass beim Umkehren des Namens
derselbe Port die erste Entscheidung gewinnt.

| Graph | Platzierung | Paare | Bevorzugt | Beide gewinnen | Richtige Einzelentscheidungen | Gewinner gleich |
|---|---|---:|---:|---:|---:|---:|
|twin|Ursprünglicher Auftrag|256|0|0|6/512|256|
|pair|Ursprünglicher Auftrag|256|0|0|0/512|256|
|twin|Name ganz am Ende|256|0|0|23/512|26|
|pair|Name ganz am Ende|256|28|0|39/512|98|
|twin|Name allein|32|0|0|1/64|2|
|pair|Name allein|32|4|0|6/64|12|

Für die zweite Platzierung schieben wir nur die beiden Bytes ganz
ans Ende. Die Byteanzahl und Häufigkeiten bleiben gleich. Der so
veränderte Satz ist ein künstlicher Reiz. In der dritten Bedingung
verwenden wir jeden Namen nur einmal. Die CPU-Probe stimmt auf den
ursprünglichen Aufträgen mit allen ersten GPU-Entscheidungen überein.
Die Reihenfolge kann den Sieger verändern. Die Änderung führt nur
selten zum gewünschten Anfangsbuchstaben.

## Einüben und Ressourcen

Die nachträgliche Stichprobe nutzt die ersten 512 nach SHA-256
von `nerva-id-training/` und Beispielschlüssel geordneten Zeilen.
Bei beiden Varianten sind die Positionen gleich. Wir geben die bis
dahin richtigen Zeichen nach jeder Vorhersage vor.

| Graph | Trainingspositionen korrekt | Erste Zeichen | Alle Positionen eines Beispiels | Mittlerer Verlust |
|---|---:|---:|---:|---:|
|twin|2650/4150|48/512|1/512|1,07471|
|pair|2641/4150|44/512|2/512|1,20566|

Beide trainieren mit 4.536 Updates, 12.931.128 Übergängen und
1.181.628 Zielen. Die Modelle wachsen auf 708 Zellen und 25.860
Kanten. Die Speicherwerte sind Prozess-RSS in KiB bzw. während des
Trainings abgetasteter GPU-Prozessspeicher. Die GPU-Auswertung
umfasst alle 2.048 freien Antworten je Variante. Die beiden
CPU-Messungen laufen pro Modell parallel zum jeweils anderen Modell.

| Graph | Training s / RSS / GPU MiB | Freie Ausgabe s / RSS | Platzierung s / RSS | Stichprobe s / RSS |
|---|---|---|---|---|
|twin|[824,41 / 374072 / 586](dialog-identifiers/twin-16464.json.gz)|9,00 / 283304|[26,68 / 29176](dialog-identifiers/probe-twin.json.gz)|[17,18 / 29380](dialog-identifiers/checks-twin.json.gz)|
|pair|[833,12 / 372756 / 554](dialog-identifiers/pair-16464.json.gz)|9,68 / 282104|[25,65 / 28644](dialog-identifiers/probe-pair.json.gz)|[16,95 / 29924](dialog-identifiers/checks-pair.json.gz)|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-identifiers
for v in twin pair
do
  src="$d/$v-16464.json.gz"
  python3 -B "$tools/dialog_identifier_runs.py" "$src"
  python3 -B "$tools/dialog_identifier_probe.py" "$src" "$d/probe-$v.json.gz" \
    --training "$d/checks-$v.json.gz"
done
~~~

Die Modelle haben längere Wege zwischen den relevanten Bytes und
dem Antwortbeginn als die Modelle mit Wortstücken. Auch die Zahl
der Zellen, die Zuordnung der Graphkanten und der Antwortumfang
ändern sich. Für Aussagen über die Ursache müssen diese Faktoren
gesondert variiert werden.

Die [Wiederholung mit identischem Wortschatz für beide Varianten](dialog-lexicon.md)
verfolgt die erste und zweite Stelle während des Lernens.
