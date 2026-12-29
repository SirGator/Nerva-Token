# Die vier Ziffern gelingen. Welche vier sind gefragt?

Bei gleicher Trainingsmenge erzeugt der direkte Graph mit AdamW
für den Zellversatz **104 gültige Jahresangaben** auf 104
Entwicklungsfragen. Mit SGD entstehen **keine**. Nur eine der
104 Angaben stimmt mit der Antwort überein. Das ist zugleich die
einzige, die überhaupt im zugehörigen Text steht.

Der [Versuchsplan](german-years-protocol.md) verlangte mindestens
94 gültige Antworten und zwei verschiedene Ausgaben am Ende.
Der AdamW-Graph erreicht das Formatziel mit 14 verschiedenen
Jahren. Er löst keinen der 20 Absätze mit verschiedenen gesuchten
Jahren für zwei verschiedene Ziele. Auch bei allen elf Fragen mit
nur einer möglichen Jahresangabe verfehlt er die Antwort.
Die Datenaufteilung und die [Referenzmessung](german-years.md)
bleiben unverändert. Für NERVA werden hier die Entwicklungsfragen
und zusätzlich die Trainingsfragen ausgewertet.

## Freie Generierung

| Versatz | Epoche | Stopp | Gültig | Im Text | Richtig | s / max. RSS KiB |
|---|---:|---:|---:|---:|---:|---|
|SGD|[3](german-years/ordered-full-e3-dev.json.gz)|104|0|0|0|76,24 / 202080|
|SGD|[6](german-years/ordered-full-e6-dev.json.gz)|104|0|0|0|77,59 / 188420|
|SGD|[9](german-years/ordered-full-e9-dev.json.gz)|0|0|0|0|79,06 / 203732|
|SGD|[12](german-years/ordered-full-dev.json.gz)|0|0|0|0|6,99 / 297008|
|AdamW|[3](german-years/adam-e3-dev.json.gz)|104|0|0|0|81,09 / 205412|
|AdamW|[6](german-years/adam-e6-dev.json.gz)|104|99|2|0|84,92 / 199736|
|AdamW|[9](german-years/adam-e9-dev.json.gz)|104|104|5|2|84,72 / 201828|
|AdamW|[12](german-years/adam-dev.json.gz)|104|104|1|1|6,88 / 296708|

Die Zwischenstände wurden auf der CPU ausgewertet, beide Endstände
auf der GPU. Jede Frage startet einen neuen Dialog. Der Graph läuft
durch den kompletten Text, die Frage und alle generierten Tokens.
Eine Jahreszahl wird weder herausgefiltert noch vorgegeben.

Nach zwölf Epochen liefert AdamW 27-mal 1994, 26-mal 1984 und
21-mal 1992. In einem nachträglichen Vergleich verteilen wir
rechnerisch dieselben Ausgaben zufällig auf die 104 Eingaben.
Dazu zählen wir pro Ausgabe alle passenden Absätze und teilen die
Summe durch 104. Jede Jahreszahl zählt innerhalb eines Absatzes
höchstens einmal. Im Erwartungswert stünden 3,14 der Ausgaben im Text
und 0,375 wären richtig. Diese Gegenprobe liefert keine statistische
Absicherung des einzelnen Treffers. Bereits die erste Jahreszahl
jedes Absatzes träfe in 47 Fällen zu.

## Bei vorgegebenem richtigem Präfix

Die Diagnose setzt nach der Frage optional Zustände auf null.
Die richtige bisherige Ziffernfolge wird anschließend vorgegeben.
Gemessen wird je Schritt die stärkste Aktivität im gesamten
Ausgabevokabular. Der korrekte Stopp zählt als fünfte Entscheidung.

| Versatz | Erhaltener Zustand | Treffer von 520 | Ganze Antwort | Verlust pro Ziel in Nat |
|---|---|---:|---:|---:|
|[SGD](german-years/ordered-full-teacher.json)|vollständig|135|0|2,13777|
|SGD|nur Zellen|127|0|2,11090|
|SGD|nur Spuren|87|0|2,56900|
|SGD|keiner|104|0|2,77637|
|[AdamW](german-years/adam-teacher.json)|vollständig|269|1|1,41671|
|AdamW|nur Zellen|265|1|1,42244|
|AdamW|nur Spuren|122|0|2,71692|
|AdamW|keiner|122|0|2,67564|

Beim vollständigen Graphen entfallen auf die fünf Entscheidungen
mit SGD 84, 1, 20, 17 und 13 Treffer. Mit AdamW sind es 79, 52, 25,
9 und 104. Allein der Stopp erklärt also 91 der 134 zusätzlichen
Treffer. Bei der letzten Ziffer sinkt die Trefferzahl sogar.
Die Entfernung einer gesamten Zustandsart nach dem Prompt misst
deren akuten Einfluss an dieser Stelle. Die Ablation kann nicht
klären, wie die Zellen während des Lesens von den Spuren profitieren.

Die [ursprüngliche Ausführung](german-years.md) erreichte bei allen
520 Entscheidungen mindestens 0,999 am stärksten Ausgang. Unter
[korrigierter Summenbildung](german-padding.md) erreicht **keine**
der 520 Entscheidungen diesen Wert, weder mit SGD noch mit AdamW.
Trotzdem erzeugt der neue SGD-Graph erneut bei allen 104
Entwicklungsfragen 16 Einsen bis zum Limit. Das extreme
Sättigungskriterium ist in diesen Läufen keine notwendige Bedingung
für die Wiederholung. Die [Ableitungsschranke](https://github.com/SirGator/NERVA_Math/blob/921564b/docs/output-saturation.md)
betrifft den lokalen Gradienten.

## Aufwand

Beide Graphen erhalten mit Startwert 16460 dieselben 421 Fragepaare
zwölfmal. Es gibt je 4.578.984 Übergänge, 25.260 überwachte Ziele,
324 Updates und drei Entwicklungsphasen. Aus 1.188 Zellen und
46.890 Kontakten werden jeweils 1.215 Zellen und 47.511 Kontakte.
Gleiche Größe lässt unterschiedliche gelernte Verbindungen zu.

| Verlauf | Letztes Verlustfenster | s | Max. RSS KiB | GPU-Spitze MiB, Stichprobe | Export in Byte |
|---|---:|---:|---:|---:|---:|
|[SGD](german-years/ordered-full.json)|2,18936|579,41|745428|1962|3084545|
|[AdamW](german-years/adam.json)|1,30330|572,87|741588|1962|3084478|

Die Trainingszeit enthält Zwischenstände und gelegentliche parallele
Last. Die Messung der vier Präfixbedingungen dauerte pro Graph rund
27 Sekunden, der maximale RSS betrug 296.688 bzw. 296.448 KiB.
Beide Trainingsläufe nutzen dasselbe Programm und dieselbe
Eingabedatei. Der veränderte Optimierer gilt nur für die intrinsischen
Zellversätze. Das Ergebnis gilt für diese eine Initialisierung.

## Hat der Graph die bekannten Antworten gelernt?

Beim erneuten Durchlauf der 421 Trainingsfragen mit eingefrorenen
Langzeitparametern erreicht [AdamW](german-years/adam-train.json.gz)
415 gültige Ausgaben und 19 im Text genannte Jahre. **Zehn Antworten
stimmen**. Die häufigste Trainingsantwort allein ergäbe acht Treffer,
die erste Jahreszahl im Absatz 177. Bei keinem der 73 Absätze mit
mehr als einem Ziel stimmen zwei verschiedene Jahre.
[SGD](german-years/ordered-full-train.json.gz) erreicht in allen
421 Fällen das Längenlimit. Der geringe Erfolg auf den bekannten
Beispielen lässt die Frage der Generalisierung weitgehend offen.
Die CPU-Auswertung benötigte 357,93 s und maximal 190.440 KiB RSS
für AdamW sowie 327,88 s und 201.760 KiB RSS für SGD.

## Prüfung und Fortsetzung

Alle zehn freien Durchläufe wurden mit den lokalen Rohdaten erneut
bewertet. `replay` prüft zusätzlich die Rohdatei gegen die zugehörige
Auswertung und gibt die Gegenprobe mit vertauschten Antworten aus.
Die öffentlichen Dateien enthalten Prüfsummen und aggregierte oder
frageweise Messwerte. Für ihre Auswertung genügt Python.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/german-years
for name in ordered-full adam
do
  python3 -B "$tools/german_year_train.py" "$d/$name.json"
  python3 -B "$tools/german_year_teacher.py" "$d/$name-teacher.json"
  for subset in e3-dev e6-dev e9-dev dev train
  do
    python3 -B "$tools/german_years.py" "$d/$name-$subset.json.gz"
  done
done
~~~

Die [nächste Prüfung](german-lessons-protocol.md) verändert die
Reihenfolge der Trainingsbeispiele und untersucht den Übergang von
einer einzelnen Jahresangabe zum vollständigen Absatz.
