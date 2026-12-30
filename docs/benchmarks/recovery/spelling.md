# Reicht ein Buchstabe aus, um die Regel anzuwenden?

[Festlegung in NERVA][protocol] · [Erste Aufgabenform](confirmation/README.md) ·
[Variablen](assignments/README.md) · [Gemischte Namen](mixed-names.md)

## Warum eine hohe Quote täuschen kann

In der Liste neuer Namen bei Start 18440 stehen FG, GF, BD,
DB, CE, EC, AH und HA. Jeder Buchstabe steht genau einmal am
Anfang eines Namens. Für die direkten Fragen auf dieser Liste
reicht es aus, die erste Stelle der Frage mit der ersten Stelle
des linken Namens zu vergleichen. Bei Übereinstimmung verwendet
man die Kategorie links, sonst die Kategorie rechts. Die
Zuordnung von Kategorien zu Ziffern wird hier als bekannt
vorausgesetzt.

Mit den zusätzlichen regulären Namen FB, BF, CG, GC, AD, DA, HE
und EH gibt es neue Fälle. Bei `FGM|FBN?FG` und `FGM|FBN?FB`
ist der Anfang des gesuchten Namens gleich. Nur sein Ende
verändert sich. In Welt 12 muss die Antwort von `1.` auf `2.`
wechseln, in Welt 21 umgekehrt. Bei der indirekten Frage
`CE=FG|FGM|FBN?CE` ändert sich nur der Bezug zu `CE=FB`.

Die folgende Tabelle beschreibt die [festen Vergleichsstrategien][implementation]
mit den generierten Fragen. Die Werte sind bei jeder Startnummer
gleich. Hier wird noch kein Ergebnis eines trainierten Netzes gezeigt.

| Fragen in beiden Welten | Immer links | Nur erste Stelle | Vollständige Gruppen bei erster Stelle |
|---|---:|---:|---:|
| Testnamen untereinander | 672 / 896 | 896 / 896 | 56 / 56 |
| Testnamen mit verdoppelten Namen | 1.536 / 2.048 | 1.984 / 2.048 | 112 / 128 |
| Testnamen mit Validierungsnamen | 1.536 / 2.048 | 1.984 / 2.048 | 112 / 128 |
| Davon mit gleichem Anfang | 192 / 256 | 192 / 256 | 0 / 16 |
| Davon mit gleichem Ende | 192 / 256 | 256 / 256 | 16 / 16 |

Für die zweite Stelle vertauschen sich die letzten beiden Zeilen.
Bei einem Paar verschiedener Kategorien und gleichbleibender Antwort
kann höchstens eine von zwei Fragen richtig sein. Eine ganze Gruppe
enthält vier solche Paare und acht weitere Fragen. Daher können
höchstens 12 der 16 Antworten richtig sein, wenn das Netz auf den
jeweils unterscheidenden Buchstaben überhaupt nicht reagiert.
Die [in Lean geprüfte Grenze][proof] liefert für 16 Gruppen mit
gleichem Anfang oder gleichem Ende mindestens 39 beidseitig richtige
Bezugswechsel von 64, sobald 90 % der Antworten gelingen.

## Nachrechnung

Die Dateien `spelling-*.json.gz` enthalten die neuen beiden Abfragen
je Fall, direkt und über einen Verweis. Die bisherigen regulären
Fragen und die mit einem verdoppelten Namen kommen aus den
ursprünglichen Archiven. Der Vergleich kontrolliert die Modellbytes
einschließlich der Ausgangsstände vor jeder Übung. Die Messung
verwendet wieder die native CPU-Ausgabe mit zwei freien Zeichen.
Neue Trainingsbeispiele kommen keine hinzu.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/assignments/practice
python3 -B "$tools/recovery_spelling.py" "$p" --variables --starts 18704
python3 -B "$tools/recovery_spelling_results.py" "$p" --variables \
  --cases 18704 --arm A --world 21 > /tmp/nerva-spelling.jsonl
~~~

Der technische Probelauf umfasst 26 Aufrufe mit insgesamt 53.248
neuen Antworten. Er ist von der Auswertung ausgeschlossen. Mit
`--dataset mixed` oder `--dataset within` liefert die Einzelabfrage
die dazugehörigen früheren Antworten. Für das erste Datenformat
lassen sich die drei Starts eines Blocks und die ganze Stichprobe
wie folgt prüfen.

~~~sh
p=docs/benchmarks/recovery/confirmation
python3 -B "$tools/recovery_spelling.py" "$p" --starts 18440 --all > /tmp/nerva-block.jsonl
python3 -B "$tools/recovery_spelling_results.py" "$p" > /tmp/nerva-spelling-summary.jsonl
~~~

Für die zweite Form verwende das Verzeichnis `assignments` und
`--variables`. Für die Neuerzeugung im lokalen Trainingsverzeichnis
benötigt das [Messprogramm](../tools/recovery_spelling.py) die
vorhandenen Trainings- und Mischarchive. Ergänze `--models "$samples"
--binary "$training" --jobs 2` und verwende `"$samples"` als Eingabe.
`--all` führt die Zahlen für jeden Start einzeln auf. Die
[Gesamtauswertung](../tools/recovery_spelling_results.py) verlangt
jeweils alle 24 Starts.

`first` bedeutet gleicher Anfang. Bei der Gegenprobe wechselt also
**der zweite Buchstabe**. `last` bedeutet gleiches Ende. Hier
wechselt der erste Buchstabe. `other` bezeichnet einen gemeinsamen
Buchstaben an verschiedenen Stellen, `reversed` die Umkehrung des
Namens und `none` zwei Namen ohne gemeinsame Buchstaben.

- `items` und `groups` messen vollständige Antworten und Gruppen.
- `changed` misst, wie oft das erste Ausgabezeichen wechselt, wenn
  die Ziffer wechseln muss. Es kann dabei auch ein falsches
  Zeichen entstehen.
- `switch` verlangt beide richtigen Antworten einschließlich Punkt
  bei entgegengesetzten Kategorien. `both` verlangt das für
  dieselbe Anzeige in beiden Welten.
- `pass_both` zählt die Starts, die bei gleichem Anfang und bei
  gleichem Ende jeweils mindestens 90 % Antworten und 25 % Gruppen
  erreichen. Für Verweise gilt in dieser Zusatzprüfung derselbe
  Maßstab. Unterschiede der Wechselerfolge werden zuerst innerhalb
  eines Starts gebildet.

Die Prüfung beschreibt, ob bei gegebenen Aufgaben beide Positionen
das Verhalten beeinflussen. Sie identifiziert keine interne
Repräsentation. Auch ein Erfolg auf den regulären Kreuzungen gilt
zunächst nur für die hier kombinierten Listen.

[protocol]: https://github.com/SirGator/NERVA/blob/98479cf97943e50864a94a3edf0e59b9d68fb30a/docs/research/retention-spelling-protocol.md
[implementation]: ../tools/recovery/spelling.py
[proof]: https://github.com/SirGator/NERVA_Math/blob/a53fd799b8a1db9a393ebc675eabd2557ecfd7ca/docs/reference-switch.md
