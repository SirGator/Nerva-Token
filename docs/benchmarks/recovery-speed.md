# Früherer Erwerb, Vorübung oder Restleistung?

**Ein Entwicklungsstart, 18001, beide Welten.** Die lange
[Lernfolge](recovery-acquisition.md) führt neue Kategorienbelegungen
erst nach dem halben Budget ein. Hier beantworten die Graphen ab dem
ersten Batch direkte und indirekte Regelfragen mit allen vier
Kategorienbelegungen. Jeder Zweig lernt 512 Updates zu 24 Beispielen.
Die Übungsnamen der beiden Varianten mit neuen Inhalten haben
die Graphen vorher nirgends gesehen. Auf die Validierung und den Test
entfällt jeweils ein weiterer eigener Satz Namen.

- **Alt** wiederholt Fragen aus der A-Übung mit den früheren Namen.
- **Ungeübt** verwendet neue Namen mit derselben Regel und denselben
  Kategorien wie A.
- **Neue Zuordnung** stellt dieselben Fragen wie Ungeübt mit zwei anderen
  Kategorieports. Keine der Voraufgaben verwendete sie als Eingabe.
  Ausgabealphabet, Bindungsoperation und Zuordnung der beiden Positionen
  zu Antwortzeichen sind gleich. Das prüft spezifische Erfahrung mit
  einer Zuordnung innerhalb derselben Grammatik.

A′ übt dieselbe Grammatik auf den Namen von A, mit U/V und einer zweiten
Faktenbelegung. Genau jede zweite Eigenschaft ändert sich. Der B-Korpus
ist für alle drei vorbehandelten Graphen identisch. Vor der kurzen
Übung starten Optimierer, Lernrate und Phasen neu. Innerhalb eines
Übungstyps erhalten alle vier Graphen dieselben Batches in derselben
Folge.

## Wie früh lässt sich ein stabiles Ziel feststellen?

Auf der Validierung müssen zwei Messpunkte in Folge mindestens 90 %
direkte Einzelantworten und mindestens 25 % vollständige Gruppen auf
neuen Namen erreichen. Das sind mindestens 807 von 896 Antworten und
14 von 56 Gruppen. T zählt die Beispiele bis zum ersten dieser beiden
Punkte. Ohne bestätigte Serie ist T ab dem vorletzten Zeitpunkt von
9.216 Beispielen rechtszensiert. Für die begrenzte Wartezeit zählt
dann der Horizont. Eine Zensierung sagt nichts darüber, wie lange ein
Erfolg danach noch dauern würde.

| Voraufgaben | Übung | Start einzeln | T | Ende einzeln | Ende Gruppen | Fläche Gruppen |
|---|---|---:|---:|---:|---:|---:|
| A, B | Alt | 59,0 % | 1.152 | 98,1 % | 48/56 | 0,764 |
| A, B | Ungeübt | 59,0 % | 768 | 98,4 % | 50/56 | 0,733 |
| A, B | Neue Zuordnung | 40,2 % | 2.304 | 97,8 % | 45/56 | 0,597 |
| A′, B | Alt | 25,2 % | zensiert | 85,9 % | 0/56 | 0,000 |
| A′, B | Ungeübt | 25,2 % | zensiert | 83,6 % | 0/56 | 0,000 |
| A′, B | Neue Zuordnung | 16,6 % | 6.144 | 96,0 % | 39/56 | 0,298 |
| Nur B | Alt | 0,0 % | zensiert | 76,2 % | 0/56 | 0,000 |
| Nur B | Ungeübt | 0,0 % | zensiert | 76,7 % | 0/56 | 0,000 |
| Nur B | Neue Zuordnung | 0,0 % | zensiert | 79,0 % | 0/56 | 0,000 |
| Frisch | Alt | 0,0 % | zensiert | 68,2 % | 0/56 | 0,000 |
| Frisch | Ungeübt | 0,0 % | zensiert | 73,7 % | 0/56 | 0,000 |
| Frisch | Neue Zuordnung | 0,0 % | zensiert | 75,1 % | 0/56 | 0,000 |

Die Fläche integriert die Gruppenquote über alle 12.288 Beispiele per
Trapezregel und teilt durch das Gesamtbudget. Der begrenzte Zeitvorteil
für die alte Zuordnung gegenüber der neuen beträgt nach A und B 1.536
Beispiele, nach A′ und B −3.072. Die Differenz von 4.608 ist ein
Entwicklungswert. Bereits bei null Beispielen unterscheiden sich die
Leistungen. Der Unterschied könnte deshalb ganz oder teilweise auf die
Restleistung, die besondere Voraufgabe oder die gewählten Ports zurückgehen.
Mit einer strengeren Gruppenschwelle von 50 % allein liegt T nach A und B
bei beiden Zuordnungen bei 2.304. Das Ergebnis ist empfindlich gegenüber
der Definition des Ziels. Die Hauptprüfung benötigt neue Starts.

## Reproduktion

[Kontrollgraphen](recovery/life-a-controls.json.gz) ·
[gleichmäßiges Raster](recovery/life-a-short.json.gz) ·
[dichtes Anfangsraster](recovery/life-a-early.json.gz)

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/recovery_speed.py" docs/benchmarks/recovery/life-a*.json.gz
python3 -B "$tools/recovery_study_check.py" docs/benchmarks/recovery/life-a*.json.gz --seed 18001 --deep
~~~

Die Skripte prüfen bei allen 24 kurzen Läufen die zehn gemeinsamen
Modellstände der beiden Raster auf Bytegleichheit. Der letzte Stand
gehört dazu. Das dichte Raster erfasst zusätzlich 2, 4, 8, 12, 16, 24
und 48 Updates. Für die Neuerzeugung nach der ersten Lernfolge mit
demselben Programm und demselben lokalen `root`

~~~sh
python3 -B "$tools/recovery_study.py" "$root/history" --fixed-ports --seeds 18001 \
  --arms onlyB onlyB-A prior priorB priorB-A fresh-new AB-new priorB-new onlyB-new --output controls.json.gz
for name in short early
do
  prefix=
  if [ "$name" = early ]; then prefix=early-; fi
  set --
  for src in AB priorB onlyB fresh
  do
    for target in unseen untrained old
    do
      set -- "$@" "$src-$prefix$target"
    done
  done
  python3 -B "$tools/recovery_study.py" "$root/history" --fixed-ports --seeds 18001 \
    --arms "$@" --output "$name.json.gz"
done
~~~
