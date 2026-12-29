# Vierstellige Zahlen im direkten Dialoggraphen

Im ersten deutschen Absatztraining bricht die Ausgabe schon bei
bekannten Fragen zusammen. Die neue Diagnose entfernt die Wahl
zwischen mehreren Jahren. Es steht genau eine Zahl im Prompt. Der
Graph muss alle vier Ziffern in richtiger Reihenfolge selbst erzeugen
und stoppen. Es gibt weder Ziffernfilter noch eine externe
Begrenzung auf vier Ausgabeschritte.

## Vor dem ersten Training

Von 1000 bis 2099 bleiben die 220 Zahlen mit durch fünf teilbarer
Quersumme vollständig aus dem Training. So fehlen pro dreistelligem
Präfix genau zwei Endziffern. Als Kontrolle dient jeweils die nächste
Endziffer modulo zehn mit unverändertem Präfix. Das ergibt 220
verschiedene im Training vorkommende Zahlen. Je Beispiel enthält
die Antwort vier einzelne Ziffern und das Endsignal. Die Auswertung
endet nach spätestens 16 Schritten.

- `mixed` nutzt jede der 880 übrigen Zahlen in vier deutschen
  Aufforderungen. Die Zahl steht am Schluss, vor dem Punkt, vor
  einem weiteren Satz oder vor der Frage und der Antwortmarkierung.
- `end` wiederholt nur die erste Aufforderung viermal pro Zahl.
  Das ist eine leichtere Kontrollaufgabe. Durch die kürzeren Texte
  und weniger Wortverschmelzungen ändern sich Rechenbudget und
  Portanzahl. Ein Unterschied allein belegt keinen kausalen Effekt
  des Abstands.

Für beide Varianten verwenden wir Graphstart 16461, 160 Kernzellen,
Grad 40, drei Takte, 256 mögliche Wortverschmelzungen, getrennte
Leerzeichen, 16 Epochen mit 32 Beispielen je Batch, 1.760 Updates,
281.600 Ziele und Lernrate 0,005. Zell- und Schreibregel entsprechen
dem [deutschen Absatztraining](german-years-protocol.md). Die
[gemeinsame GPU-Aufnahme](german-padding.md) erlaubt bis zu 16
zusätzliche Schritte je Folge.

## Kriterien

Erstes Entwicklungsziel für `mixed` sind mindestens **198 von 220**
exakte Antworten bei neuen Zahlen am Promptende und **165 von 220**
bei der trainierten Frageform. Primär zählt die gesamte Antwort
mit Stopp, ohne nachträgliches Entfernen von Zeichen. Zusätzlich
zählen wir gültige Jahre, Stopp und positionsrichtige Ziffern
jeweils über alle Fälle. Zwei neue Wortfolgen und ein Vergleich mit
dem auf eine Aufforderung beschränkten Training dienen der Diagnose.
In der Gruppe `seen` sind die Zahlen bekannt. Für `end` ist von den
vier Formulierungen nur die erste bekannt.

Die [Daten, Inferenz und Auswertung](tools/dialog_year_copy.py)
verwenden ausschließlich den direkten Dialoggraphen. Die synthetische
Prüfung steht für sich. Das Lesen natürlicher Absätze sowie die
Auswahl des richtigen Ereignisses sind zusätzliche Aufgaben.

~~~sh
for v in mixed end
do
  python3 -B docs/benchmarks/tools/dialog_year_copy.py \
    "/tmp/$v.json.gz" --train "/tmp/years-$v" --variant "$v"
  python3 -B docs/benchmarks/tools/dialog_year_copy.py "/tmp/$v.json.gz"
done
~~~

## Folgelauf mit dreifachem Budget

Der erste gemischte Lauf erreicht nach 16 Epochen 139 von 220 am
Ende und 64 von 220 bei der Frage. Der Trainingsverlust sinkt noch.
Wir wiederholen `mixed` mit `--epochs 48` ab demselben Startgraphen.
Alle drei Phasen werden entsprechend länger. Das verändert auch die
Zeitpunkte struktureller Eingriffe. Die beiden Entwicklungshürden
bleiben bestehen. Wir berichten alle sechs Gruppen neuer Zahlen.
Diese Entscheidung folgt der Einsicht in den ersten Lauf und dient
der Entwicklung.
