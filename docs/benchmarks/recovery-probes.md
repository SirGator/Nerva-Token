# Wie stark hängt die Antwort vom Zustand und vom Ausleseverfahren ab?

Entwicklungsstart 18001 der [ersten Lernfolge](recovery-acquisition.md),
beide Welten. Die Zahlen beziehen sich ausschließlich auf die Validierung.
Alle Eingriffe erfolgen an eingefrorenen Kopien mit denselben Ports.

## Interne Vorhersage und native Entscheidung

Unmittelbar vor der ersten Antwort kalibriert eine externe lineare
Auslese aus den 32 inneren Aktivitäten die Zielziffer. Je Fragetyp
dienen die ersten 32 geordneten Übungspaare mit je acht Fragen als
Kalibrierung. Die Ridge-Regression mit zentrierten Daten hat eine
Einheitsstrafe auf die Koeffizienten und einen freien Achsenabschnitt.
Keine ihrer Vorhersagen geht als Eingabe an den Graphen zurück.

| Kalibrierung | Messung | Native Antwort mit Punkt | Auslese nur Ziffer | Davon vollständige Gruppen | Vertauschte Ziele, Mittel |
|---|---|---:|---:|---:|---:|
| Initial | Initial | 0 | 682 | 0 | 441,8 |
| A | A | 865 | 808 | 10 | 408,8 |
| A | AB | 529 | 448 | 0 | 441,5 |
| AB | AB | 529 | 785 | 0 | 420,1 |

Je 896 Regelfragen auf vollständig neuen Namen in 56 Gruppen. Die letzte
Spalte mittelt über 16 Permutationen der Trainingsziele. Schon ohne
Regeltraining kann die Auslese einen Teil der Aufgabe lernen. Die 785
Treffer nach Neukalibrierung sind mit decodierbarer Information vereinbar.
Keine gesamte Gruppe besteht die 16 Gegenproben. Die von A übernommene
Auslese fällt nach B auf genau die Hälfte der Einzelentscheidungen.

## Vorübergehende Störung

Von 41 an A vollständigen Gruppen auf neuen Namen wird der Anteil
bestimmt, der bei derselben ID unter Störung vollständig bleibt. Für
Zufallseingriffe ist der Wert das Mittel dreier Ziehungen. Mit der Stärke
wächst die Menge der gesperrten Kontakte innerhalb derselben Ziehung.
Alle Anfangswerte betragen eins. Die Fläche ist durch die Breite des
jeweils untersuchten Bereichs geteilt.

| Eingriff an A | Stärken nach null | Mittlerer Erhalt in derselben Reihenfolge | Fläche |
|---|---|---|---:|
| Gesperrte Kontakte | 16 / 32 / 78 / 156 | 0,496 / 0,358 / 0,008 / 0 | 0,176 |
| Strom an acht inneren Zellen | 0,025 / 0,1 / 0,4 / 1,6 | 0,797 / 0,390 / 0,041 / 0 | 0,097 |
| Erhöhung des Gate-Bias | 0,03125 / 0,125 / 0,5 | 0,976 / 0,805 / 0 | 0,530 |
| Senkung des Gate-Bias | 0,03125 / 0,125 / 0,5 | 0,732 / 0,049 / 0 | 0,146 |

Die Stromimpulse wirken einen Simulationstakt lang, bei
vier Zellen positiv und vier negativ. Eine Änderung am gemeinsamen
Bias gilt für alle Takte. Flächen mit verschiedenen physikalischen
Bedeutungen und Dosisbereichen sind untereinander nicht vergleichbar.

Für einen gezielten Ausfall zählt pro innerer Zelle die Einbuße für
R auf neuen Namen abzüglich der Einbuße für F bei Sperrung ihrer
ausgehenden Kontakte. Die Sortierung verwendet nur die Validierung.
Die Vergleichszellen stammen aus den drei nächsten verfügbaren
Kandidaten nach Eingangsgrad, Ausgangsgrad, mittlerem Ausgangsgewicht
und absoluter Aktivität, bevorzugt mit gleicher Polarität. Jede Größe
wird durch ihre Streuung geteilt. In diesem Piloten dienen dieselben
Fragen zum Einrichten und Ausprobieren der Zielauswahl. Ein Nachweis
auf unabhängigen Fällen erfordert den getrennten Test.

Auch die Form der neuen Namen spielt eine Rolle. Nach der [kurzen
Wiederübung](recovery-speed.md) `AB-early-unseen` bestehen 50/56 Gruppen
auf neuen Namen mit verschiedenen Buchstaben. Bei erstmaliger Abfrage von
Namen mit doppeltem Buchstaben gelingen 685/896 einzelne Antworten und
0/56 Gruppen. Diese zusätzliche Namensform ist eine Verteilungsänderung.

## Reproduktion

[Störungen und Kontrollen](recovery/dose-development.json.gz) ·
[Signale, Auslese und neue Namen](recovery/signals-development.json.gz)

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery
python3 -B "$tools/recovery_probe_check.py" "$p/dose-development.json.gz" "$p/signals-development.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_recovery_probes.py
~~~

Die größeren Aktivitätsmatrizen verbleiben lokal. Die Archive enthalten
Prüfsummen, Rohantworten, Abstände und Vorhersagen auch für die
Kontrollauslesen. Mit dem [CPU-Instrument][instrument] und den
vorherigen Lernfolgen lassen sich die Matrizen erneut erzeugen.

~~~sh
python3 -B "$tools/recovery_diagnostics.py" "$root/history" --seeds 18001 \
  --kinds robustness --output doses.json.gz
set -- A AB-A onlyB-A priorB-A
for src in AB priorB onlyB fresh
do
  for target in unseen untrained old
  do
    set -- "$@" "$src-early-$target"
  done
done
OPENBLAS_NUM_THREADS=1 python3 -B "$tools/recovery_diagnostics.py" "$root/history" \
  --seeds 18001 --kinds signals final --branches "$@" --output signals.json.gz
~~~

[instrument]: https://github.com/SirGator/Nerva-Token/tree/f1eb83e7ab11d5d199c23de4d46db008e28be27e
