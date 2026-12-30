# Der erste Wortteil stimmt, dann endet die Antwort

Bei genau einem verlängerten Ziel treffen die beiden Graphen in
**126 von 384** Aufgaben das erste Wortteil-Token. In **allen 126**
Fällen folgt unmittelbar das Endsignal. Keine der 384 verlangten
Zusammensetzungen gelingt. Ist bei gleicher Eingabelänge nur der
andere Begriff verlängert, gelingen 149 vollständige Antworten.
Damit trifft der [vorab formulierte Hinweis auf verfrühtes Beenden](dialog-assistant-name-parts-protocol.md)
für Wortwahl und Namensänderung in beiden Graphen zu.

| Netz | Aufgabe | Beide kurz | Nur Ablenker länger | Nur Ziel länger, erster Teil | Beide länger, erster Teil |
| --- | --- | ---: | ---: | ---: | ---: |
| `all` | Wortwahl | 65 | 42 | 33 | 26 |
| `oja` | Wortwahl | 66 | 45 | 36 | 30 |
| `all` | Änderung | 48 | 30 | 26 | 17 |
| `oja` | Änderung | 54 | 32 | 31 | 21 |

Die Zahlen beziehen sich auf je 96 Fragen. Die ersten beiden
Ergebnisspalten verlangen die vollständige Ausgabe einschließlich
Endsignal. In den letzten beiden Spalten gelingt jeweils keine
einzige vollständige Antwort. Auch wenn beide Begriffe länger sind,
endet jede richtige Anfangswahl sofort. Sobald das linke, das
rechte oder beide Wörter verlängert werden, erreicht kein Graph
eine vollständige Vierergruppe. Ohne Verlängerung sind es pro Zeile
6, 4, 0 und 1 von je 24.

## Was die Beobachtung eingrenzt

Die [Übungen](dialog-assistant-practice-protocol.md) für genau
diese beiden Aufgaben verlangen jedes Mal **ein** Worttoken und
anschließend das Ende. Das erlernte Beenden passt lückenlos zu
den Übungszielen. Die Fortsetzung bei einem Namen mit mehreren
Tokens wurde dort nie verlangt. Zusätzlich geht die Leistung schon
beim ersten Teil des Namens zurück. Die 126 Anfangstreffer allein
zeigen weder, dass der zweite Teil gespeichert war, noch dass das
Beenden die einzige Ursache der falschen Antwort war.

Im nächsten Schritt lässt sich die Lernvoraussetzung prüfen, indem
kurze und zusammengesetzte Namen im selben Graphen vorkommen.
Der Gegenversuch muss unbeteiligte kurze Begriffe sowie bisher
ungesehene Kombinationen beider Teile enthalten. Ein erzwungenes
Übergehen des Endsignals wäre keine frei erzeugte Lösung.

## Aufwand und Kontrolle

Je Graph 768 Anfragen und 66 frühere Kontrollanfragen. Das Programm
prüft jede einzelne Eingabefolge auf die zusätzlichen Reize genau
an den erwarteten Stellen. Beide Komponenten sind im Training als
Eingabe und als Ziel belegt. Die 192 unveränderten Fragen und die
allgemeinen Kontrollen reproduzieren ihre früheren Ausgaben.

| Archiv | Sekunden auf gemeinsam genutzter GPU | CPU-Sekunden | Prozessspitze KiB |
| --- | ---: | ---: | ---: |
| [`all`](dialog-assistant/name-parts-all-17034.json.gz) | 4,156 | 3,543 | 307.176 |
| [`oja`](dialog-assistant/name-parts-oja-17034.json.gz) | 4,950 | 4,361 | 308.000 |

Die Grafikspeicherspitze der Messung wurde nicht separat ermittelt.

~~~sh
d=docs/benchmarks
for arm in all oja
do
  python3 -B "$d/tools/dialog_assistant_name_parts.py" \
    "$d/dialog-assistant/name-parts-$arm-17034.json.gz" \
    "$d/dialog-assistant/$arm-17034.json.gz" --data "$GERMANQUAD"
done
~~~

[Programm](tools/dialog_assistant_name_parts.py) · [Tests](tools/test_dialog_assistant_name_parts.py)
