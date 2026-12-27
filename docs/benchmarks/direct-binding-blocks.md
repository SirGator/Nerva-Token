# Die Reihenfolge beeinflusst das Binden von zwei Tieren an zwei Orte

Bei einem Graphen mit zwölf bekannten Tierwörtern und einem festen Satzbau
steigt die Zahl vollständig richtig beantworteter Fragepaare von **4 auf
40 von 48**, wenn in der Entwicklung die Reihenfolge der Ortsangaben
jeweils 27 Durchgänge lang konstant bleibt. Das Ergebnis stammt aus der
Auswahl auf einer Initialisierung. Die [Regel für weitere Starts und
die zurückgehaltenen Tierpaare](direct-binding-blocks-protocol.md)
gilt unabhängig davon.

## Was wird gezählt?

Eine Szene benennt beide Tiere, etwa „Am Tor steht ein Hund. Am Bach steht
ein Hahn.“ Einmal beginnt die Frage mit „Vom Tor her“, einmal mit „Vom
Bach her“. Das Netz muss beide Geräusche und den zweiten Ort in der
richtigen Reihenfolge bis einschließlich des Endsymbols frei erzeugen.
Erst zwei vollständig korrekte Fortsetzungen ergeben einen Punkt.
Für eine Vierergruppe muss das auch mit vertauschter Satzreihenfolge
gelingen. Zwölf neue Tierpaare ergeben 96 Einzelprüfungen, 48
Fragepaare und 24 Vierergruppen. Keines dieser Paare kommt beim Lernen vor.

Bei fester Topologie trainieren 1.000 Zellen, 16.000 Synapsen,
109 direkte Ein- und ebenso viele Ausgänge in jedem Lauf an 3.628.800
Zielen. Jedes der 336 Beispiele kommt 432-mal vor. Die Vergleichsarme
unterscheiden sich nur in der Reihenfolge der beiden beschriebenen Orte
während der ersten 6.048 von 12.096 Updates. Pro Lauf beginnen exakt
72.576 Beschreibungen am Tor und ebenso viele am Bach. Ab der
Stabilisierung sind alle Beispiele und ihre Reihenfolge identisch.
Beim Lernen erhalten beide Zielverben das achtfache Gewicht.

## Auswahl mit Start 14701

| Reihenfolge | Bekannte Paare / 168 | Neue Einzelantworten / 96 | Neue Fragepaare / 48 | Vierergruppen / 24 | Verb-NLL | Neue Fragepaare ohne Schreiben |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 14 | 46 | 4 | 0 | 0,419 | 1 |
| gate27 | 168 | 88 | **40** | 17 | 0,151 | 3 |
| gate54 | 168 | 84 | 37 | 16 | 0,245 | 6 |
| gate108 | 168 | 82 | 36 | 13 | 0,219 | 2 |
| brook27 | 168 | 81 | 34 | 14 | 0,288 | 8 |
| brook54 | 168 | 87 | 39 | 17 | 0,168 | 5 |
| brook108 | 168 | 80 | 33 | 13 | 0,224 | 9 |

Die sieben eingefrorenen Modelle reproduzierten alle 672 ursprünglich
ausgegebenen Fortsetzungen bei der Validierung wortgetreu. Ein Eingriff
von Beginn der Szene an senkt den Wert des Gewinners von 40 auf 3.
Der [direkte Tausch von Spuren](direct-binding-swap.md) grenzt den
Einfluss der beim Fragen noch vorhandenen Spuren weiter ein.

Bei der Prüfung längerer Texte zeigt sich eine deutliche Grenze. Bereits bei einem zusätzlichen Zwischensatz
mit sechs Tokens löst gate27 nur zwei von 168 Fragepaaren zu bekannten
Tieren. Der zweite Zwischensatz ergibt ebenfalls zwei. Alle sieben
Läufe haben bis dahin nur die kurze Form beim Training gesehen.
Wortschatz und zeitlicher Abstand ändern sich gemeinsam.

Die sieben parallel ausgeführten CPU-Prozesse benötigten zusammen
18.396,54 s bei bis zu 23.952 KiB RSS je Prozess. Die erneute Auswertung
einschließlich der Schreibkontrolle dauerte insgesamt 25,38 s bei bis
zu 26.512 KiB. Der erste Abschnitt von gate54 stimmt nach 3.024 Updates
mit dem früheren [blocks-Verlauf](direct-binding-practice.md) überein.

[Einzelmessungen](direct-binding-blocks/results.tsv) ·
[Fortsetzungen](direct-binding-blocks/free.tsv) ·
[Prüfung der gespeicherten Graphen](direct-binding-blocks-replay)

~~~bash
python3 -B docs/benchmarks/tools/direct_order.py --interval --jobs 7
python3 -B docs/benchmarks/tools/direct_order.py --interval --report docs/benchmarks/direct-binding-blocks
python3 -B docs/benchmarks/tools/direct_frozen_binding.py --training docs/benchmarks/direct-binding-blocks --report docs/benchmarks/direct-binding-blocks-replay
~~~
