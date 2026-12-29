# Die Schranke ab Trainingsbeginn ist empfindlich gegenüber dem Startwert

Mit negativer Startkopplung gelingen 214 von 220 unbekannten Zahlen
nach einer vertrauten Frage, mit positiver keine. Damit verfehlt
die gemeinsame Begrenzung auf `D = 0,02` die [drei Ziele](dialog-year-drift-protocol.md).
Auch die bessere Initialisierung verliert bei neuer Frageform
46 und im langen Rahmen 16 Treffer gegenüber ihrem Ausgangslauf.

## Vollständige freie Antworten

Beide Graphen 16461 erhalten unverändert vier Fragetypen pro
Trainingszahl. Die [Kontrollen](dialog-year-slow.md) haben denselben
Start und keine Schrittbegrenzung. Zahlen in Klammern bezeichnen
die Treffer unter 220 benachbarten bekannten Jahreszahlen.
Die Hauptwerte zählen je 220 unbekannte Zahlen samt Stopp.

| Rahmen | Positiv zuvor | Positiv begrenzt | Negativ zuvor | Negativ begrenzt |
|---|---:|---:|---:|---:|
| `end` |116 (108)|139 (129)|213 (216)|215 (220)|
| `period` |146 (147)|55 (67)|207 (220)|216 (220)|
| `sentence` |17 (18)|23 (25)|173 (212)|215 (220)|
| `question` |13 (14)|0 (1)|173 (197)|214 (220)|
| `new` |11|0|53|7|
| `long` |12|0|16|0|

Die Fehler unterscheiden sich. Beim langen Rahmen liefert der
positive Start 220 gültige, aber falsche Jahreszahlen. Beim negativen
Start gibt es nur 15 Stopps vor dem Limit und keine gültige Jahreszahl.
Die Trefferquote bei bekannter Frageform misst hier vor allem die
Übertragung auf andere Ziffernkombinationen.

## Lernen und Übertragung auseinanderhalten

Die Eingangsverstärkung wechselt beim positiven Start bis zum ersten
Messpunkt in Epoche 3 von +0,05 auf −0,0603. Sie endet bei −0,1980 mit
Retention 0,8724 und Kopplung +0,7394. Der negative Start endet bei
+0,0479, Retention 0,9692 und Kopplung −0,7496. Das Vorzeichen
des wirksamen Produkts allein trennt Erfolg und Misserfolg nicht.

Die eingefrorenen Modelle beantworten alle 3.520 Trainingsfragen auf
der CPU mit vorgegebenem korrektem Präfix. Bei 880 gemeinsamen
Aufgaben stimmt die Bewertung aller fünf Entscheidungen in beiden
Läufen mit der freien GPU-Generierung überein.

| Start | Letztes Verlustfenster | Verlust am Endstand | Richtige Positionen von 17.600 | Alle fünf von 3.520 |
|---|---:|---:|---:|---:|
| [Positiv](dialog-year-copy/final/drift-positive.json.gz) |0,74265|0,73182|13209|910|
| [Negativ](dialog-year-copy/final/drift-negative.json.gz) |0,02417|0,00358|17598|3518|

Schon nach zwölf Epochen liegen die Trainingsverluste bei 1,70 und
0,117. Ein spätes Begrenzen lässt sich separat prüfen, da der
[letzte Schritt ohne Grenze](dialog-year-steps.md) eine andere
Fehlerquelle aufgezeigt hat. Aus einem einzigen Startgraphen
lässt sich keine generelle Empfehlung der Kopplung ableiten.

## Ressourcen und Prüfung

Pro Lauf 48 Epochen, 5.280 Updates, 3.886.080 Übergänge und 844.800
Ziele. Am Schluss 800 Zellen und 29.770 Verbindungen. Gemessen
wurden die Laufzeiten der Prozesse und der höchste beobachtete
GPU-Speicher beim Training auf der RTX 3060.

| Start | Training s | Max. RSS KiB | GPU MiB | Freie Ausgabe s | CPU-Prüfung s | CPU RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| [Positiv](dialog-year-copy/drift-positive-16461.json.gz) |336,88|319332|362|4,59|41,24|30984|
| [Negativ](dialog-year-copy/drift-negative-16461.json.gz) |321,28|318004|330|3,99|49,95|31040|

~~~sh
d=docs/benchmarks/dialog-year-copy
for v in positive negative
do
  a="$d/drift-$v-16461.json.gz"
  python3 -B docs/benchmarks/tools/dialog_year_copy.py "$a"
  python3 -B docs/benchmarks/tools/dialog_year_final.py "$a" "$d/final/drift-$v.json.gz"
done
~~~

Die [Beschränkung erst ab der Feinabstimmung](dialog-year-late.md)
erreicht die beiden Kurzaufgaben mit beiden Startkopplungen.
