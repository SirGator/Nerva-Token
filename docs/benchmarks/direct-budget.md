# Zellbias bei gleicher Obergrenze für Parameter und Kantenbesuche

Mit individuellem Bias trifft der direkte Graph beide Tierverben in
**307 von 320 Paaren**. Die größere Variante mit gemeinsamem Bias löst
kein vollständiges Paar. Bei englischer Prosa erreicht der Vorteil des
individuellen Bias die vorab festgelegte Größe in zwei von fünf Starts.
Hier bleibt der Vergleich offen.

[Vorabprotokoll](direct-budget-protocol.md) · [180 Messzeilen](direct-budget.tsv) ·
[Auswertung](tools/direct_budget.py) · [Programm](../../examples/neural_signal.rs)

## Vergleich

Beide Hauptvarianten dürfen bis zu 16.002 trainierbare Werte und
64.000 Kantenbesuche pro Token nutzen. Die Startgröße ergibt sich aus
dem [Größenrechner](../../src/model/neural_token/size.rs) für 135 Tokens,
Grad 16 und vier Takte. Fünf Initialisierungen sehen pro Korpus dieselben
Trainingsfolgen in derselben Reihenfolge. Die Graphform bleibt fest.

| Variante | Bias | Neuronen | Synapsen | Parameter | Besuche pro Token |
|---|---|---:|---:|---:|---:|
| shared | gemeinsam | 1.000 | 16.000 | 16.002 | 64.000 |
| cell | je Zelle | 941 | 15.056 | 15.998 | 60.224 |
| narrow | gemeinsam | 941 | 15.056 | 15.058 | 60.224 |

Bei `cell` stehen 59 Zellen weniger zur Verfügung als bei `shared`.
Die Kontrolle `narrow` hat denselben Startgraphen wie `cell` und
nutzt weniger Parameter. Ihre anfänglichen Validierungswerte stimmen
in allen zehn Vergleichen mit `cell` überein. Alle Differenzen unten
sind aus ungerundeten Messwerten berechnet.

## Geschichten

Bei einem Paar wechselt das Tier. Bis zur Verbentscheidung ist der
weitere Text in beiden Eingaben gleich. Beide richtigen Verben müssen
gegen das gesamte Vokabular gewinnen. Pro Start gibt es 64 Paare mit im
Training ungesehenen Präfixen. Die Differenzen zählen zusätzliche Paare.

| Start | shared | cell | narrow | cell − shared | cell − narrow |
|---|---:|---:|---:|---:|---:|
| 16701 | 0 | 62 | 6 | +62 | +56 |
| 16702 | 0 | 59 | 1 | +59 | +58 |
| 16703 | 0 | 64 | 3 | +64 | +61 |
| 16704 | 0 | 59 | 0 | +59 | +59 |
| 16705 | 0 | 63 | 0 | +63 | +63 |
| Mittel | 0 | 61,4 | 2,0 | +61,4 | +59,4 |

Das Hauptkriterium von mindestens acht zusätzlichen Paaren gegenüber
`shared` in mindestens vier Starts ist in **allen fünf** erfüllt.
Der Vorteil gegenüber der gleich großen Kontrolle beträgt mindestens
56 Paare pro Start. Eine geringere Graphgröße allein erklärt den Befund
somit nicht.

| Variante | NLL in Nats pro Ziel | Verben /640 | Paare /320 | Frei erzeugte Verbpaare /320 | Paare ohne Schreibung /320 |
|---|---:|---:|---:|---:|---:|
| shared | 1,944994 | 62 | 0 | 4 | 0 |
| cell | 1,331300 | 627 | 307 | 311 | 267 |
| narrow | 1,904059 | 105 | 10 | 4 | 6 |

Bei freier Fortsetzung speist das Netz ab dem Tier eigene Entscheidungen
wieder ein. Der Zwischenraum bis zum Verb kann sich zwischen den Tieren
unterscheiden. Bewertet wird hier das Verb an der vorgesehenen Position.
Eine Prüfung der ganzen Grammatik wie im [Datenversuch](direct-data.md)
ist in dieser Zahl nicht enthalten. Ohne Schreiben neuer synaptischer
Spuren im Test sinkt die Summe bei `cell` um 40 Paare. Das Archiv enthält
Summen je Lauf. Welche einzelnen Paare verloren gehen oder hinzukommen,
lässt sich daraus nicht rekonstruieren.

## Englische Prosa

Jeder Start bewertet dieselben 256 Testfenster mit 22 Zielen aus einem
zurückgehaltenen Buch. Die Tabelle zeigt Nats pro Ziel. Negative
Differenzen bedeuten einen geringeren Verlust bei `cell`.

| Start | shared | cell | narrow | cell − shared | cell − narrow |
|---|---:|---:|---:|---:|---:|
| 16701 | 4,566074 | 4,547738 | 4,561815 | −0,018337 | −0,014077 |
| 16702 | 4,568811 | 4,543981 | 4,563760 | −0,024831 | −0,019780 |
| 16703 | 4,572307 | 4,548180 | 4,562195 | −0,024127 | −0,014015 |
| 16704 | 4,561222 | 4,546278 | 4,566811 | −0,014944 | −0,020533 |
| 16705 | 4,560191 | 4,568445 | 4,563161 | +0,008254 | +0,005284 |
| Mittel | 4,565721 | 4,550924 | 4,563548 | −0,014797 | −0,012624 |

In vier Starts liegt der Verlust mit Zellbias unter dem der großen
Referenz. Nur 16702 und 16703 erreichen den geforderten Abstand von 0,02.
Die umgekehrte Schwelle erreicht kein Start. Keine Variante erfüllt das
Kriterium in vier Starts. Die fünf Initialisierungen prüfen die Streuung
auf denselben bereits bekannten Testdaten. Aussagen über andere Bücher,
allgemeines Regelverständnis oder die günstigste Verteilung größerer
Budgets erfordern eigene Vergleiche.

## Kosten und Reproduktion

30 CPU-Läufe auf einem AMD Ryzen 9 7900X, bis zu vier parallel.
Je Lauf 1.024 Updates, 90.112 Trainingsziele und 360.448 Vorwärtstakte.
Das Training dauerte pro Lauf 102,24 bis 122,83 s, mit Auswertung
109,75 bis 134,53 s. Maximal gemeldeter Prozess-RSS 23.876 KiB.
Die Messung lief mit [Token 570469f][run] und [Framework ed2f1bb][core].
Die nachträglich erweiterte Prüfung des Archivs wertet die
[vorab festgelegten Grenzen][plan] mit Dezimalzahlen aus.

Die ersten beiden Befehle benötigen weder Trainingsdaten noch einen
Graphen. Für den neuen Lauf müssen die lokalen Dateien `pg11.raw`,
`pg12.raw` und `pg55.raw` vorliegen. Das Skript kontrolliert ihre
[Prüfsummen](tools/direct_signal.py) und verlangt einen neuen Ausgabepfad.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/direct_budget.py" --report docs/benchmarks/direct-budget.tsv
python3 -B -m unittest discover -s "$tools" -p 'test_direct_budget.py'
root=$(mktemp -d)
python3 -B "$tools/direct_budget.py" --jobs 4 --output "$root/new.tsv" \
  --books ../../Messungen/token-text/gutenberg-prose
~~~

[run]: https://github.com/SirGator/Nerva-Token/tree/570469fa4f0f2e17068ae2344611ddc515c17b4e
[core]: https://github.com/SirGator/NERVA/tree/ed2f1bbe068ef31a049c602e82410f3457793dda
[plan]: https://github.com/SirGator/Nerva-Token/blob/d066dcd7c2fb8ae0b633d7b6f5c85a0820a296ff/docs/benchmarks/direct-budget-protocol.md
