# Wie getrennt sind Hemisphären ohne direkte Brücken?

**Eine gemeinsame Ausgabe kann als Rückweg dienen.** Mit 16 Gruppen und
null direkten Brücken erreichte ein künstlicher Impuls nach zwei Takten
238 von 240 gerichteten Gruppenpaaren. Nach Sperren der 69 Rückkontakte
blieben die Änderungen in allen anderen Gruppen für die gemessenen
sechs Zeitpunkte exakt null. Bei drei direkten Brücken je Zielzelle
dagegen reagierten die Nachbarn schon nach einem Takt.

Das ist eine technische Untersuchung an **einer untrainierten
Startfamilie** 19080 im CPU-Modell. Die Messung belegt einen Signalweg.
Sie entscheidet weder über die bevorzugte Zahl von Hemisphären noch über
Lernerfolg, Verständnistiefe oder die Wirkung auf spätere Interferenz.

[Architekturauftrag][goal] · [Graphen](graphs-19080.json.gz) ·
[Zeitverläufe](paths-19080.json.gz) · [Einzelfall](relay-19080.json.gz)
· [Konstruktor][construct] · [Einlesen und Prüfung](../tools/hemisphere_audit.py)

## Was konstant bleibt

Im vorhandenen NERVA-Framework erzeugt der [Token-Konstruktor][build]
286 normale Zellen. Die 23 Eingänge, 23 Ausgänge, ihre Projektionen,
alle initialen Zellwerte und das gemeinsame Update-Gate bleiben
identisch. 240 innere Zellen haben je zwölf eingehende und zwölf
ausgehende Kernkontakte. 48 innere Zellen sind hemmend. Die Gesamtzahl
beträgt 552 Kontakte zum Kern, 2.880 innerhalb des Kerns, 552 vom Kern
zur Ausgabe und 69 von dort zurück, zusammen **4.053**. Bei gleicher
Kontakt-ID bleiben Ziel und Anfangsgewicht fest.

Die Position der Zellen innerhalb jeder Gruppe wird reproduzierbar
gemischt. Der Ring verbindet jedes Ziel lokal mit den nächsten 12−b
Positionen und mit b Positionen der Vorgängergruppe. Die Zahl b gilt
je Zelle. Die Zahl direkter Brücken im ganzen Graphen ist 240b. Für
H = 1 gibt es nur b = 0. Für die sechs anderen Gruppenzahlen gilt
b ∈ {0, 1, 3, 6}. Die Gruppen sind nur beim Bau und in der Messung
bekannt. Der laufende Graph trägt keine Zuständigkeiten für Aufgaben.

**25 Ringe und je zwei Tauschkontrollen** wurden zweimal gebaut,
exportiert und mit dem früheren [CPU-Instrument][instrument] gelesen.
Für jeden Ring prüfen wir die zyklischen Verschiebungen aus den
tatsächlichen Kontaktplätzen ohne Zugriff auf die Zufallsfolge des
Konstruktors. In jeder Gruppe existieren nach dem Export Wege von
jeder inneren Zelle zu jeder anderen, direkte Zugänge von den Eingängen
und zur Ausgabe. Jeder Ausgang hat mindestens einen erregenden
Eingang. Alle sieben bloßen Beschriftungen der Ein-Gruppen-Referenz
liefern bytegleiche Modelle, Antworten und dieselben Aktivitäts- und
Logitwerte auf 27 Prüfsequenzen.

## Was die zufälligen Kontrollen verändern

Die Tauschvarianten ziehen jeweils 28.800 Vorschläge innerhalb desselben
gerichteten Gruppenpaars und derselben Polarität. Pro Vorschlag wechseln
zwei Kontakte ihre Quellen. Selbstkanten und doppelte Kontakte sind
ausgeschlossen. Damit bleiben auch die Zahl hemmender Eingänge pro
Ziel und die Grade jeder Quelle erhalten. Zwischen den Grundbedingungen
kann sich die Verteilung der Polaritäten je Ziel ändern. Die folgenden
Zahlen beziehen sich auf b = 0 und getrennt auf die beiden Zufallsfolgen.

| H | Zellen je Gruppe | Angenommene Tausche | Gleiche Kanten wie im Ring von 2.880 | Richtungen mit Zwei-Schritt-Weg über Ausgabe | Zahl solcher Wege |
|---:|---:|---:|---:|---:|---:|
| 1 | 240 | 25.863 / 25.916 | 160 / 151 | entfällt | 0 |
| 2 | 120 | 23.102 / 23.092 | 294 / 315 | 2 von 2 | 864 |
| 3 | 80 | 19.950 / 20.136 | 527 / 489 | 6 von 6 | 1.139 |
| 4 | 60 | 17.864 / 17.895 | 636 / 656 | 12 von 12 | 1.250 |
| 6 | 40 | 13.548 / 13.303 | 916 / 914 | 30 von 30 | 1.413 |
| 8 | 30 | 9.241 / 9.482 | 1.283 / 1.278 | 56 von 56 | 1.459 |
| 16 | 15 | 522 / 559 | 2.532 / 2.525 | 239 von 240 | 1.546 |

Bei H = 16 belegt jedes Ziel bereits zwölf von 14 möglichen lokalen
Quellen. Rund 88 % der ursprünglichen Kanten bleiben erhalten. Die
Tauschvarianten sind also nur eingeschränkte Gegenproben. Selbst bei
vielen akzeptierten Tauschen ist keine Gleichverteilung über alle
zulässigen Graphen gezeigt. Die 75 Graphen sind keine 75 unabhängigen
Initialisierungen.

## Wann und wo der Impuls ankommt

![Vier Kontrollgraphen mit und ohne direkte Verbindungen und Rückkontakte](transfer.svg)

In jeder der 25 Ringbedingungen lesen zwei Kopien dasselbe Zeichen
`A`. Beim ersten freien Takt bekommt in einer Kopie jede Zelle
einer Quellgruppe kurz den Strom +0,4. Die andere Kopie erhält keinen
Impuls. Pro Quelle und Ziel messen wir den größten Betrag des
Aktivitätsunterschieds einer Zielzelle. Takt 0 ist der Impuls selbst.
Die Messung endet nach fünf weiteren freien Takten vor Rückführung
des ersten ausgegebenen Zeichens. Alle Quellgruppen werden einzeln
geprüft. Eigene Gruppen zählen nicht zu den Paaren.

Die zusätzlichen Kopien sperren die 69 Rückkontakte, die direkten
Brücken oder beides. Bei null direkten Brücken gibt es nur die beiden
unterschiedlichen Bedingungen. Daraus ergeben sich 86 verschiedene
Graph- und Sperrkombinationen. Die 745 Zeitverläufe schließen je
Kombination eine Referenz und einen Nullimpuls ein sowie je Ring eine
erneute Referenz nach Aufheben der Sperren. Kein Signal erreichte
eine Zelle früher, als es der verbleibende gerichtete Graph zuließ.
Nach Entfernen beider Wege blieb jede Fremdgruppe unverändert.

| 16 Gruppen nach zwei Takten | Strukturell erreichbar | Betrag > 0 | Betrag > 0,000001 |
|---|---:|---:|---:|
| b = 0, Rückwege offen | 239 | 238 | 236 |
| b = 0, Rückwege gesperrt | 0 | 0 | 0 |
| b = 3, beide Wege offen | 239 | 238 | 236 |
| b = 3, nur direkte Brücken | 32 | 32 | 32 |
| b = 3, nur Rückwege | 239 | 238 | 236 |
| b = 3, beide Wege gesperrt | 0 | 0 | 0 |

Die Schranke 0,000001 ist eine zusätzliche technische Anzeigegrenze.
Eine Änderung nahe der Rechengenauigkeit liefert wenig Evidenz für
einen brauchbaren Signalweg. Bei b = 0 und H = 16 beträgt der größte
Betrag nach zwei Takten etwa 0,000090. Bei b = 3 mit beiden Wegen
liegt er bei etwa 0,051. Schon die ähnlichen Paarzahlen verdecken
diesen Unterschied. Die Gesamtstärke des Impulses pro Gruppe variiert
mit der Gruppengröße. Ein Vergleich der Amplituden zwischen verschiedenen
H bräuchte eine weitere Kontrolle mit gleicher Gesamtstärke.

## Warum ein vorhandener Weg stumm bleibt

![Aktivität des Ausgangs und Wirkung zweier einzelner Kontaktsperren](relay.svg)

Dieser **nachträglich ausgewählte Einzelfall** stammt aus dem Ring mit
H = 16 und b = 0. Gruppen und Zellen beginnen bei null. Für die
Richtung 6 → 11 gibt es keinen Weg von zwei Schritten. Für 1 → 5
gibt es genau einen, der nach zwei Schritten trotzdem keine messbare
Änderung liefert.

~~~text
Hemmende Kernzelle 65  ── Kontakt 4025 ──▶  Ausgang 23
Ausgang 23             ── Kontakt  555 ──▶  Kernzelle 129
~~~

Einen Takt nach dem Impuls hat Ausgang 23 ohne Gruppenimpuls eine
Aktivität von −0,000241 und mit Gruppenimpuls −0,004433. Beide Werte
schließen den [vorhandenen Übertragungsweg][gate]. Das verwendete
Routing berechnet die logistische Funktion von 16 mal der Aktivität
und verwirft Werte unter 0,50000006.

Wir geben beiden Kopien im Impulstakt denselben Zusatzstrom an Ausgang
23. Mit +0,05 sind beide Aktivitäten positiv, 0,017618 und 0,014036.
Der Unterschied an Zelle 129 nach zwei Takten beträgt −0,000004103.
Sperre von Kontakt 4025 beseitigt bereits den Unterschied am Ausgang.
Sperre von 555 erhält ihn dort, beseitigt aber die Wirkung an 129.
Sperre von 553 zu einem anderen Ziel lässt die Wirkung unverändert.
Der gleich starke Zusatzstrom am benachbarten Ausgang 24 erzeugt keine
Wirkung an 129. Die [vollständige Messreihe](../tools/hemisphere_relay.py)
enthält sieben Stromstärken, die drei Sperren und die Kontrollstelle.

## Konsequenzen für den Vergleich lernender Netze

1. Trenne direkte Brücken von gemeinsam benutzten rückführenden
   Populationen. Budgetiere beide und prüfe ihre Wirkung einzeln.
2. Miss für jede relevante Strecke sowohl die früheste mögliche als
   auch die tatsächlich beobachtete Übertragung. Die Richtung der
   Kontaktänderung und das Vorzeichen der Aktivität sind verschiedene
   Größen.
3. Variiere die innere Verschaltung einer Gruppe getrennt von ihren
   Außengrenzen. Eine dichte kleine Gruppe kann den zulässigen
   Unterschied zweier Gewebeformen stark einschränken.
4. Eine technische Sperre reduziert die Zahl aktiver Kontakte. Für
   Aussagen über einen Lernvorteil braucht es zusätzlich gradgleiche
   Kontrollen, neue Startfamilien und eine echte Verhaltensaufgabe.

## Wiederholen

Ab dem Wurzelverzeichnis von Nerva_Tokens. Zum Prüfen der Archive
reichen Python und NumPy. Matplotlib wird nur für die Bilder benötigt.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/hemispheres
python3 -B "$tools/hemisphere_audit.py" "$p/graphs-19080.json.gz"
python3 -B "$tools/hemisphere_paths.py" "$p/graphs-19080.json.gz" "$p/paths-19080.json.gz"
python3 -B "$tools/hemisphere_relay.py" "$p"
python3 -B -m unittest discover -s "$tools" -p 'test_hemisphere*.py'
python3 -B "$tools/hemisphere_figures.py" "$p"
~~~

Der [erweiterte Messstand][pulse] kann alle drei Versuche erneut ausführen.
Bei vorhandenen Archiven vergleicht er die neuen Daten mit der
veröffentlichten Messung. Die zweite Ausführung hat die Konstruktionen
und Zeitverläufe reproduziert.

~~~sh
cargo test --locked --offline --release --features checkpoint --example neural_dialog
cargo build --locked --offline --release --features checkpoint --example neural_dialog
bin=target/release/examples/neural_dialog
python3 -B "$tools/hemisphere_audit.py" "$p/graphs-19080.json.gz" --exporter "$bin"
python3 -B "$tools/hemisphere_paths.py" "$p/graphs-19080.json.gz" "$p/paths-19080.json.gz" --binary "$bin"
python3 -B "$tools/hemisphere_relay.py" "$p" --binary "$bin"
~~~

[goal]: https://github.com/SirGator/NERVA/blob/e222342894f480a58a395eafdf49954e16548f5a/docs/architecture-research-goal.md
[construct]: https://github.com/SirGator/Nerva-Token/blob/882eddcf2310b099f177fcf95612ef54fc4c4214/examples/neural_dialog/hemispheres.rs
[build]: https://github.com/SirGator/Nerva-Token/blob/882eddcf2310b099f177fcf95612ef54fc4c4214/examples/neural_dialog/train.rs
[instrument]: https://github.com/SirGator/Nerva-Token/blob/f1eb83e7ab11d5d199c23de4d46db008e28be27e/examples/neural_dialog/recovery.rs
[pulse]: https://github.com/SirGator/Nerva-Token/tree/9ce96871f925e16b7806d83d8a2f01d516f7996e
[gate]: https://github.com/SirGator/NERVA/blob/a6a5020705f357abb851032e4cc425f475f42769/src/runtime/iterative/routing.rs#L118-L121
