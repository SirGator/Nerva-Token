# Wann verrät eine einzelne Zelle die Reihenfolge?

In den 20 Netzen mit später Betonung des Silbentauschs trennte eine anhand
bekannter Wörter ausgewählte Zelle die beiden Reihenfolgen bei **16 von
240** Paaren einen Takt nach dem Namen. Das gelang in sechs Netzen. Nach
Mischen derselben Trainingsgruppen war es **1 von 240**. Die Netzwerke
waren bereits trainiert. Die Zellenauswahl diente nur der Messung.

Die Frage entstand aus der [Studie zu zeitlichen Sequenzen bei
Zebrafinken](https://pmc.ncbi.nlm.nih.gov/articles/PMC5161447/).
Dort geht es unter anderem darum, wie unterschiedliche Folgen von
Klicks unterschiedliche neuronale Antworten hervorrufen. In NERVA
lassen sich einzelne Zellen und ihre Aktivität während zeitlich
verschobener Silben direkt beobachten. Der Vergleich motiviert die
Messung, eine anatomische Entsprechung wird nicht vorausgesetzt.

## Kalibrierung ohne Kenntnis der neuen Wörter

Pro Graph der [unabhängigen Wiederholung](dialog-words-suffix-check.md)
gibt es zwölf ungeordnete Endsilbenpaare mit je zwei bekannten und zwei
zurückgehaltenen Wortanfängen. Für `fe` und `mi` prüfen wir beispielsweise
`Kofemi` und `Komife`. Auf jedem Wortanfang folgen sämtliche sechs
Zeitmuster `·XY`, `X·Y`, `XY·` und deren Umkehrungen. Der Punkt steht für
einen stillen Takt. Ab dem Ende der Definition müssen auch beide Tierarten
mit derselben Schwelle funktionieren.

Für jeden Zeitpunkt und jedes Endsilbenpaar sind 32 interne Zellen
verfügbar. Jede Zelle erhält auf den bekannten Wörtern zwei
Aktivitätsintervalle, eines pro Reihenfolge. Wir wählen die Zelle mit
dem größten Abstand zwischen diesen Intervallen. Bei Gleichstand zählt
die erste in der Ausführungsreihenfolge. Überlappungen zählen als Abstand
null. Der Abstand muss größer als 0,002 sein. Die Grenze liegt in der
Mitte der Lücke. Die Orientierung und Grenze werden festgehalten. Ein
Transfer gelingt, wenn **jede einzelne** neue Antwort der Zelle auf der
richtigen Seite liegt und mehr als 0,001 Abstand zur Grenze hat.

Die Spalte „Nachträglich“ erlaubt die günstigste Zelle und Grenze direkt
auf den neuen Wörtern. Diese Zahl dient als Obergrenze für denselben
Einzelzelltest. „Kalibriert“ zählt die auf bekannten Wörtern trennbaren
Paare. Die Zellen dürfen zu verschiedenen Zeitpunkten verschieden sein.
Jede Spalte hat 240 Fälle pro Zeit und Trainingsfolge. Die zwölf Fälle
innerhalb eines Graphen sind statistisch abhängig.

| Training | Takt | Nachträglich | Kalibriert | Transfer | Netze mit Transfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Silbentausch spät | 6 | 61 | 55 | 11 | 5 |
| | 7 | 54 | 67 | **16** | 6 |
| | 8 | 65 | 63 | 13 | 5 |
| | 14 | 37 | 37 | 7 | 4 |
| | 24 | 23 | 14 | 9 | 2 |
| Gemischt | 6 | 24 | 15 | 1 | 1 |
| | 7 | 41 | 30 | 1 | 1 |
| | 8 | 30 | 23 | 1 | 1 |
| | 14 | 4 | 6 | 0 | 0 |
| | 24 | 5 | 2 | 0 | 0 |

Takt 6 beendet den ersten Namen, 7 das Leerzeichen danach, 8 das Wort
`ist`, 14 die Definition und 24 den Vorspann der Frage vor dem zweiten
Namen. Acht der neun späten Treffer bei Takt 24 stammen aus demselben
Start 16772 und derselben Zelle. Die geringe Zahl schließt eine verteilte
Repräsentation nicht aus. Die [eigentliche Tokenentscheidung](dialog-words-rhythm.md)
verlangt zusätzlich den Vergleich mit der Frage.

## Was bereits die Eingangssignale ermöglichen

Die sechs Eingabezellen aller 40 Graphen reproduzierten nach sechs
Takten die entsprechenden [isolierten Pulse](dialog-words-order-spacing.md)
exakt als f32. Bei allen 240 Zellen änderte sich der Wert mit der
Reizposition streng monoton. Bei 176 von 240 Paaren der späten Folge
und 216 der gemischten Folge verlief die Änderung für beide Silben in
dieselbe Richtung. In diesen Fällen kann die Summe zweier mit positiven
Konstanten gewichteter Endwerte die Klassen über alle Zeitlagen hinweg
nicht trennen. Die [Lean-Bedingung für eine Folgezelle](https://github.com/SirGator/NERVA_Math/blob/3f382d6/src/NERVA/Dynamics/OrderCell.lean)
bezieht sich auf diesen klar begrenzten Fall.

Für jedes der 480 Paare gab es mindestens eine interne Zelle mit beiden
positiven Direktgewichten. Als hypothetische feste Summe mit frei
wählbarer Schwelle trennte mindestens eine solche Kombination genau bei
den 64 bzw. 24 Paaren mit gegensinnigen Verläufen. Mit frei gewählten
Vorzeichen für beide Eingänge gelang die mathematische Trennung für alle.
Der kleinste garantierte Abstand zur jeweiligen Schwelle betrug nur
0,000571. Das ist eine Konstruktion außerhalb der laufenden Messung.
Die Gewichte im Netz blieben unverändert.

Der reale Strom hängt auch von der Weiterleitung und von synaptischen
Zuständen ab. Die Zelle hat bereits eine Vorgeschichte. Von den 16
Transfers bei Takt 7 in der späten Folge betrafen vier gleichgerichtete
Verläufe. Zehn der 16 ausgewählten Zellen hatten nur für eine der beiden
Silben ein positives direktes Grundgewicht. Damit lässt sich die gemessene
Selektivität dieser Zellen durch die feste Summe allein nicht erklären.

## Kurzfristiges Schreiben

Wir wiederholen die kompletten Abläufe aus dem Ruhezustand mit
`--probe-write-scale 0`. Bei Takt 7 ändern sich im spät trainierten
Arm in 3 216 von 5 760 Teilfolgen interne Aktivitäten. Bei Takt 24 sind
es 11 520 von 11 520. Die größte absolute Zelländerung pro Teilfolge
hat dann einen Median von 0,00350. Alle Übertragungen mit der ursprünglich
festgelegten Grenze bleiben erhalten, keine kommt hinzu. Mit erneuter
Auswahl und Grenzbestimmung auf bekannten Wörtern bleibt ebenfalls die
Anzahl gleich. Diese Beobachtung betrifft das akute Ausschalten am
fertigen Graphen. Ein Einfluss der Schreibvorgänge beim Lernen bleibt
möglich.

## Reproduktion

Die [Messung](tools/dialog_word_population.py) prüft 160 Aufzeichnungen
mit je 1 008 Teilfolgen. 92,31 s summierte Laufzeit der Prozesse, 78,51
CPU-Sekunden und maximal 114 984 KiB RSS je Prozess. Keine zusätzlichen
Gewichtsänderungen. Die vier Archive enthalten die sechs Eingabezellen,
alle 32 internen Zellen, deren IDs und die direkten Gewichte für die
sechs betrachteten Ports. Ihre Reihenfolge folgt deterministisch aus
dem jeweiligen Reizplan.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_population.py dialog-words
~~~

Zum Neumessen `suffix-check.json.gz` und `order-spacing.json.gz` in ein
frisches Verzeichnis kopieren, dieses anstelle von `dialog-words`
übergeben und `--root PFAD_ZU_SUFFIX_CHECK --binary PFAD_ZU_NEURAL_DIALOG`
ergänzen. Der [CPU-Befehl](../neural-dialog.md) erfasst die Zustände
nach der Weiterleitung. Den Zelltest verwendet keine Trainings- oder
Generierungsfunktion.
