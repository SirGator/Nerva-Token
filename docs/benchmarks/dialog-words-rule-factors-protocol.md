# Welche Unterschiede hängen am Netz und welche am Übungsplan?

Vor dem Kreuzen der beiden [bereits beobachteten Serien](dialog-words-rule-replay.md). Eine [Längsschnittstudie im visuellen Kortex](https://pubmed.ncbi.nlm.nih.gov/8815923/) unterscheidet frühe räumliche Muster von ihrer späteren Ausprägung. Für NERVA übernehmen wir daraus die Frage, was bei veränderter Lernerfahrung von frühen Unterschieden übrig bleibt. Hier wird die Entwicklung eines künstlichen Sprachgraphen untersucht. Die Sprachaufgabe und die folgende Zerlegung sind eigene Modellversuche.

## Gekreuztes Experiment

Die erste Serie hatte beim zusätzlichen Verbvergleich 530 Korrekturgruppen mehr, die zweite 121. Bisher sind dabei zwei Faktoren gleichzeitig gewechselt.

* Der **Netzwert** bestimmt die anfängliche Verschaltung und Gewichte sowie unter anderem die Stichprobe für die spätere Synapsenbildung.
* Der **Erfahrungswert** bestimmt Übungs- und Prüfpaare, Reihenfolge, Dauer und Korrekturen der Gespräche. Er bestimmt damit auch die Schwierigkeiten der zurückgelegten Testfälle.

Wir paaren 16988 mit 17008, 16989 mit 17009 und entsprechend weiter bis 17007 mit 17027. Für jeden der 20 Blöcke kennen wir zwei diagonale Ergebnisse. Wir trainieren die zwei fehlenden Kombinationen jeweils ohne und mit Verbvergleich. Das ergibt 80 neue Graphen. Das Programm ändert in der Lernanweisung allein den Netzwert. `--ordered` hält die vorgegebene Reihenfolge ein. Alle Aufträge, Vergleichsgruppen, Zeitpläne, Zuordnungen der Neuronen zu Tokens, Tests und die ausführbare Datei werden gegen die bereits vorhandenen Messungen geprüft.

## Auswertung

Primär betrachten wir den Gewinn durch den Verbvergleich in vollständig richtigen Korrekturgruppen von 72 möglichen pro Graph. Im ersten Block heißt A der Gewinn mit Netz und Erfahrung 16988, D der Gewinn mit beiden Werten 17008. B verbindet Netz 16988 mit Erfahrung 17008, C umgekehrt. Pro Block berechnen wir drei Kontraste.

~~~text
G = (A + B − C − D) / 2
E = (A − B + C − D) / 2
I = (A − B − C + D) / 2
~~~

G und E teilen die bekannte Differenz A − D in einen Beitrag des Netzwerts und einen des Erfahrungswerts auf. I misst, ob die Wirkung eines Wechsels vom anderen Wert abhängt. Die Zuordnung bezieht sich nur auf diese Kombinationen. Von den Werten auf bestimmte Regionen oder einzelne Lernregeln zu schließen, wäre verfrüht.

Vorab prüfen wir, ob sich die größere Wirkung bei der bekannten Differenz verlässlich einem der beiden Faktoren zuordnen lässt. Wir summieren G − E über die 20 Blöcke und ziehen dafür 20.000 Mal je 20 ganze Blöcke mit Zurücklegen. Bei vollständig positivem mittlerem 95-%-Bereich sprechen die Daten für einen größeren Beitrag des Netzwerts, bei vollständig negativem für den Erfahrungswert. Sonst bleibt diese Zuordnung offen. Die ursprünglichen Summen waren bereits bekannt. Die beiden historischen Serien sind keine unabhängige Bestätigung dieser nachträglichen Fragestellung.

Zusätzlich berichten wir die Summen der Beträge und wie oft |I| mindestens 24 Gruppen erreicht. Das macht gegenläufige Effekte sichtbar. Wir zeigen die Zerlegung auch für die Rohleistung ohne und mit Vergleich sowie die Einzel- und Achtergruppen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_factors.py work/rule-factors.json.gz \
    --train work/rule-factors --binary target/release/examples/neural_dialog --jobs 3
~~~

[Auswertung](tools/dialog_word_rule_factors.py) · [Kontrollen](tools/test_dialog_word_rule_factors.py)
