# H108 · Welche Verbindung sollte wachsen?

Im [ersten Versuch](h108.md) brachte die Kombination aus Oja und
Kontaktbildung auf Buchtext die geringste mittlere Validierungs-NLL.
Die Zahl gültiger Paare bei freien Geschichten sank. Eine größere Zahl
ausgehender Kontakte kann beide Effekte mitverursachen.

Wir übernehmen die bisherigen Parameter, Daten und Zeitpunkte
[aus dem Versuchsplan](h108-protocol.md). Fünf neue Startwerte
14201 bis 14205 laufen auf beiden Korpora. Wir deaktivieren Relais
und Pruning und verwenden in allen Bedingungen das gleiche lokale
Oja-Lernen. Die feste Kontrollbedingung behält 16.000 Kontakte. In
jeder Wachstumsbedingung sollen 384 neue innere Kontakte zur Ausgabe
hinzukommen. Für alle werden je Fenster dieselben 32 möglichen Quellen
je Ziel vor dem Ausschluss vorhandener Kanten gezogen. Die tatsächliche
Liste fehlender Kontakte kann sich nach der ersten Änderung unterscheiden.

| Arm | Empfänger | Quelle |
|---|---|---|
| oja | keine Änderung | keine Änderung |
| random | zufällig | zufällig |
| random-source | höchste lokale Kovarianz | zufällig |
| random-target | zufällig unter den qualifizierten Zielen | höchste lokale Kovarianz |
| formation | höchste lokale Kovarianz | höchste lokale Kovarianz |
| within | höchste Kovarianz innerhalb der Folgen | höchste Kovarianz innerhalb der Folgen |

Für die lokale Evidenz zählt der Betrag der vorherigen Quellaktivität
und der aktuellen Zielaktivität. Bei **within** werden die Mittelwerte
je Trainingsfolge berechnet, die zentrierten Produkte anschließend über
alle vier Folgen summiert und durch die Gesamtzahl der Übergänge geteilt.
Damit entfallen [Beiträge verschiedener Folgenmittelwerte](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Development/ActivityFormation.lean).

Primär prüfen wir je Korpus, ob **formation** gegenüber **random** bei
gleichem Wachstum und gleicher Zahl von Kantenbesuchen nach 90.112
Trainingszielen mindestens 0,010 Nats mittlere Validierungs-NLL einspart
und mindestens vier der fünf Starts verbessert. Auf Geschichten darf die
Gesamtzahl vollständig gültiger freier Paare dabei nicht sinken.
Abweichungen vom Wachstumssoll würden eine Interpretation bei gleichem
Budget ausschließen. Die vier übrigen Bedingungen, die Zwischenstände,
die Zahl verschiedener betroffener Ausgabeneuronen und die größte
Kontaktzahl je Ausgabeneuron dienen der Diagnose. Ein Vorteil in dieser
Messung erfordert noch eine Bestätigung auf neuen Passagen.
