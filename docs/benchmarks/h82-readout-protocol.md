# H82 · Wie viel des Einbruchs lässt sich durch die Auslese beheben?

Nach der [Störung der Eingabezeiten](h82-spacing-protocol.md) fällt die
Leistung in allen fünf Verfahren deutlich ab. Das kann sowohl geänderte
Gedächtnisspuren als auch einen auf regelmäßige Abläufe eingestellten
Lesekopf betreffen. Dieser explorative Vergleich ändert nur den Kopf.

Die Kalibrierung, Graphen und Testfälle bleiben wie bei der Abstandsprobe.
Für einen zweiten Ridge-Kopf verwenden wir wieder genau 2.592
Trainingsantworten. Die Beispiele ohne Ablenkung und mit 16 Schlüsseln
bleiben unverändert. Bei der Hälfte der 64er-Trainingsbeispiele variieren
wir die Zeitabstände nach derselben 3/5-Regel mit eigenen Zeitfolgen.
Für Belegungsindex $i$ und erste Schlüsselposition $k$ wählen wir die
Variation bei geradem $\lfloor i/4\rfloor+k$, mit Seed $11300+4i+k$.
Das ergibt je Belegung eine variierte gemischte und eine variierte
periodische Folge. Beide Köpfe sehen dieselben Symbole und Zielantworten.

Bei jeder Testabfrage lesen wir **beide** Köpfe aus demselben
Aktivitätsvektor. Der ursprüngliche Kopf muss die [archivierte
Messung](h82-spacing.tsv) reproduzieren. Wir zählen Gewinne und Verluste
vollständiger Fälle je Eingabezeit, Korrekturen und die weiterhin
richtige zweite Zuordnung. Der Anteil der zurückgewonnenen Treffer zeigt,
welche Information der andere Kopf noch nutzen konnte. Aus weiterhin
falschen Antworten folgt kein Beweis für irreversiblen Informationsverlust.
Die Graphgewichte und die Schreibregel bleiben in dieser Diagnose fest.
