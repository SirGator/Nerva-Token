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

## Nachtrag nach dem ersten Durchlauf

Die Formel oben und die verbale Beschreibung stimmen nur in der
Gesamtsumme überein. Die [erste Messung](h82-readout.tsv) folgt der
Formel. Da die Ablenkungsart von der Parität von $i+k$ abhängt, erhalten
pro Belegung zwei Folgen derselben Art andere Abstände. Insgesamt sind
es 54 gemischte und 54 periodische Folgen. Gewinne und Verluste in dieser
Datei beziehen sich auf den Kopfwechsel bei jeweils gleicher Testzeitfolge.

Wir prüfen zusätzlich die wörtliche Vorgabe. Bei geradem
$\lfloor i/4\rfloor+\lfloor k/2\rfloor$ ändern sich die Zeiten für
die Positionen 0 und 1 oder 2 und 3. Pro Belegung ist damit jede
Ablenkungsart und jede der beiden Korrekturvarianten genau einmal
betroffen. Alle übrigen Einstellungen bleiben identisch. Für beide
Verteilungen zählen wir zusätzlich nur die Fälle, die der alte Kopf
regulär löste und bei Zeitvariation verlor und die der jeweilige neue
Kopf bei Zeitvariation wieder löst. Der Nenner ist die Zahl dieser
Verluste des alten Kopfs. Der Abgleich ist explorativ.
