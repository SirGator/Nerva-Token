# H102 · Können neue Relais fehlende Signalwege schließen?

Wir prüfen drei Dinge getrennt. Erzeugt die vorhandene Wachstumsregel
neue Erreichbarkeit zwischen den bisherigen Neuronen? Lassen sich
angelegte, zunächst unwirksame Wege trainieren? Bleibt eine bereits
gelernte Zuordnung beim Lernen einer zweiten Gruppe erhalten?

## Kleine, kontrollierte Netze

Der direkte Fast-Pfad verwendet acht Eingaben, acht Ausgaben und drei
weitere Gruppen mit je acht erregenden Zellen. Eingabe $i$ treibt nur
ihr eigenes Zwischenneuron $R_i$ mit Gewicht aus [0,30, 0,45).
Die Zellen $S_i$ erhalten keine Kanten. Für jedes $i$ führt eine der
beiden Zellen $R_i$, $S_i$ zu allen acht Ausgaben, die andere zu acht
Senken ohne ausgehende Kanten. Die beiden Zielgruppen werden vertauscht,
ohne Zellzahl, Grade oder die Zahl von 136 Kanten zu ändern.
Die beiden parallelen Gewichtstabellen starten je Spalte und Zeile
betragsgleich aus [0,001, 0,003), außer in der Nullbedingung.
Alle ursprünglichen Kanten sind aktiv geschaltet und trainierbar.

| Aufbau | Wer erreicht die Ausgaben strukturell? |
|---|---|
| Cut | Nur die ungetriebenen Quellen, keine Eingabe |
| Mixed | Die vier Eingaben aus Gruppe A über ihre Zwischenneuronen und die vier ungetriebenen Quellen der Gruppe B |
| Dormant | Alle Eingaben, beide Gewichtstabellen anfangs null |
| Weak | Alle Eingaben über schwache Kanten |

Die Zielzuordnung ist $i \mapsto (i+k) \bmod 8$ für alle acht Verschiebungen
$k$. A enthält die Eingaben 0–3 oder 4–7, B die jeweils übrigen. In Mixed
wechselt die Verdrahtung mit A. Jeder der drei Seeds 13501–13503 liefert
für alle 16 Kombinationen dieselben Anfangsgewichte. Keine Kante wird
anhand des richtigen Ausgabetokens ausgewählt.

## Lernen und Stabilität

Jede Folge umfasst genau ein Eingabetoken und die Vorhersage des
zugehörigen Ausgabetokens nach vier Ticks. Sie startet aus Ruhe mit
leerer Spur. Wir verwenden `NeuralTokenModel::from_network`, die Fast-Regel
aus H101, Eingabeamplitude 0,9, Temperatur 0,125 und Lernrate 0,001.
Alle Varianten trainieren Graphgewichte und gemeinsame Zellparameter.

1. Wir trainieren 64 Updates mit allen vier Zuordnungen von A.
2. Es folgen 64 Updates nur mit den vier Zuordnungen von B.
3. In der Konsolidierung trainieren wir beide Gruppen zusammen für
   weitere 32 Updates bei halber Lernrate und fester Struktur.

Fixed erhält keine neuen Zellen. Relay erhält in beiden ersten
Abschnitten höchstens vier neue Relais je Abschnitt. Für
`GradientGrowth` gilt eine Abstiegsgrenze von null, jeder Neubau
ergänzt zwei Kanten mit Startgewicht 0,02. Es gibt keine Löschungen,
keine zusätzliche Oja-Regel und keine individuellen Zellbiaswerte.
Die Zahl der Trainingsziele ist gleich, der Rechenaufwand bei Wachstum
kann steigen.

## Messung und Kriterien

Vor Beginn und nach jedem Abschnitt messen wir für alle acht Inputs
die strikte Top-1-Antwort über alle Ausgaben, die NLL und den Abstand
des richtigen Logits zum besten anderen Logit. Bei Gleichstand gibt es
keinen Treffer. Wir zählen auch, welche der nach A korrekten Antworten
nach B und nach der Konsolidierung erhalten bleiben. Das sind bekannte
Zuordnungen. Der Versuch prüft Lernen und Erhalt auf denselben Aufgaben.

Primär zählt nach **B ohne Wiederholung von A** die Zahl der Läufe mit
acht gleichzeitig richtigen Antworten. Ein Vorteil durch Wachstum
erfordert in Weak oder Dormant mindestens zwei zusätzliche vollständige
Läufe von 16 je Seed in der jeweiligen Bedingung. Bei Deckeneffekten
berichten wir zusätzlich die NLL. Für die Funktionskontrolle setzen wir
nachträglich nur die neuen Kantengewichte auf null, bei unveränderten
übrigen Gewichten und Zellparametern.

Zusätzlich prüfen wir nach jeder Geburt, ob sich die strukturelle
Erreichbarkeit unter den 40 ursprünglichen Zellen ändert. Eine einzelne
neu erreichbare Kombination würde die Vermutung der unveränderten
Erreichbarkeit widerlegen. Wir unterscheiden dabei angelegte Kanten
einschließlich Gewicht null von Wegen mit durchgehend positivem Gewicht.
