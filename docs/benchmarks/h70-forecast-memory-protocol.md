# H70-N · Was geschieht mit der Erwartung während der Ablenkung?

Diese Zusatzfrage entstand nach der [ersten Messung](h70-prediction.tsv).
Alle zehn Graphen erfüllten das Kriterium sofort und nach Wiederholung
derselben sechs Tokens. Bei 64 Schlüsseln als Ablenkung bestand keiner.
Die zusätzliche Analyse ist explorativ. Sie ändert keine Entscheidung
des [Versuchsplans](h70-prediction-protocol.md).

Wir verwenden beide Positionen und alle Bedingungen außer dem
Wiederholungsblock. Alle Graphen verarbeiten dieselben Eingaben wie
zuvor. Es gilt durchgehend die passive Messung mit reiner Depression.
Nach den drei Paaren speichern wir nur für diesen Eingriff die
Vorhersagekoeffizienten $b_0$. Wir vergleichen drei Verläufe.

| Variante | Behandlung der Koeffizienten |
|---|---|
| Unverändert | $b_0$ lernt während der Ablenkung weiter |
| Restore | Direkt nach der Ablenkung werden die Koeffizienten durch $b_0$ ersetzt |
| Reset | Direkt vor der Ablenkung setzen wir die Koeffizienten auf null und lassen sie weiterlernen |

Alle drei Varianten verarbeiten dann den letzten Schlüssel und den
letzten Wert regulär. Die Zustände der Neuronen, die synaptischen
Spuren und die Depression bleiben vom Eingriff unberührt. Für jede
Präsentation müssen die tatsächlich erreichten Zielaktivitäten und
die Gewichte des Fehlers beim Wert in allen Varianten übereinstimmen.
Es gelten dieselben drei Messgrößen wie in der Hauptdiagnose.

Zusätzlich verfolgen wir, wie viel vom Unterschied zwischen einer
gelernten und einer leeren Vorhersage erhalten bleibt. Beide erhalten
dieselben Eingangsaktivitäten und Zielwerte. Die Zeilen Retention
vergleichen pro Präsentation die quadrierte euklidische Distanz
der beiden Koeffizientenvektoren vor und nach den Fülltokens, noch
vor dem letzten Schlüssel. Rechts steht die Ausgangsdistanz
$\|b_0\|^2$. Links steht bei regulärem Lernen die Enddistanz,
beim Wiederherstellen beider Ausgangszustände die Ausgangsdistanz
und beim Zurücksetzen beider auf null die Distanz null. Berichtet
wird der Quotient der Summen. Diese Größe erfasst einen Einfluss
des Ausgangszustands. Sie misst keine gespeicherten Bits.

Falls die Wiederherstellung den Abstand zwischen Korrektur und
Bestätigung wieder vergrößert, zeigt das einen Beitrag der
Koeffizientenänderungen zum Verlust des Signals. Für einen Nutzen
im Betrieb müsste das Netz selbst entscheiden, wann es die Vorhersage
anpasst. Die Eingriffe sind ausschließlich Diagnosewerkzeuge.
