# H85 · Kombination und Häufigkeit

Explorative Anschlussmessung nach der [Hauptmessung](h85.tsv).
Fast und End erreichen bei 64 Zwischentokens jeweils 100 % richtige
Fortsetzungen. Zwei Besonderheiten könnten das begünstigen. Alle sechs
Kombinationen kommen im Training vor. Außerdem enthält jeder lange
Zwischentext die gleichen acht Sätze genau zweimal.

Wir verändern diese Faktoren einzeln und zusammen. Modell, Initialisierung,
Schreibregel, Wortschatz, Trainingslängen, Trainingstexte und
[Ausgaberegel](h85-protocol.md) bleiben ansonsten gleich.

- **Balanced** übernimmt die 24 Testgeschichten mit 64 Zwischentokens.
- **Drawn** zieht für jede der 24 Geschichten 16 Sätze mit Zurücklegen
  aus denselben acht Sätzen. Für beide Varianten werden im Training
  ausschließlich die bisherigen Geschichten verwendet. Die neuen
  Testgeschichten sind innerhalb jedes Sechserblocks dieselben.
- **Full** verwendet das bisherige Training. Mit Balanced müssen die
  Ausgaben je Fall exakt mit der Hauptmessung übereinstimmen.
- **Holdout** lässt eine der sechs Kombinationen auf allen Trainingslängen
  vollständig weg. Ein neuer Kopf lernt die übrigen fünf Kombinationen.
  Er erzeugt nur die Fortsetzungen der ausgelassenen Kombination. Wir
  wiederholen das für alle sechs Kombinationen. Jedes einzelne Tier und
  jede Jahreszeit ist dem jeweiligen Kopf aus dem Training bekannt.

Wir berichten die Leistungswerte je Bedingung, die Streuung der
vollständigen Treffer über Netze und die Ergebnisse je ausgelassener
Kombination. Die Tests mit Holdout vergleichen verschiedene Auslesen
und dienen deshalb ausschließlich der Transfermessung. Das Weglassen
ändert auch die Häufigkeit der Wörter im Training. Dieser Versuch kann
einen Einfluss dieser Häufigkeiten auf den Transfer nicht ausschließen.
Er ändert die vorab festgelegte Entscheidung zur Hauptmessung nicht.

## Ergänzung nach dem ersten Transfertest

Beim Ausschluss eines Paars sinkt die Quote für vollständige Fortsetzungen
von Fast mit regelmäßigem Zwischentext auf 19,72 %. Durch den Ausschluss
wird zugleich das geprüfte Tier seltener und die geprüfte Jahreszeit
unterrepräsentiert. Wir prüfen deshalb zusätzlich **Reweighted**.

Für jede Geschichte und Länge verwenden wir dieselben fünf zulässigen
Kombinationen wie bei Holdout. Wir gewichten jede ihrer Trainingszeilen
einschließlich der Normierung nach der folgenden Tabelle. Die Auslassung
steht beispielhaft links oben.

| Gewicht | geprüftes Tier | anderes Tier A | anderes Tier B |
|---|---:|---:|---:|
| geprüfte Jahreszeit | 0 | 3 | 3 |
| andere Jahreszeit | 4 | 1 | 1 |

Damit hat jedes Tier Gewicht 4 und jede Jahreszeit Gewicht 6. Die
Gewichtung wird über identische Kopien der Trainingszeilen realisiert.
Die Ridge-Strafe skaliert wie bisher mit der Zeilenzahl. Die ausgelassene
Kombination bleibt ausgeschlossen. Die beiden Merkmale bleiben statistisch
abhängig. Dieser Test prüft, ob der Ausgleich der einzelnen Häufigkeiten
für den Transfer ausreicht. Auswertung und Testfälle bleiben gleich.
