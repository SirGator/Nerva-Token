# H107 · Warum driften die H104-Ausgänge bei Stille auseinander?

**Der gelernte gemeinsame Zellbias erzeugt die Ruheaktivität. Die unterschiedlichen Gewichte der acht letzten Verbindungen erklären den größten Teil der Unterschiede zwischen den Kontextausgängen.** Nur diese acht Gewichte in jeder trainierten Kopie auf ihren eigenen Mittelwert zu setzen, genügt bei beiden Startstärken für 192 von 192 richtige Reizantworten. Die mittlere negative Log-Wahrscheinlichkeit (NLL) sinkt dabei um weniger als 0,0005 Nats.

[H104](h104-token.md) · [Testcode](../../examples/neural_formation/rest.rs) · [Einzelmessungen](h107-rest.tsv)

## Versuchsaufbau

Diese explorative Diagnose entstand nach Sichtung der Ergebnisse von H104. Sie wiederholt den Arm Paired mit drei Ausgangsgraphen, je acht Zuordnungen und den beiden Startgewichten 0,1 und 0,4 für die acht neu gebildeten Kontakte. Jedes Modell erhielt 64 Updates mit je acht überwachten Zielen. Die Eingriffe erfolgen erst danach an separaten Kopien. Die unveränderte Kopie reproduziert die 16 direkten Ausgangswerte der regulären Fast-Ausführung bitgenau für die Stille, alle acht Reize und alle acht Kontexttokens. Auch Treffer, Ruhe-Spannweite, mittlere Reizantwort und NLL stimmen je Zeile mit den archivierten H104-Werten überein.

Jede Prüfung beginnt bei null mit leeren Spuren und dauert vier Ticks. Als Ruhe-Spannweite messen wir das Maximum minus Minimum der acht Kontextausgänge ohne Eingabe. Ein Treffer verlangt den strikt größten Wert unter allen 16 Ausgängen. Die 192 Prüfungen je Gewicht und Eingriff teilen sich drei Ausgangsgraphen und sind statistisch abhängig. Alle 192 ursprünglichen Kontextantworten bleiben in jeder Bedingung korrekt.

## Eingriffe in die trainierten Kopien

Die Spalten 0,1 und 0,4 beziehen sich auf das Startgewicht der neuen Kontakte. Spannweiten und NLL sind Mittel über die jeweils 24 Modelle.

| Änderung zur Auswertung | Treffer 0,1 | Treffer 0,4 | Spanne 0,1 | Spanne 0,4 | NLL 0,1 | NLL 0,4 |
|---|---:|---:|---:|---:|---:|---:|
| Unverändert | 61 | 116 | 0,011510 | 0,013749 | 2,522081 | 2,442215 |
| Bias auf null | 192 | 192 | 0 | 0 | 2,746826 | 2,698743 |
| Eigengedächtnis auf null | 95 | 183 | 0,006261 | 0,007602 | 2,617438 | 2,546395 |
| Eigengedächtnis auf Startwert 0,3 | 65 | 121 | 0,011272 | 0,013452 | 2,526150 | 2,446865 |
| Gewichte auf Stand direkt nach Bildung | 25 | 89 | 0,011619 | 0,013947 | 2,570152 | 2,501134 |
| Nur Bias gelernt, Rest auf Stand nach Bildung | 26 | 89 | 0,011376 | 0,013640 | 2,573751 | 2,505378 |
| Nur letzte acht Gewichte gemittelt | 192 | 192 | 0,000099 | 0,000289 | 2,521780 | 2,441752 |
| Nur übrige Gewichte je Gruppe gemittelt | 70 | 111 | 0,011515 | 0,013758 | 2,522074 | 2,442198 |
| Alle Gewichte je Gruppe gemittelt | 192 | 192 | 0 | 0 | 2,521776 | 2,441740 |

Die vier Gruppen umfassen je acht Verbindungen. Sie führen vom Reiz zur Quelle, vom Kontext zum Empfänger, von der Quelle zum Empfänger und vom Empfänger zum Kontextausgang. Die letzte Gruppe bildet den einzigen Eingang der acht Kontextausgänge. Die acht anderen Ausgänge haben keine eingehenden Kanten.

## Erklärung und Grenze

Ohne Eingabe gilt für jede Zelle im ersten Tick aus Ruhe $h_1 = \tanh(b)$. Der gemeinsame Bias $b$ steigt im Mittel von null auf 0,11344 bzw. 0,12094. Ab dem zweiten Tick empfangen die Kontextausgänge dadurch ein Signal, das mit dem jeweiligen letzten Gewicht skaliert. Bei $b=0$ bleibt aus dem Nullzustand ohne Reiz jede Zelle bei null. Das erklärt den vollständigen Wegfall des Ruhesignals bei diesem Eingriff. Bereits mit dem gelernten Bias allein und den ursprünglichen Gewichten entstehen fast die gesamten Unterschiede bei Stille.

Das Mitteln der letzten acht Gewichte verringert die mittlere Ruhe-Spannweite um rund 99 bzw. 98 Prozent. Dabei bleibt die mittlere Änderung am Sollausgang durch den Reiz fast gleich (0,003285 auf 0,003286 bzw. 0,009150 auf 0,009152). Die NLL verbessert sich in allen 48 Modellen leicht. Der Ranggewinn ist wesentlich größer als die Änderung der vorhergesagten Wahrscheinlichkeit. Ein Abschalten des Bias verschlechtert die NLL in allen 48 Modellen.

Die Symmetrie dieser acht gleich häufig angesprochenen Pfade ist im Versuchsaufbau vorgegeben. Ob eine solche Angleichung bei ungleichen Frequenzen, konkurrierenden Pfaden oder längerem Kontext nützt, bleibt offen. Der Test verändert weder die Lernregel noch die native Ausgabe.

## Reproduktion

```bash
out=$(mktemp)
H107_REST_TSV="$out" cargo test --locked --release --example neural_formation h107_resting_response
cmp "$out" docs/benchmarks/h107-rest.tsv
```
