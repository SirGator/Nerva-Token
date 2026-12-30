# Erhalt und Wiedererlernen bei NERVA Token

[Ergebnisse der 24 Starts](../recovery-confirmation.md) ·
[Daten und Reproduktion](confirmation/README.md)

**Welche Information muss das Netz für eine richtige Antwort verwendet
haben?** Zwei Antworten auf dieselbe Anzeige helfen beim Prüfen. In
`FGM|FBN?FG` wird die Kategorie von FG gesucht, in `FGM|FBN?FB` die
von FB. Nur der letzte Buchstabe der Frage ändert sich. In der einen
Lernwelt müssen die Antworten `1.` und `2.` lauten. In der anderen
Lernwelt genau umgekehrt. Den Wechsel kann eine reine Vorliebe für
eine der Ziffern nicht erklären.

Das Beispiel gehört zur [Zusatzprüfung einzelner Buchstaben](spelling.md).
Sie macht eine Grenze der früheren Aufgabe sichtbar. Sind die ersten
Buchstaben aller Namen verschieden, reicht schon der Vergleich dieser
Stelle, um alle direkten Fragen auf neuen Namen zu beantworten.

## Die Versuche nach Fragestellung

| Frage | Wo die Messung erklärt wird |
|---|---|
| Welche früher richtigen Antworten bleiben bei einer anderen Übungsreihenfolge erhalten? | [Vorhandene Kategorienversuche](../recovery-reference.md) |
| Kann der Graph Fakten und eine veränderliche Zuordnung am selben Material lernen? | [Ersterwerb](../recovery-acquisition.md) und [Weiterlernen](../recovery-interference.md) |
| Kommt eine Antwort bei geändertem Hinweis oder über einen Verweis zurück? | [Abruf und Rekonstruktion](../recovery-retrieval.md) |
| Was geschieht beim Unterbrechen von Verbindungen und beim Verändern der Dynamik? | [Störung und Messung der inneren Aktivität](../recovery-probes.md) |
| Unterscheiden sich die Ziffernwerte der beiden Lernwelten auch nach Verlust der korrekten Ausgabe? | [Messung unmittelbar vor der ersten Entscheidung](output.md) |
| Spart frühere Übung auch beim Lernen an anderen Namen Zeit? | [Zeit bis zum bestätigten Wiedererlernen](../recovery-speed.md) |
| Welche Antwort ändert sich wann und auf welchem Signalweg? | [Einzelfall mit eingefrorenen Modellständen](../recovery-case.md) |
| Gelingt die Regel auch bei anderer Schreibweise der Namen? | [Gemischte Namen](mixed-names.md) und [einzelne Buchstaben](spelling.md) |
| Ändert sich der Befund bei Zuweisungen und nachgestelltem Fragemarker? | [Entwicklung der Variablenform](../recovery-variables.md) |

## Was die Untersuchungseinheit ist

Ein Start umfasst die Initialisierung, die beiden Welten und alle
Lernzweige mit derselben Herkunft. Alle Fälle werden nach ihrer ID
verglichen. Die Antwort gilt nur mit dem korrekten zweiten Zeichen
als richtig. Bei einer vollständigen Gruppe müssen acht Abfragen
in jeder der beiden Welten gelingen. Wiederholte Messungen am
selben Start erhöhen die Zahl unabhängiger Beobachtungen nicht.

1. **Erhalt** bezeichnet den Anteil früherer Treffer, die weiterhin
   richtig sind. Die bloße Differenz der Trefferquoten vermischt
   verlorene mit neu richtigen Fällen.
2. **Abruf ohne Training** prüft eingefrorene Kopien. Die Rückübertragung
   früherer Parameter liefert zusätzliche Information und wird von
   Änderungen am Hinweis oder an der Zeit getrennt.
3. **Wiedererlernen** verwendet neue Lernupdates. Ein Vorsprung kann
   auch durch bessere Ausgangsleistung oder Erfahrung mit dem Format
   entstehen. Daher gibt es eine frische Referenz, eine andere
   Vorübung, einen Zweig mit ausschließlich B und eine neue Zuordnung
   auf denselben Namen.

Die ersten Versuche und die technischen Proben sind Entwicklungsmaterial.
Die unabhängigen Vergleiche haben eigene Starts und feste Ziele.
Die [erste Grammatik](confirmation/README.md) und die
[Variablenform](assignments/README.md) haben getrennte Archive mit
Prüfsummen, Rohantworten und Wiederholungsbefehlen. Die
[unabhängige Gegenrechnung](../tools/recovery_raw_audit.py)
benötigt ausschließlich die Standardbibliothek von Python.

## Grenzen der Modelle

Diese Versuche verwenden den Zeichenpfad von
[neural_dialog](../../neural-dialog.md) mit 32 inneren Zellen.
Der [Vorversuch zu Hemisphären](../hemispheres/README.md) untersucht
separate untrainierte Graphen mit 240 inneren Zellen und gleichem
Budget über die dortigen Aufteilungen. Dort geht es zuerst um
erreichbare Signalwege. Aus einer strukturellen Verbindung allein
ergibt sich keine Aussage über den Erhalt einer gelernten Regel.

[Übergeordnetes Forschungsziel][goal] · [Hauptprotokoll][protocol] ·
[Vergleich zweier Zellquellen][cells] · [Grenzen für Gruppen][groups] ·
[Notwendige Unterscheidungen beim Bezugswechsel][letters]

[goal]: https://github.com/SirGator/NERVA/blob/5f3adc71fa04ccbeb41382b559caef0af9703c8c/docs/understanding-recovery-goal.md
[protocol]: https://github.com/SirGator/NERVA/blob/cb08b836446dbd4e7de68e78c8d5e5dec7aa6064/docs/research/retention-protocol.md
[cells]: https://github.com/SirGator/NERVA/blob/a6a5020705f357abb851032e4cc425f475f42769/docs/research/retention-cells-protocol.md
[groups]: https://github.com/SirGator/NERVA_Math/blob/9c04a537991e4584fc0a02a3fff8c26fde3d68d8/Token/Research/GroupRetention.lean
[letters]: https://github.com/SirGator/NERVA_Math/blob/a53fd799b8a1db9a393ebc675eabd2557ecfd7ca/docs/reference-switch.md
