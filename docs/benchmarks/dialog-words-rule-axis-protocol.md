# Deutsche Korrekturen anhand eines Wortes vergleichen

Vor dem Versuch auf den drei bekannten Entwicklungsstarts 16530 bis 16532. Die vier Anweisungen zu jeder Buchstabenfolge werden gemeinsam geübt. Die Versuche mit `fast-four` ergaben einmal alle Gruppen und zweimal keine. Die Frage ist, ob der direkte Vergleich zweier sonst identischer Äußerungen die Abhängigkeit von beiden Wörtern fördert. Den Anstoß geben [Birnbaum und Kollegen](https://pubmed.ncbi.nlm.nih.gov/23138567/) zur Unterscheidung beim Kategorienlernen. Die Aufgabe und die künstliche Fehlerfunktion unterscheiden sich von der dort untersuchten Lernaufgabe.

## Gleiche Inhalte, verschiedene Paarung

* `verb` vergleicht „Gib“ mit „Lass“ bei gleichem Ordnungswort.
* `rank` vergleicht „ersten“ mit „zweiten“ bei gleichem Verb.
* `both` wechselt die Vergleichsachse nach jeder Aktualisierung.

Jede der vier Fassungen einer Folge erhält an denselben Stellen Anweisungen. Eine Paarung ändert an **jeder** dieser Stellen genau dieselbe Achse. Die Menge der vollständigen Dialoge ist in jedem einzelnen Batch bei allen sechs Verfahren gleich. Die Reihenfolge im Batch kann Gleitkommaeffekte verursachen. Deshalb gibt es zu jeder Paarung einen eigenen gewöhnlichen Trainingslauf `plain`.

Jeder Lauf verwendet `fast` mit vier Rückkontakten je Eingang, zwei Takten pro Zeichen oder Wortteil und einem zusätzlichen Takt vor der Antwort. Je 24 Fragen pro Aktualisierung, 1.080 Batches mit Einzelfragen und je 360 mit zwei, drei und sechs Fragen pro Verlauf, gemischt. Der normale Verlust bleibt für alle 103.680 Antwortpositionen aktiv. `contrast` ergänzt eine paarweise Bewertung des ersten Buchstabens mit Gewicht, Skala und Länge jeweils eins. Bei verschiedenen Zielbuchstaben kommen pro Durchgang insgesamt 19.440 Gewichtseinheiten hinzu. Gleiche Buchstaben erhalten keinen Zusatzterm. Der Prüfer zählt die Gewichte je Berichtsintervall neu. Gemischter Zielfunktionswert und mittlerer Sprachverlust sind damit nicht direkt vergleichbar.

[Die Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/ae11ba1/src/NERVA/Dynamics/DialogueContrast.lean) trennt den Einfluss der Paarung und zeigt die Grenzen des Zusatzterms.

## Auswertung

Wie im [unabhängigen Hauptversuch](dialog-words-rule-trial-protocol.md) werden 72 Gruppen je Start über alle 48 Korrekturverläufe und 144 Gruppen von je vier achtteiligen Antworten beurteilt. Dazu zwölf unbekannte Einzelpaare unter allen vier Anweisungen. Zuerst werden die Unterschiede zu den jeweils gleich angeordneten Kontrollen betrachtet. Ein Vorteil soll sich bei mindestens zwei der drei Starts in beiden Dialogmaßen zeigen, ohne die Summe richtiger Einzelgruppen zu verkleinern. Die Studie ist explorativ. Ein Befund braucht neue Starts, bevor er als zuverlässig gelten kann.

[Versuch und Prüfer](tools/dialog_word_rule_axis.py)
