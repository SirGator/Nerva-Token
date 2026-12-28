# Lernen die Ausgabepfade aus den folgenden Eingabereizen?

Die [lokale Kontaktregel](https://github.com/SirGator/NERVA/blob/5b98c9a/src/development/local_pairing.rs)
hat in kleinen Schaltungen auf zwei zeitversetzte Antworten reagiert.
Im [Sensory-Versuch](https://github.com/SirGator/NERVA_Modell/blob/62fdb2a/research/token_ports/local.md)
änderte der zweite Reiz die Aktivität desselben Empfängers. Hier prüfen
wir eine andere Kopplung. Jedes Ausgabeneuron vergleicht seine Aktivität
mit der späteren Aktivität des zugehörigen Eingabeneurons. Diese feste
lokale Zuordnung zum selben Wort ist eine Lernhilfe im Versuchsaufbau.
Es gibt keine direkte Reizung der Ausgabeneuronen und keine
Rückpropagation. Bei freier Ausgabe entfällt die Kopplung.

## Aufgabe

Acht Sätze bestehen aus Tier im Plural, „können“, Verb im Infinitiv
und Punkt. Die Paare sind Hunde bellen, Katzen miauen, Pferde wiehern,
Schafe blöken, Kühe muhen, Wölfe heulen, Frösche quaken und Mäuse
piepsen. Jedes Symbol hat sein eigenes Eingabe- und Ausgabeneuron.
Auf den Anfang „Hunde können“ muss das Netz zuerst das richtige Verb
und nach Rückgabe seiner eigenen Wahl den Punkt erzeugen. Zusätzlich
prüfen wir ab dem Tier auch „können“ und messen alle drei Übergänge
unter richtiger Vorgabe. Ein strikter Sieger gegen alle 18 Tokens ist
erforderlich. Die Zuordnungen werden trainiert. Der Versuch misst
Erwerb und Nutzung in bekannten Sätzen, keine allgemeine Sprachfähigkeit.

Im Training wird jeder Übergang gleich behandelt. Die Aktivität x
einer möglichen Quelle geht der momentanen Antwort f am Ausgang um
einen physischen Schritt voraus. Erst nach den drei Schritten des
nächsten Tokens wird am zugehörigen Eingabeneuron z beobachtet.
Jede Synapse sieht x, f und z. Die Regel verarbeitet weder Wörter noch
Positionen oder die Liste der Sollverben. Die Statistiken sind lokal
zentriert und über alle 24 Übergänge eines Durchgangs zusammengefasst.
Kein Eingriff zwischen Tokens. Getrennte Sätze beginnen jeweils in Ruhe.

## Graph und Auswahl

Wir beginnen mit dem direkten Graphen aus 256 Zellen und 16 ausgehenden
Kontakten pro Zelle. Für die isolierte Entwicklungsprobe entfernen wir
alle Eingänge zu den Ausgabeneuronen. Alle übrigen Kontakte einschließlich
der Ausgaberückkopplung bleiben bestehen. Die 220 inneren Zellen sind
Kandidaten, pro Ausgabe werden höchstens 64 zufällig und unabhängig von
Aktivität und Wortbedeutung vorab ausgewählt. Die Quellpolarität bleibt
fest. Pro Durchgang kann je Empfänger ein neuer Kontakt bis zur Grenze
16 entstehen. Die lokale Regel mit Regularisierung 0,0001, Mindestwert
0,000001 und Betragsgrenze 0,5 passt auch die vorhandenen neuen Beträge
an. Es gibt keine externen trainierbaren Matrizen. Die üblichen schnellen
Spuren und Rückkopplungen bleiben beim Auswerten aktiv.

Entwicklungsstarts 15601 bis 15605. Wir variieren den gemeinsamen Faktor
der ursprünglichen Gewichte in {1, 2, 3}, die Lernrate in {0,003, 0,01,
0,03} und die Übung in {16, 64, 256} Durchgängen. Vorrang hat die Zahl
frei richtiger Fortsetzungen nach dem Modalverb, dann die Zahl richtiger
Verben, dann die Zahl vollständig richtiger Fortsetzungen ab dem Tier,
dann die kleinere mittlere Verb-NLL. Bei weiterem Gleichstand weniger
Durchgänge, kleinerer Faktor, kleinere Lernrate.

Die gewählte Variante prüfen wir auf 15606 bis 15625 und je zwei
Wörterbüchern. Im zweiten Wörterbuch ändern wir die Zuordnung aller
Verben zyklisch um drei. Der Graph lernt aus jeder Benennung unabhängig.
Dieses Wörterbuch ist absichtlich sprachlich unzutreffend. Ein Erfolg
erfordert für denselben Anfang beide jeweils vollständigen Antworten.
Zielwert mindestens 128 von 160, mindestens 40 mehr als bei zufälligen
Quellen gleicher Polarität und gleichem Wachstumszeitpunkt. Wir prüfen
außerdem die Sperre beider Vorzeichen einzeln, die Kopplung an ein
unabhängiges Folgesignal und die Generation ohne neue synaptische Spuren.
Die weitergehende dreiphasige Sprachoptimierung ist hier ausgeschaltet,
damit der Beitrag lokaler Bildung und Anpassung erkennbar bleibt.
