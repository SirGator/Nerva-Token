# Weshalb können trotz vieler kurzer Pfade die Vorhersagen schlechter werden?

Die erste kleine Konfiguration im [Dichteversuch](direct-density-protocol.md)
hat 18.216 von 18.225 möglichen Paaren mit zweistufigen Pfaden. Bei
1.024 Updates liegt die Validierungs-NLL trotzdem über 4,7 Nats.
Ergänzend prüfen wir die Dynamik vor dem Training. Die Auswahl im
Dichteversuch bleibt unverändert.

Wir präsentieren die ersten 16 Validierungsfolgen aus pg12 jeweils
zweimal aus Ruhe mit vier Schritten pro Token. Alle 22 Eingaben stimmen
bis auf die elfte überein. Im zweiten Durchgang ersetzen wir diese durch
das nächste andere Token derselben Spalte unter den 16 Folgen, zyklisch
gesucht. Ein Unterschied vor dem Eingriff ist ein Fehler des Tests.

Pro Startgraph vergleichen wir die ursprünglichen Gewichte, die
Unterbrechung der Rückkopplung von der Ausgabe in den Kern, die
Unterbrechung der Kern-zu-Kern-Synapsen und beide Unterbrechungen.
Die eigene Rekurrenz der Neuronen und die lokalen synaptischen Regeln
bleiben aktiv. Wir erfassen die mittlere absolute Aktivität und den
Anteil der Zellen mit Betrag mindestens 0,95 im Kern und an der Ausgabe.
Bei tanh entspricht das einer Ableitung von höchstens 0,0975. Zusätzlich
messen wir die quadratische Mittelwertwurzel der durch den Eingriff
ausgelösten Aktivitätsänderung. Bei den Logits entfernen wir die
gemeinsame Verschiebung aller Ausgaben pro Prompt, da diese keinen
Einfluss auf die Softmax-Verteilung hat. Niedrige Aktivität oder geringe
Empfindlichkeit allein ist kein Nachweis einer schlechten Vorhersage.

Eine Sättigung als mögliche Erklärung verfolgen wir weiter, wenn
mehr als die Hälfte der Ausgabezellen beim Eingriff im Grenzbereich
liegt und mindestens eine Einzelunterbrechung die Empfindlichkeit
der zentrierten Logits mindestens verdoppelt. Wir berichten alle
drei Starts 14601 bis 14603 und alle sechs Graphen. Diese Diagnose
an untrainierten Graphen entscheidet nicht, ob die selektive Änderung
einer Verbindungsklasse die spätere Sprachqualität verbessert.
