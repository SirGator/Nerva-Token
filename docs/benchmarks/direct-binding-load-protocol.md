# Wie viele Tierpaare trägt dieselbe Satzform?

Nach dem [Anpassungstest](direct-binding-targets.md) kontrollieren wir die Zahl gleichzeitig erlernter Kombinationen und die Verzögerung bis zur Antwort. Zwei Tiere bedeuten Hund und Kater. Bei vier kommen Rabe und Spatz hinzu, bei zwölf die übrigen acht des bisherigen Versuchs. Die [Aufteilung nach Tierpaar](direct-binding.md) bleibt bestehen. Identische Tiere gehören in diesem Versuch nicht zur Aufgabe. Es gibt 1, 6 und 42 verschiedene ungeordnete Trainingspaare.

Die beiden Ortsaussagen beginnen immer mit „Am Tor steht ein …“ und „Am Bach steht ein …“ in variabler Reihenfolge. Die Tierzuordnung, die zuerst erfragte Position und die Reihenfolge der beiden Aussagen werden vollständig gekreuzt. Jede Gruppe mit vier Zeilen variiert Tierzuordnung und Frage. Zwei aufeinanderfolgende Gruppen decken beide Satzreihenfolgen ab. Wir mischen die Paare mit Start 14700 vor jedem Durchgang und kürzen den letzten Durchgang nach exakt 1.536 Updates. Es gibt zwei Bedingungen.

* Kurz ohne Einschub mit 153.600 Übergängen.
* Lang mit einem festen Zwischensatz aus sechs Tokens mit 190.464 Übergängen.

Drei Netzwerkstarts 14701–14703 je Bedingung, drei Schritte, 1.000 Zellen, 16.000 Synapsen, alle Ziele aktiv, beide Laute achtfach gewichtet. Die Phasen wechseln nach 768 und 1.152 Updates. Bei zwei Tieren muss die kurze Variante die erste Entscheidung des vollen Satztrainings aus dem Anpassungstest reproduzieren. Die drei Netzwerkstarts trainieren auf denselben Eingaben.

Primär zählt die Zahl der Szenen, in denen beide Fragerichtungen bis einschließlich Satzende und Stoppzeichen exakt und frei gelingen. Wir messen dies an den bekannten Kombinationen, bei abweichender Länge, bei Austausch des Zwischensatzes und nach Abschalten des Spurenschreibens. Bei zwölf Tieren kommen zwölf ungeordnete Validierungspaare im gleichen Satzrahmen hinzu. Diese haben nie gemeinsam im Training gestanden. Ein positives Signal für Übertragung erfordert mindestens 70 % vollständige Fragepaare in jedem der drei Läufe auf den neuen Kombinationen. Alle Testpaare bleiben reserviert. Durch die feste Satzform ist ein Transfer auf allgemeine Sprache ausgeschlossen.

Die Wörter des ausgetauschten Satzes dürfen im festen Vokabular stehen, ohne in den kurzen Trainingsdaten vorzukommen. Dieser Eingriff verändert gegebenenfalls sowohl die Wortvertrautheit als auch die laufende Dynamik. Mit wachsender Zahl von Paaren sinkt die Zahl der Wiederholungen pro Paar.
