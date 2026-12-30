# Bekannte Wörter zu neuen Anweisungen zusammensetzen

Vor dem ersten Training. [Vier feste deutsche Anweisungen](dialog-words-rule-lessons.md) genügen zur Prüfung neuer Buchstabenpaare. Hier verändern wir zusätzlich die Anweisungen selbst. Anregungen liefern die getrennten Vergleiche von Reizen und Regelkombinationen bei [Cole und Kollegen](https://pmc.ncbi.nlm.nih.gov/articles/PMC3221399/) sowie die Unterscheidung zwischen [unmittelbarem Transfer und erneutem Lernen](https://pubmed.ncbi.nlm.nih.gov/41191550/). Wir messen hier die erste Leistung ohne Nachtraining auf den Testkombinationen.

## Lernerfahrung

Vier Verben `Nenne, Streiche, Zeige, Überspringe` treffen auf vier Positionswörter `erste, zweite, vordere, hintere`. Aus der Frage „Nenne das erste Wort. Haus Wald?“ soll „Haus.“ werden. Bei „Streiche das erste Wort. Haus Wald?“ soll „Wald.“ folgen. Die gewünschte Antwort bei Weglassen wird durch Beispiele vermittelt.

Sechs Wörter bilden 30 gerichtete Paare mit verschiedenen Inhalten. Pro Start bleiben zwölf in beiden Richtungen vom Training ausgeschlossen. Dazu werden sechs gleiche Paare geübt. Jedes Wort kommt als Eingabe und als Ziel vor. Beim Training folgen auf die Frage die korrekten Antworttokens. Bei der Auswertung gelangt nur der Fragetext zum Graphen. Das Netz wählt seine Antworten frei unter allen 86 Ausgabeports und verarbeitet die selbst erzeugten Tokens weiter. Die Antwortlänge ist auf zwei Tokens festgelegt. Weitere Anweisungen oder Korrekturen im selben Dialog sind hier ausgeklammert.

Nummeriere die Verben und Positionswörter in der oben genannten Reihenfolge von null bis drei. In der Grundmenge verbindet sich Verb `v` mit Position `v` und `v+1`, jeweils modulo vier. Die anderen beiden Formulierungen verändern für jedes Verb die Wortwahl, während die beiden möglichen Rollen erhalten bleiben. Die acht geübten Kombinationen bilden einen zusammenhängenden Kreis **im Versuchsplan**. Die Netzstruktur entsteht wie bisher aus einem dünn besetzten Graphen und struktureller Plastizität.

* `cycle` übt nur die acht Grundkombinationen.
* `bridge` übt vier weitere Verbindungen. Bei geraden Starts sind das die zusätzlichen Formulierungen für die beiden Verben des Weglassens, bei ungeraden Starts die für die beiden Verben des Ausgebens.
* `full` übt alle 16 Kombinationen und kontrolliert damit die grundsätzliche Lösbarkeit.

Die vier übrigen Verbindungen der jeweils anderen Verbfamilie bilden die gemeinsame Transferprüfung. Der Test umfasst bei jedem Start **alle** 16 Befehle mit jedem gerichteten Paar verschiedener Wörter. So lassen sich bekannte und neue Formulierungen bei bekannten und neuen Inhalten getrennt bewerten. Der Lösungsalgorithmus zur Konstruktion der Trainingsziele und Auswertung steht der Inferenz nicht zur Verfügung.

## Vergleich und Kontrollpunkte

Alle Varianten verwenden pro Start dieselben Zielantworten in derselben Reihenfolge, dieselben Häufigkeiten jedes Wortes und dieselbe Vokabularbildung aus den ersten 384 Trainingszeilen. Beim Übergang zwischen Plänen wechselt die Formulierung einzelner Fragen. Gleiche Wortzahlen bedeuten unterschiedliche Wiederholungszahlen je Formulierung. Der Code überprüft pro Frage 13 Eingabe- und zwei Ausgabetokens, die Inhaltsaufteilung, die direkten Ports und die Budgets. Pro Netz 2.160 Updates zu je 24 Fragen, 725.760 Übergänge und 103.680 Antwortziele. Im ersten Viertel wächst das Netz, im zweiten stabilisiert es sich, im letzten Teil werden die Parameter feinabgestimmt. Die zwei Initialisierungen `fast` und `back4` entsprechen dem [Vorversuch](dialog-words-rule-german.md).

Entwicklungsstarts 16530 bis 16533. Die Hauptfrage ist, ob `fast-bridge` unter den zwölf neuen Wortpaaren die **vier ausgesparten Anweisungen** gemeinsam besser bewältigt als `fast-cycle`. Als deutlichen Effekt werten wir mindestens zwölf zusätzliche vollständige Gruppen von 48 und einen Vorteil bei mindestens drei Starts. Zusätzlich verlangen wir mindestens 36 von 48 vollständig gelöste Gruppen auf den acht gemeinsamen Anweisungen bei `fast-bridge` und 36 von 48 auf den vier Zielanweisungen bei `fast-full`. Sonst bleibt der Vergleich der Voraussetzungen offen.

Wir zählen zusätzlich alle 16 Antworten zusammen und vollständige Umkehrpaare. Die Zwischenstände, beide Wiederholungsrichtungen und `back4` dienen zur Diagnose. Ein einzelner falscher Punkt kostet die betroffene Gruppe. Für Aussagen über Robustheit sind weitere, unabhängige Starts erforderlich.

[Generator und Auswertung](tools/dialog_word_rule_combinations.py)
