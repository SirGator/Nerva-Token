# H107 · Ruheaktivität beim Weiterlernen stabilisieren

In [H104](h104-token.md) blieben alle acht gelernten Reizantworten nach
Abzug der jeweiligen Ruheaktivität erkennbar. Der direkt ausgegebene
Gewinner war häufig falsch. Kann ein zusätzlicher Verlust beim Training
die direkte Entscheidung verbessern?

## Vorab festgelegter Vergleich

Wir übernehmen die [H104-Anordnung](h104-token-protocol.md) einschließlich
Fixed, Paired, Shift und Balanced, der Graphen 13501–13503 und aller acht
Rotationen. Je Bedingung verwenden wir einen frischen Modellaufbau.
Startgewicht 0,1 ist der Hauptversuch, 0,4 ein gesonderter Vergleich.

Nach der einmaligen Kontaktbildung lernen alle Arme dieselben acht
Zuordnungen über 64 Updates. Pro Update kommen zu 8 × 4 Ticks für
die Vorhersage vier Ticks aus Ruhe ohne Eingabe hinzu. Das ergibt je
Lauf 512 Vorhersagen und 256 zusätzliche Ruheticks. Der Zusatzverlust
ist die halbe Populationsvarianz der 16 Logits am Ende der Ruhephase
mal λ. A verwendet λ = 0, B verwendet 2 und C verwendet 16. Bei A läuft
die gleiche Ruhephase mit Gradient null. Beim Abruf wird nichts
abgezogen. Die Ausgaben vor und direkt nach Bildung sowie nach
64 Updates prüfen wir mit denselben getrennten Reiz-, Kontext- und
Ruheproben wie in H104. A muss sämtliche archivierten H104-Kennzahlen
für beide Startgewichte reproduzieren.

## Entscheidung

Primär zählt Paired bei 0,1 nach 64 Updates. B und C werden getrennt
mit A verglichen. Jede der drei Initialisierungen muss über acht
Rotationen und je acht Reize alle folgenden Bedingungen erfüllen.

* Mindestens acht zusätzliche richtige direkte Ausgaben von 64
  (12,5 Prozentpunkte). Bei exaktem Gleichstand gewinnt wie bei
  Greedy die größte Token-ID. Wir zählen auch strikte Treffer und
  Gleichstände getrennt.
* Kleinere mittlere Spannweite der Ruheaktivität unter den acht
  Kontextausgängen.
* Keine Einbuße an strikten Kontexttreffern und an strikten
  Reiztreffern nach diagnostischem Abzug der Ruheaktivität jedes
  Ausgangs.

Wir berichten außerdem die mittlere Kreuzentropie der acht Zuordnungen
in Nats ohne Zusatzverlust, den Aktivitätsgewinn über Ruhe und die
Änderungen gegenüber A. Die Rotationen desselben Graphen sind abhängig.
Gemessen wird der Erhalt trainierter Zuordnungen. Eine Wirkung auf
unbekannte Texte oder eine freie Fortsetzung bleibt offen.

## Explorative Ergänzung nach den drei Hauptarmen

Bei λ = 16 erreichen alle 192 Reize in Paired den richtigen direkten
Ausgang, zugleich steigt die Kreuzentropie gegenüber A. Wir prüfen
deshalb nachträglich λ = 4 und 8 bei beiden Startgewichten, nur in
Paired. Wir berichten direkte Treffer und Verlust im Vergleich zu
λ = 16. Diese Zusatzläufe ändern die vorab festgelegte Entscheidung
für B und C nicht.
