# H107 · Ruheangleichung im direkten Sprachtraining

H104 zeigte eine Verschiebung der Ausgangsaktivität in Ruhe nach
Kreuzentropie-Training. Dieser Versuch prüft, ob die Trainingsregel
für die Ruheaktivität auch bei der Sprachvorhersage mit größerem
Vokabular hilft. Die Vorhersage verwendet weiterhin unmittelbar
die Aktivität der festen Ausgabezellen.

Wir verwenden die synthetischen Geschichten und die Buchaufteilung
aus [H101](h101-training-protocol.md). Die Buchtexte sind lokale
Project-Gutenberg-Ausgaben `pg11.raw`, `pg12.raw` und `pg55.raw`.
Die Trainingstexte, BPE-Regeln, Seeds 13501–13503, 1.000 Zellen,
16.000 Kanten, 135 Tokenports, Lernrate und Reihenfolge stammen
aus dem H101-Versuch. Beide Bedingungen behalten feste Topologie
und verwenden dasselbe reine Fast-Gradiententraining mit den
drei Lernratenphasen aus dem Sprachbeispiel. Die Gewichte starten
je Seed gleich.

| Bedingung | Stärke der Ruhewert-Regel |
|---|---:|
| `rest-0` | 0 |
| `rest-16` | 16 |

Beide Bedingungen rechnen je Update einen zusätzlichen stillen
Fast-Strom mit vier Ticks. Jeder Strom startet mit leeren Spuren
und ruhender Aktivität. Nach dem stillen Strom wird die mittlere
quadratische Streuung der Logits um ihren gemeinsamen Mittelwert
mit dem jeweiligen Faktor gewichtet. Die Regel enthält keine
Tokenhäufigkeiten. Sie wirkt nur im Training. Reguläre Beispiele
nutzen nächste Tokens als Ziele und liefern Kreuzentropie.

Jeder Lauf enthält 1.024 Updates und 90.112 bewertete Übergänge.
Die Hauptmesswerte sind Test-NLL, rohe Treffer, der häufigste
gewählte Token und die Treffer auf kontextabhängige Tierverben
in den Geschichten. Wir werten einen Sprachgewinn als
repliziert, wenn derselbe Korpus in allen drei Seeds mindestens
0,02 Nats pro Testtoken gewinnt. Die Tierverbtreffer betrachten
wir separat. Freie Vervollständigung und eine Auswertung bei
abgeschalteter Kurzzeitschreibung dienen als zusätzliche
Diagnosen. Der Versuch hat je Korpus einen festen Testausschnitt.

## Explorative Ergänzung nach dem Hauptlauf

Im Hauptlauf verbessert die Ruhewert-Regel die NLL der Geschichten.
Die kontextabhängigen Verben werden weiterhin verfehlt. Wir
ergänzen deshalb `focus-0` und `focus-16` auf genau demselben
Geschichtenkorpus. Nur während des Trainings wiegt die
kontextabhängige Verbposition 64-fach. Alle anderen Positionen
wiegen einfach. Das Modell sieht dieselben Eingaben und trifft im
Test seine normale Tokenentscheidung über das volle Vokabular.
Die beiden neuen Läufe verändern den Verlustschwerpunkt bei
unverändertem Daten- und Tickbudget.

Wir verlangen als ersten Hinweis auf tatsächliche Kontextnutzung
mindestens acht zusätzliche Tierverbtreffer in der Summe über drei
Seeds und mindestens vier vollständig korrekte Paare. Dabei muss
der Modellzustand innerhalb eines Eingabepaars anhand des
früheren Tiers unterschiedliche Verben vorhersagen. NLL und freie
Vervollständigung werden weiterhin berichtet.
