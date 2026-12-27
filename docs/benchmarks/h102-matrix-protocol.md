# H102 · Eine bedingte Tokenverteilung im direkten Graphen

Eine trainierte lineare Ausgabe auf One-hot-Eingaben kann für
jeden Eingang eine eigene Tokenverteilung darstellen. Wir
verwenden eine kleine Aufgabe mit acht Eingängen und acht
Ausgängen. Für Eingang i hat Ausgang (i + 3 + j) mod 8 die
Zielhäufigkeit `[40, 20, 12, 8, 6, 5, 5, 4][j]` unter
100 Beobachtungen. Die analytische Maximum-Likelihood-Lösung
der Referenz setzt jede Logitspalte auf den Logarithmus ihrer
Zielverteilung. Dadurch sind alle Ausgaben gleich häufig und die
wahrscheinlichste Ausgabe ist je Eingang verschieden.

Die direkte Architektur erhält pro Eingabe genau einen
vier Ticks dauernden Reiz. Trainiert werden ausschließlich
vorhandene Synapsengewichte im Fast-Kern, mit der
Aktivitätsspurregel aus H101. Ein Batch enthält alle 64 Paare.
Die Gewichte im Sprachverlust liefern die exakte Häufigkeit für
jedes Paar. Die 512 Updates verarbeiten 32.768 Zielübergänge,
mit einer gesamten Verlustmasse von 409.600 Häufigkeitseinheiten.
Messpunkte liegen bei 0, 64, 256 und 512 Updates.

| Bedingung | Topologie |
|---|---|
| Random | Unveränderter H101-Startgraph |
| Routed | Je eine Kante von jedem Eingang zu seinem eigenen erregenden Relais. Die acht ausgehenden Kanten jedes dieser Relais erreichen die acht Ausgänge. |

Beide Graphen besitzen 96 Zellen und 768 Kanten, dieselben
ursprünglichen Kantengewichte pro ID, dieselbe Portzuordnung und
die unveränderten ausgehenden Kanten der Ausgabeneuronen.
Die feste Relaiszuordnung verwendet nur die Reihenfolge der
Eingänge und Ausgänge. Sie ist unabhängig von den Sollwerten.
Beide Bedingungen verwenden feste Temperatur 0,125,
Lernrate 0,001, Seeds 13501–13503 sowie die gleichen Daten.

## Messgrößen

- **Isoliert.** Jede Eingabe beginnt bei gleicher Ruhelage. Das misst
  die darstellbare bedingte Verteilung mit vier Ticks Antwortzeit.
- **Nach Präfix.** Jeder der acht Tokens geht jeder Eingabe einmal
  unmittelbar voraus. Der Strom läuft zwischen Präfix und Eingabe weiter.
  Diese 64 Sequenzen kommen im Training nicht vor. Die Referenzverteilung
  hängt in diesem Kontrollversuch weiterhin nur vom letzten Reiz ab.
- In beiden Fällen messen wir mittlere KL-Divergenz in Nats, größte
  Total-Variation-Distanz einer Zeile und Zahl korrekter Top-1-Entscheidungen.
  Die exakte Matrixreferenz hat KL und Total Variation null.

Wir werten die Annäherung an die kleine Matrixfunktion nach 512 Updates
als erfolgreich, wenn in jeder Initialisierung die mittlere KL höchstens
0,01, die größte Total Variation höchstens 0,05 und jede Top-1-Entscheidung
korrekt ist. Wir bewerten Ruhelage und Präfixe getrennt. Das Experiment
betrifft diese kleine, explizit beaufsichtigte Aufgabe. Das Verdrahten
der Relais ist eine kontrollierte Intervention. Eigenständige Pfadbildung,
Sprachqualität und verallgemeinerbarer Nutzen größerer Pfadbudgets
erfordern eigene Messungen.

## Explorative Folgeversuche

Wir verlängern den Versuch mit denselben Graphen und unverändertem
Setup auf 8.192 Updates. Nach 2.048 und 8.192 Updates messen wir
zusätzlich, wie sich die isolierte Antwort und die Antwort nach
einem zuvor ungesehenen Präfix entwickeln.

Ein zweiter Folgeversuch prüft bei gleichem Zielbudget, ob das
Training mit wechselnden Vorgeschichten die beobachtete Interferenz
verringert. Beim Update s geht einem Eingang i das Token
`(i + (s mod 4)) mod 8` voraus. Nur die Antwort nach i geht in den
Verlust ein. Die vier übrigen Präfixe je Eingang bleiben im Training
dieser Bedingung ungesehen. Wir berichten die Antwort über alle
Präfixe und gesondert über diese 32 zurückgehaltenen Fälle. Wegen des
zusätzlichen Reizes verdoppelt sich die Zahl der Rechenticks pro
gelerntem Ziel. Beide Folgeversuche verwenden dieselben drei Seeds
und die ursprüngliche Erfolgsschwelle.
