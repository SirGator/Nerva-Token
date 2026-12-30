# Welche Zustände tragen die Wirkung einer anders formulierten Anweisung?

**Vor dem ersten Inhaltswort genügt in 142 von 150 untersuchten Fehlervergleichen die Kombination aus Eingangs- und inneren Zellen, um die Antwort beider ursprünglichen Läufe zuverlässig zu reproduzieren.** In 123 dieser Vergleiche reicht keine der beiden Gruppen für sich. Das Netz kann die richtige Antwort erzeugen, wenn es die entsprechenden Zustände aus einer gleichbedeutenden geübten Formulierung erhält. Dies ist ein Eingriff zur Diagnose. Im regulären Betrieb steht kein zweiter Lauf zur Verfügung.

## Versuchsaufbau

Aus den [24 eingefrorenen Netzen](dialog-words-rule-combinations.md) stammen vier Startwerte je Trainingsplan. Wir untersuchen die vier Zielbefehle mit jedem der zwölf neuen gerichteten Wortpaare. Für jeden Zielbefehl gibt es vier durchgehend geübte Vergleichsbefehle, die entweder nur das Verb oder nur das Positionswort wechseln. Je zwei verlangen dieselbe Wahl wie der Zielbefehl und zwei das Gegenteil.

Beispiel für einen ungeraden Start mit `bridge`. „Streiche das erste Wort“ gehört zur Zielmenge. „Überspringe das erste Wort“ und „Streiche das vordere Wort“ verlangen dieselbe Antwort. „Nenne das erste Wort“ und „Streiche das zweite Wort“ verlangen die andere.

Wir mischen die beiden Zustände nach dem Positionswort (Schritt 10), vor den beiden Inhaltswörtern (18), nach dem Fragezeichen (26) und nach dem folgenden freien Schritt (27). Ab dem Eingriff erhalten beide Varianten dieselbe Fortsetzung. Alle Schritte bis zur jeweiligen Antwortentscheidung bleiben erhalten. Die Antwort besteht aus zwei frei gewählten Tokens, einschließlich des Satzzeichens.

Jede der vier Gruppen stammt unabhängig aus A oder B. Das ergibt je Vergleich 16 Kombinationen aus Eingangsneuronen, inneren Zellen, Ausgabeneuronen und dem Restzustand mit synaptischen Spuren, Freisetzung und ausstehenden Signalen. Die beiden unveränderten Endpunkte stimmen für alle Wiederholungen mit der früheren Generierung überein.

## Wie oft korrigiert die geübte Formulierung einen Fehler?

Bei `fast-bridge` entstehen 384 Vergleiche mit gleicher Sollantwort. 186-mal sind beide Antworten richtig, 150-mal nur die des geübten Vergleichsbefehls. In den übrigen 48 Fällen versagt schon die geübte Vergleichsfrage. Eine Zielanweisung kann zweimal eingehen. Die 150 Fälle sind keine unabhängigen Wiederholungen.

Die ersten drei Spalten zählen einen Austausch in Richtung des korrekten Vergleichszustands. Für die strengeren Spalten müssen für **beide** Ursprünge stets die vollständigen Antworten stimmen, auch wenn man die übrigen Gruppen beliebig mischt. „Minimal“ bedeutet zusätzlich, dass die beiden Einzelgruppen diesen Test jeweils verfehlen.

| Schritt | Eingang allein | Innen allein | Eingang und innen | Dieses Paar hinreichend | Davon minimal | Innen und Ausgang hinreichend | Davon minimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 131 | 67 | 150 | 146 | 72 | 7 | 2 |
| 18 | 81 | 59 | 146 | 142 | 123 | 0 | 0 |
| 26 | 0 | 88 | 88 | 17 | 0 | 150 | 115 |
| 27 | 0 | 0 | 0 | 0 | 0 | 150 | 0 |

Am Ende bestimmt bereits der Ausgang allein sämtliche 150 Antworten. Einen Schritt zuvor ist die gemeinsame Herkunft der inneren und der Ausgabezellen in 115 Fällen minimal. Welche Zustände für den Wechsel genügen, verändert sich also beim Verarbeiten des Inhalts.

Die [Aktivitätsmessung](dialog-words-rule-patterns.md) zeigte vor den Inhaltswörtern einen ähnlichen Rollenunterschied in mehreren Netzvarianten. Der Eingriff zeigt zudem eine Grenze solcher Mittelwerte. Bei den 186 bereits beidseitig richtigen Antwortpaaren des `fast-bridge`-Laufs bleiben in Schritt 18 nur 164 in sämtlichen Mischungen korrekt. Die unterschiedlichen Ausgangszustände erlauben dieselbe Antwort, ihre Bestandteile sind aber teilweise unverträglich.

## Kontrolle mit entgegengesetztem Auftrag

Bei `fast-full` sind alle Anweisungen geübt. Von 384 Vergleichen mit verschiedenen Sollantworten sind 228 auf beiden Seiten korrekt. In allen 228 genügt vor dem ersten Inhaltswort die gemeinsame Herkunft von Eingangs- und inneren Zellen, in 102 Fällen ist dieses Paar minimal. Nach dem Fragezeichen genügen innere und Ausgabezellen in allen 228, in 134 Fällen ist diese Kombination minimal. Nach dem letzten freien Schritt reicht bei sämtlichen 228 der Ausgang allein.

Die Auswertung ist explorativ und verwendet bekannte Entwicklungsstarts. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/4cb8e22/docs/state-exchange.md) begründet die Minimalitätsprüfung für die gewählte Aufteilung. Eine Gruppe kann viele Zellen enthalten. Die Ergebnisse erlauben keine Aussage über die kleinste nötige Zahl von Neuronen oder darüber, ob die Mischzustände ohne Eingriff erreichbar sind.

## Umfang und Prüfung

24 Netze × 12 Paare × 4 Zielbefehle × 4 Vergleichsbefehle × 4 Zeitpunkte × 16 Mischungen = **294.912 frei generierte Antworten**. Die Modellaufrufe belegen zusammen 145,58 CPU-Sekunden. Maximaler Prozess-RSS 36.372 KiB. Der [Prüfer](tools/dialog_word_rule_exchange.py) liest die [Tokenfolgen](dialog-words/rule-exchange.json.gz), kontrolliert die Zuordnung zu jeder ursprünglichen Antwort und berichtet auch die weiteren Trainingspläne.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_exchange.py docs/benchmarks/dialog-words/rule-exchange.json.gz
~~~

Bei der Aufnahme liest `neural_dialog transfer MODELL --generate 2` die hexadezimalen Präfixe und die gleiche Fortsetzung. Für die Neuaufnahme die Ausgabedatei durch einen freien Pfad ersetzen und `--source docs/benchmarks/dialog-words/rule-combinations.json.gz --root VERZEICHNIS --binary PROGRAMM` ergänzen. Unter dem Verzeichnis liegt je `ARM/START/model.nvt` ein ursprüngliches Modell.
