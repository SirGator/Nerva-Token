# Wiederverwendung des GPU-Graphen bei einer Million Neuronen

Wir prüfen die Auswirkung der wiederverwendbaren Indexlisten auf
drei Lernphasen des [direkten Graphen](direct-device.md). Für
1.000.000 Zellen, 32.768 Ein- und ebenso viele Ausgänge verwenden wir
zuerst 4 und anschließend 16 Millionen Synapsen. Der Strukturaufbau bleibt
fest. Gewichte und kurzlebige Zustände müssen weiterhin korrekt übertragen
werden. Beide Bedingungen verwenden die gleichen Startwerte.

* Jede Lernratenphase enthält drei Updates mit je einer eigenen
  synthetischen Folge von 22 Zielen. Die erste Folge entspricht der
  bisherigen Messung. Die folgenden verwenden denselben fortlaufenden
  Zufallsstrom und ebenfalls die beiden äußersten Eingabeports am Anfang.
* Nach dem Training verwenden wir die erste Eingabefolge als Prompt.
  Auf der GPU folgen 128 frei zurückgeführte Tokens und die Wiederholung
  des Prompts nach einem expliziten Reset. Die CPU liefert die
  Vergleichslogits des ersten Durchgangs.
* Für jede Größe wechseln wir die Reihenfolge der beiden Bedingungen
  zwischen zwei Wiederholungen. Die erste beginnt mit Neuaufbau der
  Indexlisten, die zweite mit Wiederverwendung. Die Laufzeit der acht
  Updates ab dem zweiten isoliert den Teil nach dem ersten Indexaufbau.
  Wir berichten auch die gesamte Trainingszeit, RSS und pro Prozess
  abgetastete GPU-Belegung im Abstand von 200 ms. Weitere Trainingsläufe
  auf der GPU pausieren während dieser Vergleichsmessung.

Die Abschlussprüfung verlangt identische Lernverluste, dieselben
vorzeichenbehafteten Endgewichte, alle Promptlogits auf der GPU, die
komplette Rückführungsfolge und die letzten Logits in beiden Bedingungen.
Wir prüfen den Binärstrom dieser Werte mit SHA-256 und archivieren nur
die Prüfsummen. Eine Zeitersparnis berichten wir getrennt für jedes Paar.
Diese technische Messung erlaubt keine Schlussfolgerung zur Sprachqualität.
