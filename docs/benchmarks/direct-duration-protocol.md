# Wie lange sollte der direkte Graph auf einem festen Buchausschnitt lernen?

In der [vorigen Suche](direct-book.md) gewinnt mit 0,008 die höchste
untersuchte Lernrate. Auch beim letzten Messpunkt sinkt der mittlere
Validierungsverlust noch. Zwei Erklärungen sind zu trennen. Weitere
Updates mit kleiner Lernrate könnten ausreichen. Alternativ könnte der
frühe Phasenwechsel den Graphen zu schnell stabilisieren.

## Planung

Wir behalten 2.048 Trainingsblöcke aus pg11, BPE mit 135 Symbolen,
die Reihenfolge, die 1.000 Zellen, die 16.000 trainierbaren Synapsen des
festen regionalen Graphen broad, den Startfaktor 3, die Temperatur 0,02
und den Zellbias der vorigen Suche. Vier Beispiele pro Update liefern
88 Ziele. Das Modell besitzt je Symbol ein festes Eingabe- und
Ausgabeneuron. Alle Vergleiche verwenden dieselbe direkte Ausgabe
und dieselbe lokale Kurzzeitdynamik.

* Wir variieren die Lernrate über 0,004, 0,008, 0,012 und 0,016.
* Der frühe Phasenwechsel bleibt bei 256 und 512 Updates. Der spätere
  erfolgt nach 1.024 und 2.048 Updates. Die Faktoren der Lernrate sind
  jeweils 1, 0,5 und 0,2.
* Die Starts 14301, 14302 und 14303 laufen bis 4.096 Updates.
  Messpunkte liegen bei 0, 256, 512, 1.024, 1.536, 2.048, 3.072 und
  4.096 Updates. Pro Modell sind das maximal 360.448 Trainingsziele.
  Zur Auswahl dienen die ersten 256 Blöcke von pg12.
* Gewählt wird die kleinste mittlere Validierungs-NLL pro Folgetoken
  über die drei Starts. Dazu muss ein Modell mindestens 1.024 Updates
  und mindestens ein Update im Fine-Tuning absolviert haben. Bei
  Gleichstand entscheiden weniger Updates, dann kleinere Lernrate,
  dann früherer Phasenwechsel. So bleibt der bisherige Lauf als
  unmittelbare Referenz wählbar.

## Bestätigung

Die gewählte Einstellung und die Referenz mit 1.024 Updates, frühem
Wechsel und Lernrate 0,008 trainieren wir unter drei weiteren Starts
14304 bis 14306. Bei gleicher Einstellung genügt ein Lauf je Start.
Wir reservieren 512 weitere Blöcke aus pg55 ab Block 1.344, gezählt
ab null. Das entspricht 11.264 Vorhersagen. Die identischen Blöcke
dienen der bisherigen Unigramm- und geglätteten Bigrammkontrolle.

Die Änderung soll die mittlere Test-NLL um mindestens 0,020 Nats
senken und alle drei Starts verbessern. Ein Vorteil gegenüber dem
Bigramm wird getrennt nach denselben Kriterien geprüft. Wir berichten
Treffer, Verhalten ohne neue Kurzzeitspuren, Trainingsmenge, Zeit und
Speicher. Jeder weitere Durchgang kostet zusätzliche Verarbeitung
bei unveränderter Zahl verschiedener Beispiele. Die Auswahl auf
pg12 zählt zum Suchaufwand.

## Abgeschlossene Auswahl

Die [24 Validierungsläufe](direct-duration-validation.tsv) ergeben
0,008 mit Wechseln bei 1.024 und 2.048 und einem Ende nach 4.096
Updates. Die NLL fällt bei späterem Wechsel auf 3,420402. Der frühe
Wechsel erreicht mit derselben Lernrate nach 4.096 Updates 3,487662
und nach den bisherigen 1.024 Updates 3,610172. Der Unterschied
zwischen beiden Phasenplänen wechselt während des Trainings das
Vorzeichen. Bei 1.024 Updates liegt der spätere Plan noch bei
3,691341. Die Bestätigung verwendet die ausgewählte Einstellung
und die ursprüngliche Referenz unverändert.
