# H70-A2 · Gelernte Schreibentscheidung bei unbekannter Füllspanne

Folgeversuch nach [A](h70-matrix.md), am 26. Dezember 2026 vor der
neuen Messung festgelegt. A zeigte hohe Verluste schon nach 16 Eingaben,
wenn die Delta-Korrekturen aktiv waren. Wir prüfen, ob der vorhandene
lineare Gate-Typ die relevanten Schreibvorgänge trennen kann.

## Aufbau

Die gemeinsame Adressprojektion und das Training aus A werden pro
Initialisierung einmal erzeugt. Alle drei Varianten verwenden danach
dieselben eingefrorenen Gewichte für Embedding, rekurrentes Netz,
Adressprojektion und Ausgabe. Die letzte Eingabe vor dem aktuellen
Token liefert bei **jedem** Schreibversuch den Schlüssel. Für den
allerersten Token dient dessen eigener Schlüssel. Bei der Abfrage
lesen wir die Matrix vor dem Schreiben. Der Abruf erfolgt nach
Zurücksetzen der neuronalen Aktivität. Für den Speicher stehen dieselben
64 FP32-Werte zur Verfügung, für das vorangehende Merkmal acht weitere.
Die Testsequenz übergibt dem Gate nur aktuelle Merkmale.

* **Original** verwendet die beim Vorhersagetraining gelernten
  Gate-Parameter. Der einheitliche Schlüsselversatz und der reine
  Lesezugriff unterscheiden diesen Kontrollarm vom Hauptarm in A.
* **Rolle** ersetzt die neun Gate-Koeffizienten durch eine logistische
  Regression aus aktuellem Merkmal und Bias. Die vier Wertpositionen
  aus den Trainingsbeispielen erhalten das Label 1, alle anderen
  Positionen einschließlich Marker und Abfragen 0. Dies ist zusätzliche
  Aufsicht. Zwölf Durchläufe, Schrittweite 0,1 geteilt durch 1 plus
  quadratische Merkmalsnorm. Je Trainingszeile werden die kurze
  Fassung und eine mit 16 zyklischen Füllern verwendet.
* **Scharf** multipliziert sämtliche Koeffizienten aus Rolle mit vier.
  Dieser Eingriff prüft, ob viele kleine Restschreibvorgänge schaden.

## Auswertung

Neue Modell-Seeds 401, 409, 419, 421, 431, 433, 439, 443, 449, 457.
Die Belegungen und Schreibreihenfolgen entsprechen A. Füllfolgen 501
und 503. Pro Füllfolge 1.024 ablenkende Schlüsseltokens aus zufällig
permutierten Viererblöcken. Alle Varianten sehen dieselben Folgen.
Eine unmittelbare Abfrage ohne Füller prüft die Aufnahme.
Primärer Vergleich ist Scharf gegenüber Original auf Abfrage- und
Schreibpaaren nach 1.024 Füllern. Ein Fortschritt erfordert mindestens
20 Prozentpunkte Gewinn auf beiden Paarmaßen bei mindestens sieben der
zehn Modell-Seeds. Zusätzlich berichten wir die Zahl der Seeds mit
mindestens 90 % auf beiden Maßen, auch bei einer bereits guten Baseline.

Zwei Belastungstests prüfen die Grenzen. In einem Arm ersetzen
zufällig gemischte Werttokens die ablenkenden Schlüssel. In einem
weiteren Arm folgt auf die 1.024 Schlüsseltokens eine Aktualisierung
von Schlüssel 0 auf den zyklisch nächsten Wert. Wir messen getrennt die
Treffer auf dem aktualisierten Schlüssel und den drei anderen. Alle
Arme fragen jeden Schlüssel ab. Unveränderte Abfragen auf den alten
Wert können den Aktualisierungstest nicht bestehen. Ein selektiver
Speicher sollte in mindestens sieben Seeds nach der Aktualisierung
mindestens 90 % auf beiden Teilgruppen erreichen.

Diese Formate haben ein kleines, disjunktes Rollen-Vokabular.
Selbst ein perfekter Abruf erlaubt nur Aussagen über diese künstlichen
Folgen. Die in A verwendete Positionserkennung beim Grundtraining und
die zusätzlichen Rollenlabels sind Teil der Trainingskosten.
