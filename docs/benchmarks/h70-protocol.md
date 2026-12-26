# H70 · Gedächtnis nach einer Unterbrechung der Aktivität

Versuchsplan vom 26. Dezember 2026 vor den neuen Interventionen.
NERVA Token auf `627da2f`, NERVA auf `ff9e408`. Der bestehende
[Schlüssel-Wert-Versuch](../architecture-research.md) ist die bekannte
Referenz. Seine Reproduktion ist keine neue Bestätigung.

## Fragestellung

Nach vier Zuordnungen und derselben Störfolge werden die neuronalen
Zustände gelöscht. Kann eine erst danach eintreffende Abfrage noch den
richtigen Wert aktivieren? Ist der Effekt vom verbleibenden Speicher
abhängig? Wie verändern Hemmung, Retention und neue Schreibvorgänge den
Abruf? Die Gewichte bleiben während der Auswertung fest. Eine Abfrage
erhält weder das Ziel noch Zugriff auf den Tokenverlauf.

Zwei Orte für den Zustand werden getrennt geprüft.

* A verwendet die vorhandene assoziative Matrix des Ausgabepfads. Die
  Matrix wirkt auf den Ausgabekopf. Ihre Leistung erlaubt eine Aussage
  über diesen Kontextpfad.
* B untersucht befristete Übertragungsänderungen an Kanten eines
  iterativen NERVA-Netzes. Erst dieser Versuch prüft die engere
  synaptische Hypothese. Vor seiner Messung werden Lernregel, Architektur
  und Kontrollen separat festgehalten.

## A · Gepaarte Interventionen am trainierten Modell

Der bestehende Lauf mit normalisierter Delta-Regel, trainierbarem Gate,
zyklisch gemischten Füllern und vorangehenden Schreibmerkmalen dient
als Vorlage. Vier Schlüssel, drei mögliche Werte, 54 Trainingsbelegungen,
12 Validierungsbelegungen und 15 Testbelegungen. Die 16 zurückgehaltenen
Schreibreihenfolgen ergeben 240 Präfixe je Modell und Füllfolge. Für
jedes Präfix werden alle vier Abfragen separat aus demselben Zustand
ausgeführt. Jede Zielposition erhält den eigenen Abfragetoken.
Beim Schreiben ist die Position des Schlüssel-Wert-Paars bekannt.
Einzelne Abfragen desselben Präfixes und vertauschte Varianten sind
abhängig.

Die historische Füllfolge `0xb24e19` und die Modell-Seeds 11, 37, 91
dienen der Anschlussprüfung. Primäre Replikation mit neuen Modell-Seeds
101, 137, 173, 211, 251 und drei neuen Füllfolgen 301, 307, 313.
Verzögerungen 0, 16, 64, 256, 1024. Jedes Viererpaket der Füllung ist
eine Permutation der vier Schreibsymbole. Die Abfragen enthalten andere
Symbole. Die gemeinsame trainierbare Projektion ist vorab als Hauptarm
gewählt, weil sie in den bekannten langen Läufen stabiler war.
Getrennte Projektionen dienen als Vergleich. Alle Modelle erhalten
dieselbe Anzahl an Trainingszielen und dieselben Daten. Die Zahl der
Projektionsparameter unterscheidet sich. Der Matrixzustand hat in
beiden Armen 64 FP32-Werte.

### Primäre Entscheidung

Bei 1024 Distraktoren zählt der Anteil vollständig richtiger
Abfragepaare zu unterschiedlichen Werten desselben Präfixes.
Zusätzlich werden alle eindeutigen Paare mit identischer Abfrage und
genau einer geänderten, abgefragten Wertposition innerhalb des Tests
ausgewertet. Beide Antworten müssen stimmen. Für jeden Modell-Seed
werden die drei Füllfolgen gleich gewichtet.

Ein praktisch relevanter Restabruf erfordert bei zurückgesetzter
Rekurrenz mindestens 20 Prozentpunkte Vorteil gegenüber dem Löschen
beider Zustände **auf beiden Paarmetriken** in mindestens vier der
fünf neuen Modell-Seeds. Als Kontrolle muss der vollständig gelöschte
Arm bei den Schreibpaaren null Treffer erreichen. Als zusätzlicher
Maßstab für robuste Erhaltung gelten höchstens 5 Prozentpunkte Verlust
gegenüber dem intakten Arm auf beiden Paarmetriken in mindestens vier
Seeds. Das erste Kriterium prüft Verfügbarkeit, das zweite die Kosten
der Unterbrechung. Die Schwellen sind Arbeitskriterien. Die kleine
endliche Aufgabe begrenzt die Verallgemeinerung.

### Eingriffe und sekundäre Endpunkte

1. Direkt nach dem gemeinsamen Schlussmarker und vor der Anfrage
   Rekurrenz und Matrix einzeln und gemeinsam zurücksetzen. Die
   Abfrage selbst folgt der bisherigen Reihenfolge von Schreiben und
   Lesen. Ein reiner Lesezugriff prüft den Einfluss des Abfrage-Writes.
2. In einem separaten Zweig mit zurückgesetzter Rekurrenz nur die
   inhibitorischen Amplitudenkanten beim Abruf deaktivieren.
   Gleich viele exzitatorische Kanten dienen als Eingriffskontrolle.
   Die Kanalbezeichnung bezieht sich auf die Quellpolarität.
   Vorzeichenbehaftete Tanh-Ausgaben können das Vorzeichen des
   übertragenen Beitrags umkehren. Ein spezifischer Vorteil der
   inhibitorischen Pfade erfordert mindestens 5 Prozentpunkte Verlust
   auf Abfragepaaren gegenüber intaktem und exzitatorisch abliertem
   Abruf in mindestens vier der fünf Seeds.
3. Nur während der Füllung normale Writes mit vollständigem Halten,
   reiner Gate-abhängiger Dämpfung und Delta-Updates bei Retention 1
   vergleichen. Das trennt direkte Dämpfung von der Korrektur entlang
   der Schreibschlüssel. Bei 0 Füllern müssen die Resultate identisch
   sein. Marker, Abfrage und erster Schreibblock bleiben gleich.
4. Einzelgenauigkeit, Verlust in Nats pro Ziel, Paarwerte und Streuung
   über Modell-Seeds berichten. Die erwarteten Kontrollgleichheiten und
   die Übereinstimmung mit der bisherigen Sitzung explizit prüfen.
   Abweichungen sowie weitere Versuche als solche kennzeichnen.

Ein positives Resultat auf Symbolen begründet einen gesonderten Test
auf Tokenfolgen mit Buchtext. Der Sprachversuch muss den Nutzen über
die tatsächlichen Ausgaben und identische jüngste Eingaben messen.
