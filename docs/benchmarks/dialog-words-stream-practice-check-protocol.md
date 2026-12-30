# Unabhängige Prüfung des Vergleichs über 32 Runden

Die drei Entwicklungsstarts 16530–16532 haben bei der Auswahl der
Lernfolge geholfen. Unter 24 Varianten schlossen die drei wachsenden
Netze mit acht Fragen pro Trainingsfolge und dem Übergang von ähnlichen
zu beliebigen Namen 837 von 864 Prüfverläufen komplett richtig ab.
Das Ergebnis wird mit 20 neuen Starts 16908–16927 geprüft.

Jedes Netz hat anfangs 54 Neuronen und 945 Synapsen.
Eine Frage wie `AC?CA` verlangt `2.`, `CA?CA` verlangt `1.`.
Je Start werden die sechs Zeichen neu permutiert. Es gibt 18 bekannte
und zwölf zurückgehaltene Namen aus je zwei unterschiedlichen Zeichen.
Trainiert werden 2.448 Batches zu je 24 Fragen. Jeder Abschnitt von
1.224 Batches besteht aus gleichen und verschiedenen Namen im
Verhältnis 1 zu 1. Zwei Takte je Zeichen, ein zusätzlicher Takt
vor der Antwort, Anfangswert des rekurrenten Gate-Koeffizienten −1.
Die gesamte Prognose stammt aus den Ausgabeneuronen.

## Fünf gepaarte Varianten

* `growth-switch-n8` übt zuerst Vertauschungen und Veränderungen
  an nur einer Stelle, danach alle 17 Alternativen pro Ausgangsname
  gleich häufig. Die Struktur darf sich in den ersten zwei Phasen ändern.
* `growth-near-n8` übt zuerst nur Vertauschungen und anschließend
  dieselben ähnlichen Namen wie die erste Hälfte von `switch`.
* `growth-mixed-n8` erhält alle 2.448 kompletten Batches von `switch`
  in gemischter Reihenfolge. Die Abfolge innerhalb jedes Batches bleibt gleich.
* `light-switch-n8` erhält dieselbe Folge wie `growth-switch-n8`
  bei unveränderlicher Topologie. Zellparameter und Gewichte lernen weiter.
* `growth-switch-n2` beginnt nach zwei Aufgaben eine neue Trajektorie
  anstelle von acht. Die Zahl der Zielzeichen bleibt gleich. 381.888
  gegenüber 403.920 Übergängen, jeweils 58.752 zusätzliche Wartetakte.

## Auswertung ausschließlich an der letzten Epoche

Die [Verläufe](dialog-words-streams.md) enthalten je Start 288 Folgen
von je 32 Fragen. Jede Position hat 144 gleiche und 144 verschiedene
Vergleiche, ausschließlich mit zurückgehaltenen Namen. Beide Zeichen
jeder Antwort werden frei generiert und wirken auf die nächste Frage.
Ein Erfolg erfordert alle 64 Zeichen einer Folge.

* **Primär** mindestens 1.152 zusätzliche vollständige Folgen von
  5.760 für `growth-switch-n8` gegenüber `growth-near-n8` und mehr
  Erfolge in wenigstens 14 der 20 Starts.
* **Reihenfolge** mit derselben Messung mindestens 576 zusätzliche
  vollständige Folgen gegenüber `growth-mixed-n8` und Vorteil in
  mindestens 14 Starts.
* **Zuverlässigkeit** mindestens 230 von 288 vollständigen Folgen pro
  Start bei mindestens 16 Starts für `growth-switch-n8`.

Der Vergleich mit fester Topologie und kürzerer Trainingsfolge, die
Fehlerpositionen sowie der strengere Test mit allen 24 Vorgeschichten
pro Name sind ergänzende Diagnosen. Die Starts sind die
Wiederholungseinheiten. Verläufe auf demselben Graphen sind abhängig.
Dieses Experiment testet das wiederholte Ausführen einer erlernten
Regel. Die folgenden Aufgaben erfordern keinen Abruf einer alten Antwort.
