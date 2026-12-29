# Verbwahl und vollständige Ausgabe mit neuen Initialisierungen

Im [Entwicklungsversuch](dialog-words-german-stages.md) fiel bei zwei
Takten der regelmäßige Wechsel kurzer und langer Antworten auf.
Für eine unabhängige Prüfung legen wir vor dem Training Folgendes fest.

## Vergleich

Drei Graphen je Start 16788 bis einschließlich 16807. Alle trainieren mit
denselben 117.504 Fragen in 4.896 Updates, denselben 104 Zellen und
2.220 Synapsen, zwei Takten je Zeichen und einem stillen Takt vor der
ersten Vorhersage. Die 18 Trainingsnamen und zwölf Prüfungsnamen
werden je Start aus derselben Menge von Silben gebildet. Keine
Prüfungsfolge entscheidet über eine Modellwahl oder ein Trainingsende.

* A übt zuerst nur den ersten Buchstaben. Ab Update 2.449 wechseln
  kurze und vollständige Verben mit jedem Update.
* B übernimmt die identischen ersten 2.448 und letzten zwei Batches
  von A. Die 2.446 dazwischen sind dieselben Batches in zufällig
  gemischter Folge. Die letzten beiden sind angeglichen, damit die
  letzte Antwortlänge den Vergleich nicht allein erklären kann.
* C übt durchgehend ganze Verben. Die Reihenfolge der Fragen stammt
  aus dem [ursprünglichen Satzversuch](dialog-words-german.md).
  Alle Trainingsfragen kommen gleich oft vor wie in A und B.

## Kriterien

Eine Gruppe verlangt acht vollständige, selbst erzeugte Verben mit
Punkt für zwei neue Namen, zwei Tierarten in allen vier Belegungen und
beide abgefragten Namen. Es gibt 132 Gruppen je Start, zusammen 2.640.
Wir zählen am festen Ende nach Update 4.896.

**Primär** erwarten wir für A gegenüber B mindestens 264 zusätzliche
Gruppen und einen positiven Unterschied in mindestens 14 der 20 Starts.

**Sekundär** prüfen wir, ob A bei 264.384 überwachten Übergängen
gegen C mit 705.024 höchstens 132 Gruppen insgesamt verliert und in
mindestens 16 Starts jeweils höchstens 13 Gruppen verliert. Dies prüft
den Bedarf an überwachten Fortsetzungen bei gleicher Eingabemenge.
Der Umfang des gesamten Trainings sinkt dabei deutlich weniger.

Ergänzend berichten wir die Antworten bei 4.894 und 4.895 Updates, die
durchgehend in allen drei Ständen gelösten Gruppen sowie die Zahl der
Starts mit mindestens 106 gelösten Gruppen am Ende. Gruppen aus einem
Graphen sind abhängig. Die Schwellen sind praktische Anforderungen
für diesen Versuch. Sie erlauben keine Aussage über freie Sprache.

[Training und Auswertung](tools/dialog_word_german_check.py) ·
[Tests](tools/test_dialog_word_german_check.py)
