# Wann lernt NERVA, einen neuen zweiteiligen Namen auszugeben?

Bei [allen 126 richtigen Anfängen](dialog-assistant-name-parts.md)
in den Aufgaben mit genau einem verlängerten Ziel folgte sofort
das Ende. Im bisherigen Training dieser Aufgaben war das immer
die erwünschte Antwort. Wir vergleichen zwei Lernbedingungen
mit gleich vielen verlängerten Wörtern.

## Ein oder mehrere Partner

Aus den 1.536 Übungsfragen zur Wortwahl und den 1.536 Fragen zur
Änderung eines Namens bilden wir je eine neue Frage. Bei einem
Drittel wird nur der linke Begriff verlängert, bei einem weiteren
Drittel der rechte, beim letzten Drittel beide. Ein Beispiel ist
`WaldMond`, bei dem der Anfang `Wald` und der zweite Teil `Mond`
je einen eigenen Port nutzen. Diese konkrete Zweierfolge wird
ausschließlich geprüft.

* In `single` trägt jeder Anfang in einer Zusammensetzung immer
  denselben zweiten Teil. Er liegt acht Positionen weiter in der
  Liste der 16 Begriffe.
* In `varied` erhält derselbe Anfang je nach Gruppe und Satzvorlage
  mehrere unterschiedliche zweite Teile. Jeder Teil kommt insgesamt
  in der Eingabe und als Ziel exakt so oft vor wie in `single`.

Kein Trainingspaar enthält den Prüfpartner vier Plätze vor oder
nach dem Anfang. Die zwei Begriffe und ihre Ergänzungen sind pro
Aufgabe verschieden. Die ursprüngliche Zuordnung von Übungs-
und Prüfpaaren der Anfangswörter bleibt erhalten. Die Indizes
betreffen ausschließlich die Erstellung der Beispiele. Die
neuronale Verschaltung hat keinen Zugriff darauf.

Wir trainieren den vollständigen Graphen `all` ab Startwert
17034 mit denselben ersten 12.544 Übungen und obigen 3.072
Zusätzen, 24 Epochen, 64 Fragen pro Update. Die feste Zuordnung
der 642 Tokenports stammt aus dem ursprünglichen Bestand.
Alle kurzen und langen Ausgaben einschließlich des Endsignals
werden unverändert frei erzeugt. Die beiden neuen Bedingungen
stimmen zeilenweise in der Zahl der Eingabe- und Zieltoken
überein. Das frühere Training mit ausschließlich kurzen
Wortantworten ist eine Diagnose mit kleinerem Datenbudget.

## Entscheidung vor dem Training

Der primäre Vergleich betrachtet dieselben 192 Fälle mit
verlängertem Ziel wie in der [Diagnose](dialog-assistant-name-parts-protocol.md).
Für einen Hinweis auf den Vorteil wechselnder Partner muss
`varied` über beide Aufgaben mindestens 48 vollständige
Antworten, je Bereich mindestens 16 und zusammen mindestens 32
mehr als `single` erreichen. Die Anzahl korrekter Antworten bei
zwei kurzen Wörtern darf gegenüber `single` höchstens um zehn
sinken. Wir geben die Ergebnisse bei zwei verlängerten Wörtern
und bei nur einem verlängerten Ablenker getrennt aus.

Wir berichten außerdem die Anzahl korrekter erster Teile, die
unmittelbaren Endsignale nach einem richtigen ersten Teil sowie
die Treffer auf allen ursprünglichen Satzmustern, Umformulierungen,
neuen Kunstwörtern und natürlichen Textfragen. Auf 192 neuen
Aufgaben mit zwei verlängerten Wörtern gelten 48 vollständige
Antworten und ein Abstand von 32 zur Kontrolle als zweites Ziel.
Diese Messung ist ein Pilotlauf, ein deutliches Ergebnis braucht
eine unabhängige Wiederholung.
