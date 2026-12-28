# Trägt die lokal entstandene Struktur beim gemeinsamen Sprachtraining?

In der kleinen Welt mit 21 festen Eingängen und 21 festen Ausgängen
prüfen wir, ob sich die lokal entstandenen Verbindungen für die
gemeinsame Anpassung des rekurrenten Graphen eignen. Wir unterscheiden
die lokale Entstehung der Struktur vom Lernen durch einen globalen
Sprachverlust. Es gibt keine zusätzlichen Zellfunktionen, Eingabe- oder
Ausgabematrizen und keine Vorgabe der Wortart bei der Generierung.

## Drei Abschnitte mit insgesamt 256 Epochen

1. 64 Epochen lokale Entwicklung mit mix2. Wie in der [Startprüfung](direct-local-onset.md)
   alle vier Epochen ein neuer Kontakt pro Ausgang, soweit zulässig,
   anfangs keine eingehenden Kanten dort. Vollständig zentrierte Wahl.
2. 128 Epochen Konsolidierung bei gleichbleibenden Verbindungen,
   halber Basislernrate und gemeinsamer Optimierung der Gewichte und
   Zellparameter im bestehenden Framework.
3. 64 Epochen Fine-Tuning mit einem Fünftel der Basislernrate.
   Bei der nachfolgenden Generierung bleiben die Langzeitwerte fest.

Alle Epochen dieselben 24 vollständigen Sätze in derselben
durchmischten Reihenfolge. Der Sprachverlust umfasst die drei
Folgewörter pro Satz gleich gewichtet. Die Übergänge vom Punkt zum
extern vorgegebenen nächsten Tier bleiben im Verlauf und haben wie
beim lokalen Verfahren kein Lernziel. Leerstellen zwischen Sätzen
werden nicht als eigene Symbole eingeführt. Für die beiden späteren
Abschnitte und die Verwendung gilt die Schreibregel signed.

## Auswahl

16338 bis 16343, beide Verbzuordnungen. Drei Schritte pro Wort,
gleichmäßiges oder steiles Profil, Grundlernrate 0,001 oder 0,004.
Als Kontexte für das gemeinsame Training dienen vier Sätze je
Verlauf oder der bisherige Plan mix2. Eine Aktualisierung pro Epoche.
Die Auswahl verwendet für alle vorgegebenen Paare nur im Training
enthaltene Wortfolgen. Auswahl nach der kleinsten der vier Quoten,
dann dem Mittel, den vollständig gelösten Graphen und alphabetisch
früherem Namen. Messungen nach 64, 192 und 256 Epochen, Auswahl nur
am Ende.

## Prüfung

20 neue Grundgraphen 16344 bis 16363 und beide Verbzuordnungen,
Aufgaben wie in der Startprüfung mit zurückgehaltenen Paaren.
Die Kontrolle mit ausschließlich lokalem Training erhält die gleichen
256 Epochen und dasselbe anfängliche Profil. Für die Strukturkontrolle
ersetzen wir in den ersten 64 Epochen die Quellwahl durch Zufall bei
gleichem Empfänger, Vorzeichen und Zeitpunkt. Danach dasselbe
gemeinsame Training. Eine weitere Bedingung übernimmt nur die lokal
gewählte Kontaktliste, setzt deren Gewichte und die gelernten
Grundströme vor der Konsolidierung auf null. Bei der Verwendung prüfen
wir zusätzlich die getrennte Blockade der neuen E und I und das
Aussetzen der schnellen Schreibvorgänge am gemeinsam trainierten Netz.

Ziel mindestens 95 % vollständige Sätze je Hauptaufgabe bei 256 Epochen.
Gegen die lokale Referenz verlangen wir mindestens zehn Prozentpunkte
mehr in der kleinsten Quote, höhere mittlere Leistung auf 14 Grundgraphen
und höchstens zwei Prozentpunkte Verlust pro Aufgabe. Für einen Beitrag
der Quellwahl gegenüber Zufall oder einer einzelnen Kontaktgruppe
gegenüber ihrer Sperre mindestens 512 zusätzliche richtige Sätze in
den beiden Strömen zusammen und 14 positive Grundgraphen. Auch
ausbleibende Unterschiede bei gutem Gesamtergebnis werden berichtet.
