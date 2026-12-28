# Kann die lokale Schreibregel Unterschiede begrenzen?

Die [Diagnose](direct-local-drift-protocol.md) vergleicht dieselben
Ausgaben mit unterschiedlichen Rechenwegen. Als mögliche Ursache für
die beobachtete Verstärkung prüfen wir die Rückwirkung der bisherigen
Spur s auf ihren Zuwachs. Der Graph, die Lernregel der langfristigen
Verbindungen und der lokale Zeitgeber bleiben identisch.

## Mathematische Bedingung

Sei z(s) = s / (0,001 + |s|). Auf einem einzelnen Kontakt bei gleicher
vorzeichenbehafteter Koaktivität e prüfen wir

    s' = begrenze(s + 0,225 α e · sigmoid(b + g |e| − k e z(s)), −0,9, 0,9)

Für k, α ≥ 0 und |e| ≤ 1 ist der Zuwachs monoton fallend in s.
Seine Lipschitz-Konstante ist höchstens 0,225 α k / 0,004. Ist dieser
Wert höchstens zwei, kann die Differenz der neuen Werte nicht größer
werden als die Differenz der alten. Das garantiert weder Kontraktion
des Graphen noch dieselben Freisetzungszeitpunkte bei kleinen Störungen.

## Auswahl

Wir verwenden die bisherigen Koeffizientenfelder der bestehenden
Schreibregel. b = −0,5, der Koeffizient von |z| ist null, g aus
0, 4, 8 und 12, k = g + d mit d aus 2, 4, 6, 8, 12 und 20.
Für alle 24 Varianten α = 0,032 / k. Die Bedingung gilt mit etwas
Abstand. Ausbildung unverändert mit dem ursprünglichen Profil.
Alle Änderungen gelten allein für den Betrieb.

Sechs Grundgraphen 15954 bis 15959 unter beiden Zuordnungen. Frische
Zufallsfolge wie im [Textbetrieb](direct-local-live-protocol.md).
Zuerst 256 Aufgaben je Variante. Die Aktivitätsbedingung der
[Spurenmessung](direct-local-traces-protocol.md) gilt für jedes der
zwölf Modelle. Mindestens eine Spur mit Betrag 0,01 nach Aufgabe 256
und mindestens ein Schreibversuch ab 0,00001 zwischen Aufgaben 65 und 256.
Nur solche Varianten werden auf 2.048 Aufgaben verlängert. Auswahl nach
Anzahl der in beiden Zuordnungen vollständigen Graphen, korrekten
Antwortpaaren, mittlerem kleinsten Abstand der korrekten Farbe zum
nächsten Ausgang, kleinerem α und kleinerem g. Ein Gleichstand ist ein
Fehler. Bei leerer Auswahl berichten wir das Scheitern und analysieren
die stärkste Variante separat.

## Prüfung auf 15960 bis 15979

Der ausgewählte Kandidat und das Profil 0,13 / −12 / −8 werden auf
20 neuen Grundgraphen über 8.192 Aufgaben pro Zuordnung auf CPU und CUDA
verglichen. Dieselbe Eingabereihenfolge und beide frei erzeugten Tokens
gehen weiter in die Rechnung ein. Größte absolute Logitabweichung bis
einschließlich der ersten unterschiedlichen Wahl pro Sitzung, bei
gleicher Wahl über die gesamte Sitzung. Zusätzlich prüfen wir auf CPU
nach 256 und 8.192 Aufgaben die Beträge und die Schreibversuche.
Mindestens 16 von 20 Grundgraphen müssen alle Ausgaben in beiden
Zuordnungen auf beiden Geräten korrekt erzeugen. Die kurze Aktivitätsprüfung
muss bei allen 40 Modellen gelingen. Wir verlangen für eine Verringerung
der numerischen Empfindlichkeit mindestens zehnfach kleinere maximale
Abweichung pro Graph auf 14 Grundgraphen und höchstens 0,001 maximale
Abweichung auf 16 Grundgraphen, bei jeweils gleicher Wahl auf beiden
Geräten. Wir berichten alle Kriterien getrennt. Auch ein Erfolg würde
den Nutzen der Spuren für die Aufgabe noch offenlassen.
