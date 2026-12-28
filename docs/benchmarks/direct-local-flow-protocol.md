# Welche Signale machen die erste Antwort unabhängig vom vorherigen Satz?

Im [Startversuch](direct-local-onset-protocol.md) bewirkt häufigeres
Zurücksetzen beim Lernen einen Zielkonflikt zwischen zwei Einsatzarten.
Wir testen, ob das Verhältnis von gegenwärtigem Eingangsreiz,
innerer Weiterleitung und Rückwirkung der Ausgänge diesen Konflikt
verschieben kann.

## Vorhandene Mechanismen

Alle Bedingungen nutzen die 21 festen Wortpaare aus Rezeptor und
Ausgabezelle. Dasselbe 256-Zellen-Netz, 16 mögliche neue Kontakte pro
Ausgang, alle 214 inneren Zellen als Kandidaten, drei Ticks je Wort,
gleiche Anzahl und Reihenfolge der 24.576 Wortreize. Die
Kopplungsstärke in der lokalen Regel bleibt bei 1, der Zielwertfaktor
der intrinsischen Ströme bei 0,5. Wir übernehmen die beiden
Ausbildungspläne mit 24er-Gruppen oder der rotierenden Mischung mit
zwei Einzelgruppenepochen in acht. Beide mit der früheren Schreibregel
beim Lernen und signed im Betrieb. Wir kreuzen fünf binäre Faktoren
auf jedem der beiden Pläne.

| Faktor | Werte |
|---|---|
| Gewichtsfaktor ab Eingangsneuronen | 3, 17 |
| Ab erregenden inneren Zellen | 1, 3 |
| Ab hemmenden inneren Zellen | 3, 17 |
| Rückwirkung ab Ausgabezellen | 1, 3 |
| Übertragung und Lernsignal | Bisherige weiche Freisetzung mit Rohaktivität oder steilere Freisetzung mit freigesetzter Aktivität |

Die Gewichtsfaktoren beziehen sich auf bestehende Synapsen vor dem
ersten Stimulus, immer nach der Quelle. Neu gebildete Synapsen an
den Ausgängen starten aus null. Für die letzte Zeile ist die
freigesetzte Aktivität x · sigmoid(b + kx), mit (0, 0,5) oder
(−2, 16). Das sind zwei gekoppelte Änderungen. Wir trennen sie im
Bestätigungsversuch.

## Auswahl und unabhängige Prüfung

16138 bis 16143, beide Verbzuordnungen, 64 Profile. Wie zuvor vier
getrennte Trefferquoten aus Ruhe und im Strom ab Tiername oder
ab Tier und erstem geübtem Modalverb. Die gemischte Sitzung dient nur
zur Beobachtung. Wir wählen die höchste Mindestquote, dann die mittlere
Quote und die Zahl vollständig richtiger Grundgraphen. Bei Gleichstand
gewinnt das alphabetisch erste Profil.

16144 bis 16163, beide Zuordnungen. Jetzt ausschließlich zurückgehaltene
Modalpaare bei allen vorgegebenen Modalverben. Die Qualitätsgrenze
bleibt 95 % in jedem der vier Maße. Primärer Vergleich ist die
ursprüngliche einheitliche Verstärkung 3 im gleichen Ausbildungsplan
mit bisheriger Freisetzung und Rohaktivität. Wir verlangen mindestens
zehn Prozentpunkte Gewinn im schwächsten Maß der Gesamtauswertung,
mehr richtige Antworten im ungewichteten Mittel der vier Quoten auf
mindestens 14 Grundgraphen und höchstens zwei Prozentpunkte Rückgang
in jedem einzelnen Maß.

Wir stellen zusätzlich jede der vier regionalen Verstärkungen einzeln
auf die andere Stufe. Die vier Kombinationen beider Freisetzungen und
beider Lernsignale werden am gewählten Profil separat geprüft. Außerdem
der Gegenplan mit identischen Zellwerten und die beiden bisherigen
Profile mit gleichmäßiger Verstärkung. Doppelte Bedingungen laufen nur
einmal. Die Kontrollen für E, I, vier I-Vertauschungen, unterbundenes
Schreiben und synchrone Zufallswahl bei gleichem Vorzeichen bleiben
mit den Kriterien aus dem Startversuch erhalten. Ergebnisse gelten
für feste Polung und Ausbildung der Verbindungen zu den Ausgabezellen.
