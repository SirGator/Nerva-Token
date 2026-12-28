# Nützt die mittlere Abweichung bei der Quellwahl?

Für gemessene Aktivität x und gekoppelte Antwortänderung r
verwenden wir die [in Lean hergeleitete Regel](https://github.com/SirGator/NERVA_Math/blob/97b15fd/docs/recruitment-level.md).
Beim Bilden eines Kontakts vergleichen wir lokal vorhandene Quellen
der Polarität p mit der Punktzahl

    p (Cov(x,r) + a Mittel(x) Mittel(r)) / √(Var(x) + a Mittel(x)² + ε).

Alles andere bleibt unverändert. Insbesondere behalten die späteren
Anpassungen der Stärken und Zellgrundströme ihre bisherigen Regeln.
Die Wahl kennt weder Wortrolle noch gewünschte Polarität. Pro
Gelegenheit wächst höchstens eine Verbindung je Empfänger.

## Auswahl

16312 bis 16317, zwei Wörterbücher. 256 Epochen mit mix2 und drei
Schritten je Wort bei gleichmäßiger Verstärkung und im steilen Profil
3/1/17/1/1/1. Parameter a aus 0, 1/256, 1/64, 1/32, 1/16, 1/8, 1/4,
1/2 und 1. Wie in der [Startprüfung](direct-local-onset.md) nur
geübte Paare. Wir wählen unter positiven Werten nach dem Minimum
der vier Quoten, dann ihrem Mittel, der Anzahl fehlerfreier Graphen,
kleinerem a und bei Gleichstand dem gleichmäßigen Profil.

## Unabhängige Prüfung

16318 bis 16337, beide Profile mit dem gewählten a und mit a = 0.
Die Auswertung mit ungeübten Paaren folgt der Startprüfung.
Ziel gegen a = 0 im gleichen Profil mindestens zehn Prozentpunkte
Verbesserung der kleinsten Quote, höheres Mittel auf 14 Grundgraphen
und maximal zwei Prozentpunkte Rückgang in einer einzelnen Aufgabe.
Für Sprachqualität in der kleinen Welt mindestens 95 % in jeder
der vier Aufgaben. Wir berichten die Anzahl hemmender Kontakte
und prüfen separat den Beitrag gegenüber Zufallsquellen mit gleichem
Vorzeichen und Zeitpunkt, vier Vertauschungen hemmender Quellen und
fehlenden Kurzzeitschreibvorgängen im Einsatz. Jeweils mindestens
512 zusätzliche korrekte Sätze in den beiden Strömen zusammen und
14 positive Grundgraphen. Dazu Sperren der neu entstandenen E und I.
