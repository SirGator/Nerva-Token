# Kann die Entwicklung ohne I-Projektion zur Ausgabe auskommen?

Die [akute I-Sperre](direct-local-current.md) erhöht nach dem Training
die NLL um 0,02877 Nats auf jedem vierten Block. In den tanh-Zellen
können auch E-Kontakte negative Ströme liefern. Wir prüfen die
Kompensation bei gleichem Lernbudget und halten alle inneren
Verbindungen einschließlich der I-Quellen im Kern unverändert.

## Gepaarte Eingriffe vor der gemeinsamen Lernphase

Die [acht bereits geprüften Graphen](direct-local-polarity-books.md)
16418 bis 16425 liefern pro Empfänger die exakt gleiche lokale
Entwicklung über die ersten 80 Fenster. Wir übernehmen daraus allein
die Struktur. Alle behaltenen und ergänzten Ausgangskontakte starten
mit Gewicht null. Im anschließenden Training über 944 Fenster dürfen
sich die gleichen Parametergruppen wie zuvor anpassen. Es gibt keine
neue Lernratenwahl oder Bewertung zur Auswahl eines Checkpoints.

1. Unveränderte lokale E- und I-Partner aus dem vorigen Lauf.
2. Weglassen aller I-Kontakte vom Kern zu den Ausgaben.
3. Ersetzen derselben I-Kontakte durch bisher unverbundene,
   zufällig gezogene E-Quellen pro Empfänger. Anzahl und Empfänger
   stimmen mit 1 überein.
4. Entfernen ebenso vieler zufällig gezogener E-Kontakte je
   Empfänger wie in 2 I-Kontakte entfernt wurden.

Die Kontrollläufe 2 und 4 haben weniger Parameter als 1 und 3.
Wir prüfen sämtliche Quelllisten, Empfänger und Startgewichte.
Ein Wiederholungslauf von 1 auf dem ersten Graphen muss dasselbe
Modell und dieselben Ergebnisse liefern, bevor wir die früheren
Referenzwerte für die anderen sieben übernehmen.

## Maßstab

Paarweise Differenz der abschließenden NLL auf allen je 512
Blöcken der vier bereits geprüften Bücher pg1497, pg3207, pg1232,
pg5827. Das ist eine Diagnose auf bekannten Graphen und Texten.
Primär betrachten wir 2 und 3 jeweils gegenüber 1, zusätzlich
2 gegenüber 4. Wir nennen einen Nachteil belastbar in dieser
Reihe bei mindestens 0,005 Nats und positiver Differenz auf
mindestens sechs der acht Graphen und drei der vier Bücher.
Entsprechend gilt das spiegelbildlich für einen Vorteil.

Eine praktische Kompensation bei dieser Trainingsmenge erfordert
für die jeweilige Variante einen Mehrverlust unter 0,005 Nats
im Mittel, getrennt auf mindestens sechs Graphen und drei Büchern
sowie einen mittleren Rückgang der Trefferquote um höchstens
0,25 Prozentpunkte. Das ist eine deskriptive Entscheidungsregel.
Wir melden Verläufe, Trefferquoten, Leistungen ohne kurzfristige
Schreibvorgänge, Ressourcen und alle verfehlten Kriterien.
