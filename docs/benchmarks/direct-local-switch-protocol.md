# Zwei gemeinsam notwendige Hinweise im lokalen Tokenmodell

Im [Tiersatz](direct-local-spacing.md) genügt eine gleichbleibende
Tier-Verb-Zuordnung. Jetzt verwenden wir fünf direkte Ein- und Ausgänge
für weiß, schwarz, gleich, anders und den Punkt. Die ersten beiden
Ereignisse sind eine Farbe und eine Anweisung. Die folgenden beiden
muss das Netz frei erzeugen. Das System sieht im Training alle vier
Eingaben. Diese Studie prüft die grundsätzliche Lernbarkeit der
Wechselwirkung. Sie enthält keine unbekannten Kombinationen.

| Eingabe | Folge bei Zuordnung 0 | Folge bei Zuordnung 1 |
|---|---|---|
| weiß gleich | weiß . | schwarz . |
| weiß anders | schwarz . | weiß . |
| schwarz gleich | schwarz . | weiß . |
| schwarz anders | weiß . | schwarz . |

Je Graph lernen zwei getrennte Kopien mit vertauschten Bedeutungen.
Die Wortnamen sind nur für Menschen sichtbar. Das Modell sieht
die zeitliche Folge vier direkter Reize. Ein Farbtoken hat am Anfang
und am Ende dieselbe Identität. Eine neue Sitzung beginnt zwischen
unabhängigen Sätzen. Innerhalb jedes Satzes bleibt der Zustand erhalten.

## Unveränderte Regel

256 Zellen, zunächst alle eingehenden Kontakte zu fünf Ausgängen
entfernt. Als mögliche neue Quellen werden alle 246 inneren Zellen
zugelassen. Höchstens 16 neue Kontakte pro Ausgang. Drei Ticks pro
Ereignis. Die [zuletzt gewählte Einstellung](direct-local-spacing-protocol.md)
bleibt fest. Abstand 4, c = 1, a = 0,5, Rate 0,003, 256 Durchgänge
mit je zwölf Übergängen. Weder die Wachstumsentscheidung noch die
Gewichtsänderung sieht Klassen, Satzpositionen oder den Erfolg.

Wir verwenden 20 neue Starts 15746 bis 15765. Das Hauptkriterium sind
mindestens 16 Graphen, die beide Zuordnungen in sämtlichen vier Fällen
mit freier Rückgabe der Antwort und folgendem Punkt lösen. Mindestens
zwölf Graphen mehr als bei zufälliger Quellwahl mit gleichem Empfänger,
Vorzeichen und Entstehungszeitpunkt. Wir wiederholen die Eingriffe in
erregende und hemmende Kontakte, vier I-Vertauschungen, Sperre neuer
Kurzzeitspuren und Entfernen der gelernten Grundströme im Test.
Für eine spezifische Rolle der I-Quellen fordern wir gegenüber dem
Mittel der vier Permutationen einen Vorteil von mindestens 0,03
bei der mittleren Wahrscheinlichkeit beider richtigen Folgetokens und
mindestens 14 siegreiche Graphen. Temperaturfaktor durchgehend 0,09375.

## Nichtadditive Antwort

Nach den beiden Eingaben messen wir die Differenz d der Logits für
weiß und schwarz. Für Zuordnung 0 ist die gemischte Komponente
(d₀₀ + d₁₁ − d₀₁ − d₁₀)/4, für Zuordnung 1 mit umgekehrtem Zeichen.
Bei einer additiven Zerlegung nach Farbe und Anweisung ist dieser
Wert null. Vier strikt richtige Farbentscheidungen mit minimalem
Vorsprung m gegenüber der anderen Farbe verlangen einen Wert von
mindestens m. Wir messen das Vorzeichen, die Größe und den schlechtesten
Einzelfall. Alle fünf Ausgänge bleiben entscheidungsberechtigt.
