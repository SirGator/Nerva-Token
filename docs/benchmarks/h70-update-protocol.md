# H70-E · Eine Zuordnung gezielt ändern

Vorabplan nach dem schlechteren Abruf spät präsentierter Inhalte in D.
Die vier Koeffizienten (−3, 12, 0, 8) und die Trainingsvorschrift der
Leseköpfe bleiben eingefroren. Das Gatter erhält kein zusätzliches Signal.

## Eingriff

Wir verwenden die zehn Testgraphen, 15 Belegungen, 16 Reihenfolgen und
vier Abfragen aus C. Nach den vier Paaren folgen 0, 16 oder 64 Tokens.
Nur Schlüsselsymbole werden in zufällig permutierten Viererblöcken
angeboten (SplitMix64, Füllseeds 911 und 919). So enthält die Ablenkung
kein gültiges Schlüssel-Wert-Paar. Alle Längen nutzen dieselben Präfixe.

Für jeden der vier Schlüssel verzweigen wir aus demselben Zustand.
Ein Zweig prüft den Stand vor der Änderung. In zwei weiteren Zweigen
folgen derselbe Schlüssel und jeweils einer der beiden anderen Werte.
Die letzte Zuordnung gilt. Jeder Zweig verarbeitet den Schlussmarker
und beantwortet danach aus Ruhe alle vier Anfragen. Die Verzweigung
dient ausschließlich dem Vergleich. Das Netz verarbeitet je Zweig
einen fortlaufenden Strom ohne Rollenlabels oder Zeitangaben.

* Fixed, Learned und ActivityOnly verwenden die Regeln und Leseköpfe
  aus D. Kein Kopf wurde auf diese Änderung trainiert.
* Erased verwendet den Learned-Kopf mit gelöschter Spur beim Abruf.
* Der Test hält die ursprünglichen Belegungen und Schreibreihenfolgen
  vom Training getrennt. Geänderte Zielbelegungen können mit Belegungen
  des Kopftrainings übereinstimmen.

## Zähler und Entscheidung

Pro Graph, Länge, Füllfolge und Arm gibt es 960 Kombinationen aus
Präfix und zu änderndem Schlüssel. Innerhalb jedes Präfixes teilen
sich vier Kombinationen dieselbe Vorabfrage. Beide Füllfolgen sind
bei Länge null gleich. Wir werten die zehn Graphen als Replikate.

| Zähler | Bedeutung | Nenner |
|---|---|---:|
| before_all | Vor der Änderung sind alle vier Antworten richtig | 960 |
| update_correct | Neue Antwort richtig | 1.920 |
| old_recalled | Alter Wert statt neuem ausgegeben | 1.920 |
| unchanged_correct | Unveränderte Antworten richtig | 5.760 |
| paired_update | Beide alternativen neuen Werte richtig | 960 |
| paired_preserved | Alle sechs unveränderten Antworten richtig | 960 |
| paired_all | Beide neuen und alle sechs übrigen Antworten richtig | 960 |
| before_and_after | Zusätzlich stimmen alle vier ursprünglichen Antworten | 960 |

Der primäre Anteil ist before_and_after geteilt durch **alle** 960
Kombinationen. Damit kann ein Modell, das vorab nur selten alle vier
Inhalte erkennt, keine hohe Gesamtquote durch Auswahl der einfachen
Fälle erreichen. Ergänzend berichten wir die Quote unter den anfangs
vollständig korrekten Fällen.

1. Sofortige Revision gilt bei mindestens 50 % primärem Anteil mit
   Learned und leerer Füllstrecke als gelungen.
2. Nach 16 Fülltokens verlangen wir mit Learned mindestens zehn
   Prozentpunkte Vorsprung beim primären Anteil gegenüber jeweils
   Fixed und ActivityOnly.

Jeweils müssen mindestens acht von zehn Graphen das Kriterium nach
Mittelung der beiden Füllfolgen erreichen. Die Länge 64 ist explorativ.
Der Versuch prüft die unveränderte Übertragung der Abrufregel auf
gezielte Revision. Ein Misserfolg kann auch am Lesekopf liegen.
