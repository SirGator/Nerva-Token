# Kann die Zelle den fehlenden Mittelwert selbst lernen?

Die [lokale Kontaktbildung](direct-local-pairing.md) erfasst Unterschiede
zwischen Tieren. In 319 von 320 Fällen erscheint ein Verb bereits vor
„können“. Die zentrierte Regel ignoriert einen konstanten Unterschied
zwischen späterem Reiz und aktueller Antwort. Wir untersuchen die
fehlende Komponente am selben Empfänger.

## Eingriff

Aufgabe, Graph, mögliche Quellen, Spuren, Lernfenster und Kontaktregel
bleiben beim ausgewählten Stand von 256 Durchgängen, Faktor 3 und
Kontaktrate 0,003. Alle 18 Ausgabeneuronen starten mit Grundstrom null.
Nach jedem Fenster von 24 Beobachtungen darf jede dieser Zellen ihren
schon im Framework vorgesehenen intrinsischen Grundstrom anpassen.

    b' = clip(b + 0,1 · (a · Mittel(z) − Mittel(f)), −0,5, +0,5)

f ist die Zellantwort im letzten Schritt des aktuellen Wortes, z die
Antwort des zugehörigen Eingangs beim Folgewort. Die Kontakte erhalten
weiterhin die unveränderte Differenz z − f und beobachten denselben
Durchgang. Der gelernte Grundstrom wirkt vor der Aktivierungsfunktion
bei jedem physischen Schritt, einschließlich der Rückwirkung ins Netz.
Bei der Generierung stehen alle langfristigen Parameter fest.

## Auswahl und getrennte Prüfung

Auf 15626 bis 15630 prüfen wir beide Wörterbücher und die gemeinsamen
Faktoren a in {0, 0,025, 0,05, 0,1, 0,2, 0,4, 1}. Das feste
Vergleichsmodell hat Grundstrom null. Bei a gleich null darf die Zelle
ihre eigene mittlere Aktivität auf null zurückführen. Vorrang hat die
Anzahl vollständig freier Satzenden **ab Tier in beiden Wörterbüchern**,
danach die entsprechende Anzahl ab Modalverb, dann alle einzeln freien
Satzenden ab Tier, der geringere mittlere Verbverlust und der kleinere
Faktor. Wir wählen unter den sieben anpassenden Einstellungen.

Auf den neuen Graphen 15631 bis 15650 gilt als Ziel für beide
Wörterbücher zusammen mindestens 128 von 160 vollständige Antworten
ab Tier. Der Vorsprung gegenüber festem Grundstrom und zufälliger
Quellwahl soll jeweils mindestens 40 betragen. Zusätzlich prüfen wir
die Rotation der späteren Antwort zwischen Sätzen, die Sperre der neuen
erregenden bzw. hemmenden Verbindungen, Abschalten des gelernten
Grundstroms nach dem Lernen sowie den Verzicht auf neue Kurzzeitspuren.
Die sprachliche Übertragbarkeit bleibt eine eigenständige Frage.
