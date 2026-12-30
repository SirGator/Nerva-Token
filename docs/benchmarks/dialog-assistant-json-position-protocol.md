# Welche Stellung der JSON-Anweisung gelingt?

Im [ersten Klammervergleich](dialog-assistant-json-signal-protocol.md)
scheitern alle vier Netze an allen 96 neuen Formulierungen bereits
bei der ersten Wahl. Die Eingabe wechselt zugleich Länge, Position
und Wortlaut mehrerer Bestandteile. Wir verschieben jetzt nur den
ganzen Satz, der das Ausgabeformat nennt. Die trainierten Parameter
bleiben eingefroren.

## Gleicher Inhalt in beiden Stellungen

Die Prüfungen verwenden dieselben 96 Inhalte und Formatvorgaben wie
der [gemeinsame Dialogtest](dialog-assistant-transfer-protocol.md).
Zu jedem Array gehört ein Objekt mit übereinstimmendem Namen und
derselben Zahl. Beispielhaft für das Array verwenden wir diese drei
Aufträge.

* `Array aus Name und Zahl für Lina und 1.`
* `Erstelle ein Array aus Name und Zahl für Lina mit der Nummer 1.`
* `Ich brauche für Lina mit der Nummer 1 ein Array aus Name und Zahl.`

Die Bitte um das Format steht davor oder danach. Die beiden Sätze
sind immer durch ein einzelnes Leerzeichen getrennt. Es gibt fünf
Bitten.

* `Nur JSON.`
* `Bitte nur JSON.`
* `Bitte nur gültiges JSON.`
* `Gib nur JSON zurück.`
* `Antworte ausschließlich mit JSON.`

Wir prüfen pro Paar die exakte Umordnung der Tokenfolgen. Als weitere
Kontrolle verwenden wir jeden Auftrag allein. Alle Aufgaben behalten
das gleiche Ziel. Ohne die Bitte um JSON fehlt eine explizite Vorgabe
zur Schreibweise, daher sind diese Fragen lediglich eine Diagnose.
Die dritte Bitte nach dem letzten Auftrag muss die umformulierte
Prüfung vollständig reproduzieren. Die frühere Prüfung verwendet
acht verschiedene Satzmuster. Wir spielen diese 96 Fragen separat
wieder und prüfen auch bei den identischen Fragen der ersten Bitte
vor dem ersten Auftrag die Gleichheit der freien Ausgaben.

## Hauptvergleich

Wir betrachten zuerst `feedback2` und die neue Formulierung
`Ich brauche …` mit `Bitte nur gültiges JSON.`. Wie viele von 48
Auftragspaaren beginnen nach dem Verschieben der Bitte **bei beiden
Formaten** mit der jeweils richtigen Klammer? Als deutlichen
Positionshinweis verlangen wir 24 zusätzliche Paare. Wir zählen auch
den exakten Aufgabenerfolg mit Stoppsignal, die Übereinstimmung von
Struktur, Name und Zahl sowie den Wechsel zu einem falschen Format.
Die anderen Bitten, Aufträge und Graphen dienen der Einordnung.
Diese Eingriffe betreffen die Reihenfolge der beiden Sätze und
damit auch die Abstände der einzelnen Angaben zur Antwort.
Sie erlauben keine Aussage über allgemeines Sprachverständnis.
