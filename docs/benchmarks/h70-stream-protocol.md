# H70-B2 · Im Tokenstrom erkennen, wann geschrieben werden soll

Vorabplan nach [B](h70-edge.md), 26. Dezember 2026. Die bisherigen
Kantenspuren bekamen vier vorgegebene Schreibzeitpunkte. Hier wird
die Entscheidung im laufenden Netz aus neuronalen Merkmalen getroffen.

## Aufbau

Dasselbe 128-Neuronen-Modell und derselbe Ausgabekopf wie in B, jeweils
frisch für die Seeds 801, 809, 811, 821, 823, 827, 829, 839, 853 und 857.
Auf den 54 Trainingsbelegungen und vier Rotationen wird ein weiterer
linearer Kopf mit derselben Ridge-Regel trainiert. Er ordnet die
128 Aktivitäten einer von drei Rollen zu. Die Schreibpositionen der
Trainingspaare liefern die Labels für Schlüssel und Wert, der
Schlussmarker die dritte Klasse. Die 387 Parameter bleiben danach fest.
Token-IDs, Positionen, Fülllängen und Ziele sind für diesen Kopf
unzugänglich. Die Symbolmengen der Rollen sind weiterhin disjunkt.

**Paarregel.** Ein Write erfolgt, wenn die vorangegangene Aktivität
als Schlüssel und die aktuelle als Wert erkannt wurden. Der Vergleich
mit der reinen Werterkennung prüft die Bedeutung des Vorgängers.
Die reguläre Retention beträgt 0,9995. Zusätzlich werden Retention 1
und das vollständige Entfernen der Spur verglichen. Als Referenz
erhält ein Arm die tatsächlichen Schreibpositionen.

## Aufgaben

Alle Aufgaben nutzen 1.024 Fülltokens, Füllseeds 901 und 907 und die
bekannten 15 Testbelegungen in 16 Testreihenfolgen. Die letzte Abfrage
erfolgt aus Ruhe. Die aktiven Zustände samt vorherigem Rollenurteil
und vorherigem Merkmalsvektor werden schon nach dem 512. Fülltoken
zurückgesetzt, die Spur bleibt erhalten. Zusätzlich prüfen wir die
Paarregel mit ausschließlich abschließendem Reset.

* **Schlüssel** und **Werte** als homogene Füllstrecken nach den vier
  Paaren. Innerhalb der jeweiligen Symbolklasse wechseln die Tokens.
* **Gemischt** mischt alle sieben Symbole in Siebenerblöcken.
  Wo ein Wert direkt auf einen Schlüssel folgen würde, ersetzt ein
  Marker den Wert. Nur die vier echten Paare bilden gültige Writes.
* **Eingestreut** verwendet dieselben Regeln, verteilt die vier
  Vorgaben aber nach 32, 96, 192 und 320 Fülltokens im Strom.
  An den Übergängen wird ebenfalls jede unbeabsichtigte
  Schlüssel-Wert-Folge ausgeschlossen.
* **Mehrdeutig** verwendet gemischte Blöcke ohne Ersetzung.
  Die Auswertung verlangt die ursprünglichen Werte. Der Füllstrom
  enthält auch gültig aussehende Schreibpaare. Dies ist ein gezielter
  Belastungstest für die Grenze der lokalen Regel.

## Vorab festgelegte Auswertung

Primär zählt der Abruf bei **eingestreuten** Vorgaben mit Paarregel,
langsamer Retention und beiden Resets. Pro Seed werden die beiden
Füllfolgen gleich gewichtet. Die Schreibentscheidung gilt für dieses
Format als ausreichend, wenn in mindestens 8/10 Seeds die beiden
Paarmaße mindestens 20 Prozentpunkte über der gelöschten Kontrolle
und höchstens fünf Punkte unter der vorgegebenen Schreibmaske liegen.
Separat berichten wir den Anteil mit mindestens 90 % auf beiden
Paarmaßen, Schreibtreffer, falsche Schreibvorgänge und den Effekt
des mittleren Resets. Protokollierte Positionen dienen nur der
Messung sowie der expliziten Referenz. Das Grundtraining, der
eingebaute Rollenwechsel und die vorgegebene Anfrage bleiben
Aufgabenhilfen. Der Versuch prüft die Kontrolle des Schreibens
innerhalb einer definierten Grammatik.
