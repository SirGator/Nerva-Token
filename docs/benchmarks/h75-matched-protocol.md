# H75–H81 · Zusatzkontrolle für die tatsächlich geschriebene Menge

Die [Hauptmessung](h75-protocol.md) verglich die absoluten Änderungen
gegenüber reinem Zerfall nach Begrenzung der Spur. Im Vergleich C/B
lag die Abweichung nach 64 gemischten Fülltokens bei allen zehn Graphen
innerhalb von 10 %, bei periodischer Ablenkung bei vier Graphen und bei
den vier Modell-Buch-Kombinationen in keinem Fall. Die 128 Eingaben zur
Kalibrierung begannen jeweils im Ruhezustand. Die Sprachmessung beginnt
erst nach 256 Eingaben und die Gedächtnisaufgabe enthält lange Abschnitte
mit ausschließlich Schlüsseln.

Dieser Zusatzversuch entsteht **nach** Sichtung der Ergebnisse. Wir prüfen,
ob eine an die Vorgeschichte angepasste Kalibrierung die Abweichung verringert
und ob sich die Effekte unter dieser Kontrolle wiederholen. Die ursprüngliche
Entscheidung bleibt erhalten. Alle sechs Verfahren werden noch einmal mit
den identischen Testfällen und den Kriterien des Hauptversuchs geprüft.

- **Gedächtnis.** Die zwölf Kalibrierbelegungen werden jeweils in einem
  eigenen Durchlauf präsentiert. Es folgen 64 Schlüssel und eine Abfrage
  mit Marker. Wir messen je eine gemischte und eine periodische Folge
  pro Belegung. Die Kalibrierung nutzt die Seeds 10302 und 10303 für diese
  Folgen, im Test bleiben es 10200 und 10201. Wir gewichten die beiden
  Ablenkungsarten bei der Anpassung gleich. Pro Graph und Reizform bleibt
  ein gemeinsamer Skalar für alle Testfälle und Längen fest. Der Lesekopf
  wird nach derselben Vorschrift neu trainiert.
- **Sprache.** Die ersten 256 Eingaben ab Token 512 bilden den Vorlauf.
  Nur die folgenden 128 tragen zur Anpassung bei. Das Fenster bleibt
  von allen vier Testpassagen getrennt.

Ausgehend von $1/K$ teilen wir den Faktor sechsmal durch das mittlere
Verhältnis der Schreibmenge zur jeweils passenden Referenz, höchstens bis
zum Faktor 1. Wir verwenden weder Zielantworten noch Testaktivitäten.
Die Beobachtungsschwelle für F ist wieder der Median der Änderungen zum
vorletzten Schritt in den ausgewerteten Kalibrierereignissen von C.
Das Verfahren setzt keine Linearität der realisierten Schreibmenge voraus.
Ob die gewünschte Übereinstimmung gelingt, entscheidet die Messung im Test.
