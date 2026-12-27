# Ortsbindung bei vierfacher Übungszeit

Wir verlängern die [Reihenfolgestudie](direct-binding-order.md) auf 6.048 Updates mit je zwölf Beispielen. Das entspricht 216 Durchgängen durch die kurzen Trainingssätze, insgesamt 1.814.400 Zielen und 5.443.200 Vorwärtsschritten. Nach 3.024 und 4.536 Updates wechselt die Phase. Wir behalten die Graphen, 109 direkte Eingänge und Ausgänge, drei Schritte pro Token, das Gewicht acht für beide Lautziele, Netzwerkstart 14701 und Datenstart 14700 bei. Die Reihenfolge der beiden Antwortverben ist über alle Varianten in jedem einzelnen Beispiel identisch. Nur die Reihenfolge der Ortsbeschreibungen kann wechseln.

Für die erste Hälfte nutzen wir die folgenden sechs Programme. Die zweite Hälfte ist in allen Fällen vollständig gemischt und identisch.

* **mixed** zeigt beide Reihenfolgen von Anfang an.
* **gate** nennt immer das Tor zuerst.
* **brook** nennt immer den Bach zuerst.
* **blocks** zeigt 54 Durchgänge Tor zuerst, dann 54 Bach zuerst.
* **alternate** wechselt nach jedem vollständigen Durchgang zwischen Tor und Bach als erstem Ort.
* **fade** beginnt mit 27 Durchgängen Tor zuerst. In den nächsten 54 Durchgängen steigt die Wahrscheinlichkeit für die ursprüngliche gemischte Zeile linear auf eins. Die letzten 27 Durchgänge der ersten Hälfte sind vollständig gemischt.

Die Bedingungen mixed, blocks und alternate enthalten bei unterschiedlicher Übungsfolge exakt dieselben Trainingssätze gleich oft. Gate und brook verändern die Häufigkeit beider Reihenfolgen spiegelbildlich. Bei fade zählen wir die Exposition nach. Es wird keine Zielinformation während der freien Ausgabe vorgegeben.

Wir messen die vollständigen Antwortpaare auf den 48 unbekannten Validierungsfällen, danach die vollständigen Einzelantworten und zuletzt die Verb-NLL. Die 24 Gruppen für beide Ortsreihenfolgen und beide Fragen sind eine strengere Diagnose. Ab 34 erfolgreichen Fragepaaren von 48 wiederholen wir die beste Variante und mixed unter den Initialisierungen 14702 und 14703. Der getrennte Testsatz bleibt bis zum Erreichen dieser Grenze auf allen drei Starts geschlossen. Die Laufzeit und der höchste Prozessspeicher werden je Versuch dokumentiert.
