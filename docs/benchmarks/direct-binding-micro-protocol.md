# Welche Teilfunktion lernt die direkte Tokenausgabe?

In den bisherigen Vierergruppen mussten zwölf bekannte Tiere mit wechselnden Orten und Satzrahmen verbunden werden. Wir reduzieren die Aufgabe auf die erste Antwort zu Hund und Kater im Trainingssplit. Dies ist ein Test auf Anpassung an wenige Beispiele. Er verwendet keine Tierpaare der Auswahl- oder Testreihe.

„Am Tor steht ein Hund. Am Bach steht ein Kater. Vom Tor her …“ erwartet „bellt“. Wir kreuzen drei Veränderungen. Bit 0 vertauscht die Tiere an den Orten, Bit 1 tauscht den zuerst erfragten Ort, Bit 2 die Reihenfolge der beiden Eingangssätze. Die gesamte Zielmenge besteht aus acht Zeilen. Die Verben beider Einleitungen lauten „steht“.

| Arm | Zeilen | Erforderliche Unterscheidung |
|---|---|---|
| cue | 0, 2 | Bei gleicher Vorgeschichte das letzte Ortswort unterscheiden |
| memory | 0, 1 | Bei gleicher Frage die Tierreihenfolge unterscheiden |
| select | 0, 1, 2, 3 | Je nach Frage ein anderes Tier der Vorgeschichte verwenden |
| cross | 0, 2, 5, 7 | Die Tiere in derselben Reihenfolge mit vertauschten Orten verbinden |
| both | 0 bis 7 | Beide Satzreihenfolgen mit beiden Tierzuordnungen verwenden |

Alle 109 Ausgänge bleiben Konkurrenten. 512 Updates mit je vier Zeilen, 1.000 Zellen, 16.000 Synapsen, drei Schritte, identischer Start 14701. Zwei Zeilen werden im Batch verdoppelt, bei acht Zeilen wechseln die beiden Vierergruppen. Die Lernratenphasen wechseln nach 256 und 384 Schritten. Die Hauptbedingung konzentriert alle Gewichte auf das erste Tierverb. Eine Kontrolle verwendet die vollständige kurze Fortsetzung mit achtfachem Gewicht beider Verben wie zuvor. Der Aufwand der beiden Längen ist unterschiedlich und wird ausgewiesen.

Primär prüfen wir, ob im jeweiligen Trainingssatz jedes richtige erste Verb strikt vor allen Alternativen steht. Zusätzlich erfassen wir die kleinste Logitdifferenz, die mittlere verbbezogene negative Log-Wahrscheinlichkeit, den Effekt ausgeschalteter Spurenschreibvorgänge sowie die Übertragung auf die übrigen Zeilen und auf denselben Inhalt mit sechs Zwischentokens. Das Erreichen aller acht Entscheidungen im Training zeigt die Darstellbarkeit dieser begrenzten Aufgabe. Es genügt nicht zum Nachweis einer allgemeinen Ortsbindung.
