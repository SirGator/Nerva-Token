# Welche Anweisungen sollte man zuerst miteinander vergleichen?

Vor dem ersten neuen Lauf. [Childers und Kollegen](https://pubmed.ncbi.nlm.nih.gov/27092030/) untersuchten, wie sich anfänglich ähnliche Beispiele auf das Lernen neuer Verben bei Kindern auswirken. Wir übernehmen die Frage nach der Reihenfolge von Vergleichen für ein künstliches Netz. Der Versuch prüft ausdrücklich die Übertragung bekannter Wörter auf neue Anweisungen.

## Was bleibt gleich?

Alle 28 Netze verwenden die Bedingungen von [fast-bridge](dialog-words-rule-combinations-protocol.md). Pro Start bleiben alle 51.840 Trainingszeilen in **derselben Reihenfolge**, einschließlich der Wortpaare, Anweisungen und Antworten. 86 Eingangs- und 86 Ausgangsneuronen, 32 innere Zellen am Anfang, dreiphasige Entwicklung, zwei Schritte pro Token und ein freier Schritt vor jeder Antwort. 2.160 Updates zu je 24 Aufgaben, 725.760 Übergänge, 103.680 reguläre Zielgewichte und 19.440 zusätzliche Gewichtseinheiten auf dem ersten Antworttoken. Derselbe Programmstand und dieselben Lernparameter gelten in allen sieben Bedingungen. Die vier bekannten Entwicklungsstarts 16530 bis 16533 dienen zur Auswahl einer weiter zu prüfenden Hypothese.

Die zwölf geübten Anweisungen variieren nur in Verb und Positionswort. Bei jedem Besuch eines Wortpaares üben wir acht Anweisungen in vier Vergleichspaaren. Die übrigen vier geübten Formulierungen kommen beim nächsten Besuch zum Zug. In einem Vergleich geht es stets um dieselben beiden Inhaltswörter. Die eine Formulierung fordert das erste, die andere das zweite Wort an. Sind beide Inhalte gleich, entfällt der zusätzliche Verlust. Die [Paarungsoption](../neural-dialog.md#vergleichspartner-wechseln-und-die-datenreihenfolge-beibehalten) ändert nur die Partner im zusätzlichen Verlust. Bei der Inferenz verarbeitet der direkte Graph jede Frage allein.

## Ein oder zwei geänderte Wörter

* Bei `near` wechselt pro Vergleich nur ein Wort. Abwechselnd ändert sich das Verb oder das Positionswort.
* Bei `far` wechseln beide Wörter. Eines ändert zugleich seine Bedeutung, das andere wird durch ein gleichbedeutendes Wort ersetzt.
* Zwei weitere Kontrollen `verb` und `rank` wechseln immer nur das jeweils genannte Merkmal.

Ein Durchgang über alle 24 Wortpaare dauert acht Updates. Je Vergleichsart verwenden wir zwei aufeinanderfolgende Durchgänge, damit sämtliche geübten Anweisungen vorkommen. Für die drei Hauptläufe werden 176 Durchgänge mit denselben Aufgabenpaaren verschieden angeordnet. In `progressive` stehen zuerst 88 Durchgänge mit einem Unterschied, dann 88 mit zwei Unterschieden. `reverse` kehrt das um. `interleaved` wechselt nach jeweils vier Durchgängen. In allen drei Fällen folgen 94 identische gemischte Durchgänge. Der Prüfer zählt die vollständigen verglichenen Fragetexte und Zielantworten einschließlich aller Wiederholungen. Die drei Häufigkeitstabellen müssen identisch sein.

## Vorab festgelegter Maßstab

Wir messen am Ende zwölf neue gerichtete Wortpaare je Start. Eine Gruppe erfordert **alle 16 Antworten einschließlich Punkt**, also die zwölf geübten und vier ausgesparten Anweisungen. Eine Antwort aus einem fremden Vergleichslauf steht dem Netz nie zur Verfügung.

Für einen positiven Pilotversuch muss `progressive` mindestens 32 von 48 Gruppen vollständig lösen und auf den zwölf bekannten Anweisungen mindestens 36 von 48 erreichen. Wir verlangen mindestens zwölf zusätzliche vollständige Gruppen gegenüber `reverse` mit einem strikten Vorteil in mindestens drei der vier Starts. Außerdem muss `progressive` mindestens so viele Gruppen wie `interleaved` lösen. Die vier übrigen Bedingungen und die Zwischenstände dienen zur Diagnose. Ein einzelnes gutes Netz ersetzt diese Prüfung nicht.

[Training und Auswertung](tools/dialog_word_rule_alignment.py) · [Daten- und Paarungskontrollen](tools/test_dialog_word_rule_alignment.py)
