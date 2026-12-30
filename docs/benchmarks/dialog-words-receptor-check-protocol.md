# Prüfplan für das Zusammenspiel aus Vorreiz, langsamem Zustand und Rückweg

Wir wiederholen die günstigste Konfiguration des
[Vorversuchs](dialog-words-receptor-feedback.md) an 20 neuen
Startwerten 16868–16887. Jeder bestimmt den Graphen, die Reihenfolge
und die Umbenennung der sechs Buchstaben. Pro Start gelten dieselben
18 Trainingsnamen und zwölf neuen Testnamen in allen acht Gruppen.

Wir kombinieren die drei Faktoren vollständig. Ein neutraler Anfangsreiz
über `|` oder ein Takt Stille. Ein langsamer Zustand mit Kopplung −0,75
oder kein langsamer Zustand. Eine oder null Rückverbindungen pro
Eingang bei festem Gesamtbudget. Jeweils 54 Neuronen, 945 Synapsen,
2.448 Updates zu 24 Beispielen, gleiche Reizdauer, gleiche Übungszeit
und gleiche 117.504 Zielzeichen. S vor dem gemeinsamen Vorlauf
und D vor dem Fragezeichen nehmen je 0, 1, 2 Takte an.

Der Hauptmesswert ist die Zahl vollständiger Namen nach der letzten
Epoche. Pro Name müssen alle zwölf Vergleiche bei sämtlichen neun
Zeitkombinationen mit genau zwei frei erzeugten Zeichen gelingen.
Gezählt wird je Start und anschließend über 240 Namen.

1. Hauptvergleich mit allen drei Faktoren gegen den Wegfall der
   Rückverbindungen.
2. Zusatzvergleiche gegen den Ersatz des Vorreizes durch Stille und
   den Wegfall des langsamen Zustands, jeweils einzeln.

Für jeden Vergleich werden ein Zuwachs von mindestens 36 Namen
und ein Vorteil in mindestens zwölf Starts gefordert. Ein gesondertes
Ziel ist, dass mindestens 16 Netze je mindestens sechs ihrer zwölf
Namen beherrschen. Erweiterte Zeiten sowie das Entfernen des Reizes
am fertigen Netz sind Diagnosen. Die Ergebnisse können die Wirkung
auf das Lernen prüfen. Ein zusätzlicher Nutzen in offenem Dialog
wird damit noch nicht getestet.

[Programm](tools/dialog_word_receptor_check.py)
