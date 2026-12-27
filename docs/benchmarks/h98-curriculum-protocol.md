# H98 · Wann soll das Tierverb im Mittelpunkt stehen?

Festlegung vor der Messung. Wir verschieben bei gleichem Gesamtgewicht
den Zeitpunkt, an dem das Tierverb den größten Teil des Verlusts trägt.
Fast sagt jedes Ziel mit seinem nativen Kopf über alle 135 Tokens
voraus. In jedem Batch durchlaufen alle vier Geschichten ihre
vollständigen 22 Eingabeschritte. Wir verwenden ausschließlich die
gewichtete Kreuzentropie für das nächste Token.

| Bedingung | Updates 1–512, Verb / jedes andere Ziel | Updates 513–1.024, Verb / jedes andere Ziel |
|---|---:|---:|
| Constant, H95 | 32 / 1 | 32 / 1 |
| Early | 53 / 0 | 11 / 2 |
| Late | 11 / 2 | 53 / 0 |

Die Gewichtssumme beträgt immer 53 je Geschichte bzw. 212 je Batch.
Jede der 256 [H94-Geschichten](h94-corpus.md) kommt in jeder Hälfte
achtmal vor. Damit erhält das Verb pro Geschichte in allen Bedingungen
insgesamt 512 Gewichtseinheiten und jede andere Zielposition 16.
Ein Gewicht von null entfernt nur den unmittelbaren Beitrag zum
Verlust. Die Zustandsübergänge bleiben aktiv. Es gibt keinen Wechsel
des Optimierers und keinen Neustart zur Halbzeit.

Wir verwenden die [H95-Konfiguration](h95-weighting-protocol.md)
mit 1.000 Neuronen, Seeds 13501–13503 und der gleichen Mischreihenfolge
ab Seed 94100. Je Lauf entstehen 90.112 Zielübergänge.
Die 64 Validierungsfolgen werden zu Beginn und nach je 256 Updates
ausgewertet. Der Test umfasst 64 andere Geschichten vor und nach
Training sowie nach Training mit ausgeschalteter Schreibung.
Alle Auswertungen gewichten jede Zielposition gleich.

**Primär** zählen wir beim letzten regulären Test nach 1.024 Updates
vollständige Paare mit zwei korrekten Verbvorhersagen bei vorgegebenem
Präfix. Als praktischen Nutzen werten wir mindestens vier zusätzliche
Paare von 32 bei Early gegenüber Constant in jeder Initialisierung.
Late prüft die umgekehrte Reihenfolge des Lehrplans und wird getrennt
berichtet. Zusätzlich zählen wir Einzel- und Paartreffer, Wechsel
des führenden Tokens, den ungewichteten Gesamtverlust und die
Kreuzentropie allein für das Tierverb. Der Kontrolllauf Constant muss
die dokumentierten Auswertungen mit Gewicht 32 aus H95 replizieren.
