# Welche Anweisungsteile sollen im selben Dialog verglichen werden?

Vor dem neuen Training. Im [ersten Vergleich über neue Starts](dialog-words-rule-axis-check-protocol.md) werden dieselben Dialoge pro Batch verwendet. Beim Wechsel der Partner ändert sich jedoch auch ihre Reihenfolge. Zum Zeitpunkt der Planung liegen bereits Teilergebnisse dieses Versuchs vor. Wir haben die [Wahl der Vergleichspartner](../neural-dialog.md#vergleichspartner-wechseln-und-die-datenreihenfolge-beibehalten) deshalb von der Datenreihenfolge getrennt und reservieren 20 weitere Starts, 17008 bis 17027.

## Eingaben und Lernschritte

Der identische, dreiphasige `fast`-Lernplan verwendet je Netz 2.160 Updates zu 24 Fragen. Die Anfragen sind zu Verläufen mit einer, zwei, drei oder sechs Runden gepackt. Je vier Verläufe verwenden dieselben Buchstaben, dieselben Zeitpunkte für Anweisungen und dieselben Fragen. Durch alle vier Kombinationen der beiden Wörter „Gib“ oder „Lass“ mit „ersten“ oder „zweiten“ variieren die geforderten Entscheidungen. Die Zahlen 0 bis 3 bezeichnen die Position dieser Verläufe im Batch. Die physische Reihenfolge ist in allen vier Bedingungen dieselbe wie bei der früheren Verb-Paarung.

| Plan | Paarung innerhalb jeder Vierergruppe |
| --- | --- |
| plain | Gewöhnliches Training ohne Zusatzterm |
| verb | (0,1) und (2,3) unterscheiden die Verben |
| rank | (0,2) und (1,3) unterscheiden die Positionswörter |
| both | Abwechselnd je Update, beginnend mit dem Verb |

Es gibt 103.680 gewöhnliche Zielgewichte und bei den drei Paarungen jeweils 19.440 zusätzliche Gewichtseinheiten auf dem jeweils ersten Antworttoken. Die zusätzlichen Vergleiche betreffen bei jeder Paarung exakt dieselben Antwortpositionen mit derselben Dauer und demselben Gewicht. Sind die beiden Buchstaben gleich, entfällt der zusätzliche Verlust. Die Anweisungswörter werden erst in der Prüfung der Trainingsdaten ausgewertet. Das Netz kennt nur die direkt zugeordneten Tokenreize. Die Vergleichspartner gelten ausschließlich für die Bildung des Trainingsverlustes.

## Ziele am Ende der Feinabstimmung

Die Prüfung entspricht den [gemeinsamen Dialogtests](dialog-words-rule-trial-protocol.md). Alle vier Anweisungen sind bekannt, zwölf gerichtete Buchstabenpaare fehlen einschließlich der jeweiligen Umkehrung im Training. Pro Korrekturgruppe sind für dieselbe Vorgeschichte alle 16 Anweisungswechsel und alle drei Abstände von null, drei und 15 neutralen Zwischenfragen zu bewältigen.

* Das absolute Qualitätsziel des vorgewählten Verfahrens `verb` erfordert gemeinsam mindestens 1.080 von 1.440 Korrekturgruppen, 14 von 20 Starts mit mindestens 54 der 72 Gruppen, 2.304 von 2.880 Achtergruppen und 216 von 240 Einzelgruppen. Wir weisen das gleiche Kriterium für die anderen Verfahren aus.
* Die Hauptfrage zum zusätzlichen Trainingssignal verlangt für `verb` gegenüber `plain` mindestens 216 zusätzliche Korrekturgruppen und einen strikten Zuwachs in mindestens 14 Starts.
* Für eine spezifische Überlegenheit der Verb-Paarung gegenüber `rank` fordern wir 144 zusätzliche Korrekturgruppen und 14 strikte Gewinne.
* Zusätzlich prüfen wir den Wechsel `both` gegenüber `plain` auf mindestens 576 zusätzliche Achtergruppen und 14 strikte Gewinne.

Die vier Fragen werden getrennt entschieden. Die 20 Trainingsstarts sind die Einheiten der Wiederholung. Eine gute gemeinsame Leistung mit geübten Anweisungen beantwortet die Frage nach unbekannten Formulierungen nicht.

[Training und Auswertung](tools/dialog_word_rule_partners.py) · [Prüfung der Antwortpositionen und Gewichtssummen](tools/test_dialog_word_rule_partners.py)
