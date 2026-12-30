# Hilft es, anfangs ein Verb besonders häufig zu üben?

Vor dem neuen Versuch. [Casenhiser und Goldberg](https://pubmed.ncbi.nlm.nih.gov/16246241/) berichten einen möglichen Vorteil eines häufigen Verbs beim Erlernen neuer Konstruktionen bei Kindern. [Eine andere Untersuchung](https://onlinelibrary.wiley.com/doi/10.1111/modl.12698) fand bei Kindern im Fremdsprachenunterricht keinen entsprechenden Vorteil. Im künstlichen Netzwerk prüfen wir gezielt die zeitliche Anordnung bei insgesamt gleichen Häufigkeiten.

## Unbekannte Kombinationen

Die [deutsche Wortwahl](dialog-words-rule-combinations-protocol.md) kombiniert je vier Verben und Positionswörter. Bei zwei Verben sind im Training alle vier Positionen vertreten, bei den beiden anderen nur je zwei. Beispielsweise verlangt „Streiche das erste Wort. Haus Baum?“ die Ausgabe „Baum.“. In einem Teil der Starts fehlen alle Übungen zu „Streiche das erste Wort“, obwohl beide Begriffe einzeln bekannt sind. Wie bisher bleibt auch je ein Teil der Wortpaare in beiden Reihenfolgen dem Test vorbehalten.

Alle 24 Netze lernen mit 2.160 Updates zu 24 Beispielen. Jedes Positionswort wird im Training mit einem anderen Positionswort beim gleichen Verb und den gleichen Inhaltswörtern verglichen. 103.680 gewöhnliche und 19.440 zusätzliche Gewichtseinheiten, zwei Schritte pro Token und ein weiterer Schritt vor der Antwort. Die 86 Eingangs- und 86 Ausgangsneuronen und die 32 anfangs inneren Zellen verwenden das dreiphasige `fast`-Profil. Die Antwort entsteht unmittelbar im Netzwerk.

## Reihenfolge

Die ersten 16 Updates dienen in allen Bedingungen als gemeinsamer Anfang mit allen geübten Formulierungen. Die folgenden 1.024 Updates haben je ein einziges Verb pro Batch. Je zwei aufeinanderfolgende Updates decken alle 24 geübten Wortpaare unter diesem Verb ab. Das Verb A kommt im Training mit allen Positionswörtern vor, ebenso sein Synonym C. Die beiden anderen Verben B und D kommen jeweils mit zwei Positionswörtern vor. In den vier Entwicklungsstarts 16530 bis 16533 ist jedes Verb genau einmal A.

| Plan | Reihenfolge der 512 Besuche |
| --- | --- |
| `one` | 128-mal A, dann 128-mal B, C, D im Wechsel |
| `late` | 128-mal B, C, D im Wechsel, dann 128-mal A |
| `mixed` | 128-mal A, B, C, D im Wechsel |
| `restricted` | 128-mal B, dann 128-mal C, D, A im Wechsel |
| `two` | 128-mal A, C im Wechsel, dann 128-mal B, D im Wechsel |
| `reverse` | 128-mal B, D im Wechsel, dann 128-mal A, C im Wechsel |

Die letzten 1.120 Updates sind wieder identisch und enthalten alle vier Verben pro Batch. Der Prüfer kontrolliert die Gleichheit der gesamten Batches mit Wiederholungszahlen und die Reihenfolge innerhalb jedes Verbs im veränderlichen Abschnitt. Die Häufigkeit je Entwicklungsphase ändert sich beabsichtigt. Alle zusätzlichen Vergleiche wirken nur beim Lernen. Für die spätere Vorhersage gibt es keine zugeordnete Verbklasse.

## Entscheidung

Am Ende muss `one` von 48 unbekannten gerichteten Wortpaaren mindestens 36 unter allen zwölf geübten Anweisungen und 32 unter **allen 16 Anweisungen** lösen. Die zweite Zahl muss um mindestens zwölf gegenüber `mixed` steigen, mit einem strikten Vorteil in mindestens drei der vier Starts. Sie muss außerdem mindestens so groß sein wie bei `late`. Jeder Gruppentreffer verlangt die korrekte freie Antwort einschließlich Punkt unter jeder betreffenden Anweisung.

Dies ist ein Entwicklungsversuch mit bekannten Startwerten. Die übrigen Bedingungen und die Zwischenmessungen dienen der Diagnose.

[Training und Auswertung](tools/dialog_word_rule_focus.py) · [Prüfung der Übungsreihenfolge](tools/test_dialog_word_rule_focus.py)
