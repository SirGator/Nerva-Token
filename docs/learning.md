# Was hat das direkte Dialogmodell gelernt?

**Die größte offene Lücke liegt im Übertragen der gelernten Aufgabe auf eine andere Frage.** Ein Netz kann zum Beispiel für unbekannte Wortpaare jede geübte Anweisung richtig ausführen und trotzdem auf „Streiche das erste Wort“ systematisch das falsche Wort ausgeben. Das lässt sich mit einer einzigen Gesamtquote schwer erkennen.

Für den Einstieg gibt es ein [trainierbares Terminalbeispiel](neural-dialog.md#eine-regel-im-laufenden-netz-ändern). Es verwendet ein bewusst ausgewähltes kleines Netz. Die folgenden Untersuchungen betreffen verschiedene Trainingsläufe. Ihre Einzelerfolge lassen sich keinem gemeinsamen Modell zuschreiben.

## Was bis zu einer freien Antwort funktionieren muss

| Frage | Beobachtung | Was der Versuch offenlässt |
| --- | --- | --- |
| Wie gut bleiben vier Ziffern in der richtigen Reihenfolge? | Beim [Training mit Vertauschungen](benchmarks/dialog-words-serial-digits.md) stimmen 6.933 von 8.000 ersten Ziffern und 1.559 vollständige Antworten. | An zweiter Stelle wird häufig die erste Ziffer wiederholt. |
| Wie gut lernt es Wiederholungen? | Bei [20 neuen Starts mit 36.000 Updates](benchmarks/dialog-words-serial-practice.md) gelingen mit Zusatzvergleich 588 von 600 geübten ABA-Folgen und 197 von 200 neuen Dreiermengen. | Ohne Zusatzvergleich gelingen schon 571 und 187. Beide Pläne lösen weniger als ein halbes Prozent der ungeübten Vierer. |
| Unterscheidet das Netz ähnliche Zeichenfolgen? | [224 von 240 neuen Namen](benchmarks/dialog-words-equality.md) bestehen alle zwölf Vergleiche bei passender Übungsreihenfolge. | Ob sich die Reihenfolge beliebig langer Folgen erhält. |
| Kann das Netz ein neues Wort in der richtigen Reihenfolge ausgeben? | Bei der [Bestätigung mit 20 neuen Startwerten](benchmarks/dialog-words-serial-confirm.md) gelingen mit Eingabepausen 1.191 von 1.200 neuen Dreierfolgen aus verschiedenen Zeichen. | Nur 2 von 7.200 vierstelligen Folgen und keine ungeübten Wiederholungen gelingen mit diesem Plan. |
| Kann es nach zwei Dreierwörtern das richtige auswählen? | Bei [später Ziffer mit einem Leertakt](benchmarks/dialog-words-serial-selection.md) reagiert der erste Buchstabe in 0 von 42.480 Vergleichen auf die Ziffer. | Mit [mehr Zeit für eigene Buchstaben](benchmarks/dialog-words-serial-tempo.md) gelingen 67 von 7.080 vollständigen Gruppen. [Stille statt des letzten Zeichens](benchmarks/dialog-words-serial-feedback.md) verschlechtert die nächste Entscheidung. |
| Kann ein später Reiz die Auswahl zwischen zwei bekannten Symbolen ändern? | [470 von 480 Entscheidungen](benchmarks/dialog-roles-density.md) auf neuen Paaren stimmen. Werden die vier zusammengehörenden Antworten verlangt, bestehen 110 von 120 Gruppen. | Transfer von einer Positionsziffer auf ausformulierte deutsche Anweisungen. |
| Kann ein Name einen wechselnden Wert bezeichnen? | Bei [180 von 240 neuen Gruppen](benchmarks/dialog-words-binding.md) gelingen beide Fragen unter allen vier Wertbelegungen. | Wie viele Zuordnungen zugleich unter Ablenkung verfügbar bleiben. |
| Kann der gemeinsame Dialoggraph einen neuen Namen selbst schreiben? | [Keiner der vier Graphen](benchmarks/dialog-assistant-new-names.md) erzeugt einen verlangten neuen Namen in 192 Fragen. Bei den übrigen 96 Fragen werden nur eine Zahl oder `unbekannt` verlangt. | Alle Namen lassen sich mit bereits positiv trainierten Ausgabeteilen schreiben. Das Zusammensetzen bleibt offen. |
| Was lässt sich über einen erfundenen Begriff wissen? | Nach einer Definition wechselt die Antwort auf „Wie viele Beine hat ein Zaluko?“ zwischen 4 und 2. [Ohne Definition](benchmarks/dialog-words-zaluko.md) gibt das Netz ebenfalls eine Zahl aus. | Verlässliches Erkennen fehlender Information. Dafür muss sich auch der abgefragte Name ändern dürfen. |
| Bleibt eine korrigierte Regel wirksam? | Mit [Positionsziffern](benchmarks/dialog-words-rule-check.md) bestehen 1.271 von 1.440 Gruppen alle 22 Verläufe. Beim [deutschen Verbvergleich](benchmarks/dialog-words-rule-partners.md) schwanken die Resultate stark zwischen zwei Versuchsserien. | Übertragung auf unbekannte Anweisungen und längere Dialoge. |
| Hilft der Vergleich von „Gib“ und „Lass“ immer? | [Sieben von 40 Netzen](benchmarks/dialog-words-rule-factors.md) gewinnen auf beiden geprüften Übungsplänen vollständige Korrekturgruppen. | Welche Anfangsverbindungen oder Lernschritte für diese Unterschiede ausschlaggebend sind. |
| Nutzen bekannte Wörter in neuer Kombination? | Im [kontrollierten Versuch](benchmarks/dialog-words-rule-alignment.md) lösen alle 28 Netze die zwölf geübten Anweisungen auf neuen Inhalten. Die vier zusätzlichen Anweisungen scheitern häufig. | Welche Lernerfahrung eine wiederverwendbare Regel hervorbringt. |

Die Gruppe ist jeweils die strengere Prüfung mehrerer zusammengehörender Antworten. Eine weitere Initialisierung ist eine eigene Wiederholung. Hundert neue Fragen an ein einziges Netz sind keine hundert unabhängigen Trainingsläufe.

## Was in einer Programmierfrage schiefgeht

Die Aufgabe fordert einen Python-Ausdruck wie `preis_gesamt // 3`. Die Syntaxprüfung kontrolliert die erzeugte Zeichenfolge, ohne sie auszuführen.

1. Bei der [vertrauten Fragestellung](benchmarks/dialog-identifier-compound-reference.md) stimmen im Modell `mix` 61 von 96 Antworten. Die Namen bestehen aus bekannten Teilen in ungeübten Kombinationen.
2. In [neuen deutschen Sätzen](benchmarks/dialog-identifier-compound-transfer-language.md) antwortet keines der zwei untersuchten Pilotnetze richtig. In den 192 Antworten der beiden Netze kommt kein Unterstrich vor. Die lokale Qwen-Referenz löst 91 der 96 Aufgaben.
3. [Gezielte Eingriffe](benchmarks/dialog-identifier-compound-cues.md) tauschen den Wortlaut der Einleitung und das Trennzeichen getrennt aus. Bei „heißt“ wird der Unterstrich sogar bei einem Namen mit Ziffer häufig erzeugt. [Zwei einzelne Reize](benchmarks/dialog-identifier-compound-letters.md) wirken je nach Trainingsverlauf verschieden.
4. [Ausgeglichene Hinweise im Training](benchmarks/dialog-identifier-compound-crossing.md) helfen bei Namen am Ende der Frage. Ein Netz löst 892 von 1.536 Paaren mit der richtigen Schreibweise sowohl bei Unterstrich als auch bei Ziffer. Ein zweites Netz übt zusätzlich Namen direkt im Satz. Dort gelingen ihm nur 25 von 768 Paaren. Es wiederholt oft einen der beiden Namensteile.

## Wie empfindlich ist die Antwort auf den Wortlaut?

[Bei gleicher Länge](benchmarks/dialog-assistant-wording.md) lösen zwei Graphen je 95 von 96 einfachen Python-Ausdrücken in einer geübten Satzfolge. Vertauschen wir die Bitte um Code und den Rechenauftrag, gelingen nur drei und fünf Antworten. Das [gemeinsame Training mit zusätzlichen Vergleichen](benchmarks/dialog-assistant-contrast.md) verbessert die Trefferzahl im vertrauten Wortlaut, doch höchstens drei von 192 Gruppen gelingen in allen acht Varianten. Bei [zweiteiligen Wörtern](benchmarks/dialog-assistant-name-parts.md) endet die Antwort oft schon nach dem richtigen ersten Teil. Auch [wechselnde Partner beim Üben](benchmarks/dialog-assistant-name-learning.md) bringen nur 3 von 192 vollständig richtige zusammengesetzte Zielwörter.

[Gezielte Satzumstellungen im Training](benchmarks/dialog-assistant-variation.md) bringen bei einfachen Python-Ausdrücken in einem Pilotlauf 80 von 96 Aufgaben in allen vier Varianten. Mit einer neuen Bitte gelingen 15 in beiden Reihenfolgen. Ein [Eingriff an der ersten Antwort](benchmarks/dialog-assistant-feedback.md) zeigt zudem, dass diese den folgenden Ausgabewert in den vier ursprünglichen Graphen frühestens nach der zweiten Entscheidung beeinflusst.

## Wo das Gesamtziel steht

In der [ersten allgemeinen Prüfung](benchmarks/dialog-practice.md#unabhängige-assistentenprüfung) erreicht der frühe direkte Dialoggraph 2 von 60 Punkten. Die [lokale Qwen3.8-27B-Referenz mit Q4_K_M](benchmarks/assistant-reference.md) erreicht 51. Die Modelle erhalten dieselben Aufgaben. Die vortrainierte Referenz verfügt über einen anderen Trainingsumfang und Tokenizer. Aus den Messungen ergibt sich kein Vorteil bei Trainingskosten für gleiche Qualität. Für das [Lesen deutscher Texte](benchmarks/german-reading.md) und die [Auswahl einer Jahreszahl](benchmarks/german-years.md) gibt es getrennte Vergleichsläufe.

Im [Vergleich über 1.888 deutsche Fragen](benchmarks/dialog-assistant-transfer.md) löst das dreiphasig trainierte NERVA-Netz eine von 192 Gruppen in allen acht Varianten. Die lokale Qwen-Referenz löst 64. Bei kurzen Textstellen sind es 0 und 33 von 64.

Das [erste gemeinsame Training](benchmarks/dialog-assistant-choice.md) erreicht 374 von 768 richtigen Antworten für neue Kombinationen in vertrauten Fragen und 141 von 768 bei einer Umformulierung. Der [Vergleich bei gleicher Formattoleranz](benchmarks/dialog-assistant-format.md) und die [Untersuchung einzelner Ausgabeneuronen](benchmarks/dialog-assistant-signal.md) trennen Sprachverständnis, Wahl der Operation und Fehler davor oder danach. Der [Vergleich von vier Trainingsplänen](benchmarks/dialog-assistant-joint.md) zeigt beim erneuten Formulieren höchstens eine vollständig gelöste Achtergruppe von 192. [Zusätzliche Stille vor der ursprünglichen Frage](benchmarks/dialog-assistant-length.md) bildet 42 von 280 verlorenen Antworten nach. Die allgemeine Prüfung ist für diese Weiterentwicklung eine bekannte Kontrollaufgabe.

Bei [kurzen Textantworten](benchmarks/dialog-assistant-reading-steps.md) bleibt die Fortsetzung auch mit vorgegebenem richtigem Anfang schwierig. Beim [Vertauschen von Jahresziffern](benchmarks/dialog-assistant-year-order.md) bleibt die gewählte Ziffer in 524 von 525 Vergleichen desselben Netzes gleich.

Der [technische Test bis zu einer Million Neuronen](benchmarks/direct-device.md) umfasst einzelne Trainingsschritte und eine fortlaufende Ausgabe. Ob ein derartiges Netz nach vollständigem Training die notwendige Qualität erreicht, ist offen.

~~~sh
python3 -B docs/benchmarks/tools/assistant_eval.py docs/benchmarks/assistant/*.json
python3 -B docs/benchmarks/tools/dialog_word_rule_partners.py docs/benchmarks/dialog-words/rule-partners.json.gz
python3 -B docs/benchmarks/tools/dialog_identifier_compound_crossing.py docs/benchmarks/dialog-lexicon/crossing-*-16464.json.gz
python3 -B docs/benchmarks/tools/dialog_identifier_compound_stream_check.py docs/benchmarks/dialog-lexicon --pilot-only
~~~

Die Prüfprogramme arbeiten mit den archivierten Antworten. Neue Gewichte werden separat mit [`neural_dialog`](neural-dialog.md) trainiert. Für jeden Lauf legt der Versuchsplan fest, welche Daten zur Übung und welche zur Prüfung gehören.
