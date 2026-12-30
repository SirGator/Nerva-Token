# Überträgt sich die Übung mit langen Namen auf einfache Ausdrücke?

Im [ersten Versuch](dialog-assistant-variation.md) gelangen mit
`simple` 45 und mit `extended` 80 einfache Ausdrücke in allen vier
Fassungen. Die beiden Pläne unterscheiden sich nur bei der Satzfolge
von 384 Fragen zu zusammengesetzten Namen. Bei diesen Namen selbst
gelang in keiner Bedingung eine vollständige Gruppe. Die Beobachtung
zu den einfachen Ausdrücken ist eine Nebenbeobachtung aus dem Pilotlauf.

## Sechs weitere gepaarte Starts

Wir wiederholen die beiden Pläne mit den Startwerten 17101 bis 17106.
Der zuerst gerechnete Plan wechselt von Start zu Start. Die gleichen
Trainingsfragen, 24 Epochen mit drei Phasen, Anfangsgewichte je Paar,
Reihenfolge der Inhalte, Tokenhäufigkeiten und Antwortziele gelten
wie im [ersten Protokoll](dialog-assistant-variation-protocol.md).
Wir prüfen über die neuen Startwerte die Reproduzierbarkeit auf
denselben Aufgaben. Neue Sätze oder neue Inhalte sind eine eigene
Frage. Der Startwert aus dem Pilotlauf geht in keine Entscheidung ein.

**Hauptziel** sind die vier richtig gelösten Fassungen eines einfachen
Python-Ausdrucks. Die Wirkung gilt in dieser Testwelt als reproduziert,
wenn `extended` mindestens 72 von 576 Vierergruppen zusätzlich löst,
bei mindestens fünf Starts mehr Gruppen löst und in der ursprünglichen
Fassung zusammen höchstens 30 Treffer verliert. Zusätzlich berichten
wir, wie viele komplette Gruppen aus je 16 verwandten Aufgaben
gelingen.

Für den weiter entfernten Übertrag auf „Gib nur den Ausdruck in
Python aus.“ prüfen wir beide Satzfolgen zusammen. Hier verlangen wir
mindestens 48 zusätzliche gemeinsam gelöste Aufgaben und einen Anstieg
bei mindestens fünf Starts. Die ursprünglichen Bedingungen des
[gemeinsamen Dialogtests](dialog-assistant-transfer-protocol.md)
bleiben bestehen. Wir berichten auch Wortwahl, zusammengesetzte Namen,
natürliche Textfragen, bekannte Kontrollfragen und Kosten. Alle
Läufe verwenden den letzten Trainingsstand ohne nachträgliche Auswahl.
