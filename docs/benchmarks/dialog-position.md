# Welche Angabe soll der Graph ausgeben?

Der [direkte Dialoggraph](../neural-dialog.md) muss aus denselben zwei
Wörtern je nach Anweisung das erste oder letzte erzeugen. Das prüft,
ob die Anweisung die Auswahl verändert. Wer unabhängig von der Frage
immer das letzte Wort ausgibt, hat bei 50 % Einzelantworten kein einziges
Paar vollständig richtig.

## Aufbau

16 Wörter, je ein zurückgehaltenes Partnerwort, beide Reihenfolgen,
vier bekannte Satzformen und eine neue. Die [Erzeugung](tools/dialog_position.py)
verwendet 1.792 Trainingsfragen, 128 neue Kombinationen und 32 Fragen
mit zusätzlichem Wechsel des Wortlauts. Jede Antwort muss einschließlich
Endesymbol in höchstens acht Schritten vollständig stimmen. Die
Trainingskontrolle enthält je Wort das um zwei Positionen weiter
liegende Partnerwort. Alle drei Auswertungen dienen der Entwicklung.

Der Seed 16451 ist für alle Varianten gleich. 393 Rezeptoren, 393
Ausgabeneuronen und 128 Kernzellen mit Grad 32 ergeben 914 Neuronen
und 28.772 Synapsen. Nach dem Wachstum sind es 946 und 29.508.
Die 16 Durchgänge umfassen 293.888 Übergänge und 57.344 überwachte
Ziele. Batchgröße 16, Lernrate 0,008, drei Phasen, gemeinsame
Optimierung aller Pfade, lokale Oja-Regel und Strukturentwicklung.
Die anfängliche Eigenrückkopplung `m` variiert nur im Kern.

## Auswertung

Die Tabelle zeigt **vollständige Paare** mit bekannten und neuen
Formulierungen. Die Einzelantworten beziehen sich auf die neuen
Kombinationen mit bekanntem Wortlaut.

| Durchgänge | Schritte pro Token | m | Einzeln /128 | Paare /64 | Neue Form /16 |
|---:|---:|---:|---:|---:|---:|
|16|1|0,30|75|11|0|
|16|1|0,65|71|7|0|
|16|1|0,85|68|7|0|
|16|2|0,30|92|30|1|
|16|2|0,65|90|29|1|
|16|2|0,85|97|38|0|
|16|3|0,30|80|28|0|
|16|3|0,65|90|30|0|
|16|3|0,85|92|30|0|
|16|4|0,30|83|20|3|
|16|4|0,65|68|15|0|
|16|4|0,85|84|22|1|
|48|3|0,30|92|28|0|
|48|4|0,30|95|33|0|

Die beste Einstellung nach bekannten Formulierungen verliert bei
neuem Wortlaut alle vollständigen Paare. Bei einem Schritt und `m=0,3`
gelingen in den ersten zwei Satzformen 32/32 erste und nur 1/32 letzte
Wörter. Hier steht das zweite Wort direkt vor dem Antwortmarker.
Bei Einzelworttoken und zwei Takten bis zur ersten Antwort ist der
direkte Einfluss dieses Worts [zeitlich ausgeschlossen](https://github.com/SirGator/NERVA_Math/blob/7a22816/docs/answer-delay.md).
Statistische Abhängigkeiten und vorherige Wörter können weiter wirken.

Ein erster Lauf mit vier Schritten und `m=0,3` wurde mit identischem
Modellhash wiederholt. Im vorläufigen Kontrolllauf mit fester Topologie
und ohne Oja-Regel gelangen bei dieser Einstellung 81/128, 25/64 und
0/16. Die beiden Vorläufe dauerten rund 37 und 31 Sekunden. Dafür
liegen keine Speichermessungen vor. Ein einzelner Start erlaubt keine
generelle Entscheidung über den Nutzen der Strukturentwicklung.

## Nachvollziehen

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_results.py" docs/benchmarks/dialog-position.json.gz
python3 -B "$tools/dialog_position.py" position
cargo build --locked --release --example neural_dialog --features checkpoint,cuda
python3 -B "$tools/dialog_train.py" position 16 16 256 128 32 2 0.008 16451 plastic -- --initial-memory 0.85
python3 -B "$tools/dialog_position.py" position --device 0 --model position/*.nvt
python3 -B "$tools/dialog_results.py" ergebnis.gz --kind position --collect position
~~~

Das [Archiv](dialog-position.json.gz) umfasst alle 14 Messläufe,
Trainingskurven, Antworten, Modell- und Datenprüfsummen. Gesamtzeit
des Trainings auf der RTX 3060 mit CPU-Anteilen 667,47 s, höchste
Prozess-RSS 307.936 KiB, höchste beobachtete GPU-Belegung 202 MiB
pro Prozess (Abtastung alle 500 ms). Die Schrittzahl verändert den
Rechenaufwand. Es handelt sich um einen Vergleich bei gleichem
Datenbudget. Messung und Bewertung sind voneinander getrennt.
