# Signalstärke im direkten Tokenmodell

## Erste Auswahl auf Validierungsdaten

[H102](h102.md) fand bei vier Ticks viele schwache Antworten.
[H107](h107-language.md) veränderte die Verteilung der Ausgaben, ohne
ein vollständiges Tierpaar bei gleichem Satzrahmen zu lösen. Wir prüfen
vor einem Umbau der Pfade, welche Wirkung eine Änderung der Signalstärke
bei derselben Verdrahtung hat.

Mit Seed 13501 trainieren wir das direkte Netz auf beiden Aufgaben aus
[H101](h101-training-protocol.md). Alle Kombinationen der folgenden
Einstellungen sehen dieselben 90.112 Zielübergänge in derselben
Reihenfolge. Der Graph bleibt während dieser Messung fest. Die drei
Lernphasen, Fast-Kurzzeitplastizität und vier Ticks bleiben aktiv.

| Faktor | Stufen |
|---|---|
| Faktor für alle Startgewichte | 1, 3 |
| Gemeinsame Ausgabetemperatur | 0,125 und 0,02 |
| Lernrate vor Phasenskalierung | 0,001 und 0,004 |
| Intrinsischer Bias | geteilt oder pro Zelle |

Die Maximalsumme eingehender Gewichte ergibt sich wie bisher aus dem
Startgraphen. Der Gewichtsfaktor verändert also auch die Obergrenze
für das weitere Training. Es gibt keine zusätzlichen Eingabe- oder
Ausgabematrizen. Der gemeinsame Bias und die Gedächtniskonstante werden
wie in H101 aktualisiert, bei Einzelbias bleiben die gemeinsamen
Biasparameter unverändert.

Für die erste Auswahl zählt das arithmetische Mittel der beiden
Validierungsverluste nach 1.024 Updates. Daneben erfassen wir rohe
Treffer, die Häufigkeit des meistgewählten Tokens und den Verlauf bei
0, 256 und 512 Updates. Für die Geschichten erfassen wir die
Treffer einzelner Tierverben und vollständiger Paare im gesamten
Vokabular. Die Summe beider korrekter Verblogits abzüglich der beiden
vertauschten Logits misst die Wirkung eines Tierwechsels auf die
Entscheidung. Eine positive Differenz zeigt die richtige Richtung
an, auch wenn ein anderes Token gewinnt.

Vor dem Test wird festgelegt, welche Konfigurationen weiterlaufen.
Wir legen die 64 Testfolgen je Korpus für diesen Vergleich zurück.
Die Aufgaben und die Werte früherer Modelle sind bereits bekannt.
Eine neue unabhängige Bestätigung erfordert weitere Textausschnitte.

## Bestätigung nach Sichtung der ersten Validierungen

Die Kombination aus Einzelbias, Lernrate 0,004, Startfaktor 1 und
Temperatur 0,125 trifft 31 der 32 Validierungspaare im ersten Seed.
Deshalb nehmen wir neben dem vorab definierten Minimum des mittleren
Validierungsverlustes eine zweite, explorativ nach Kontexttreffern
ausgewählte Einstellung in den Test auf. Diese Auswahl ist jetzt
festgelegt. Das Validierungsergebnis desselben Seeds zählt nicht als
unabhängige Replikation.

Als Kontrollen laufen alle vier Kombinationen aus Einzelbias und
geteiltem Bias sowie Lernrate 0,001 und 0,004 bei Startfaktor 1 und
Temperatur 0,125. Die Variante mit 31 Validierungspaaren ist darin
enthalten. Für alle Einstellungen messen wir Regressionen in den Seeds
13501, 13502 und 13503 an beiden Korpora mit den gleichen Zielzahlen,
Phasen und Gewichtsgrenzen wie bei der Auswahl. Weitere Testmessungen
mit abgeschalteten Kurzzeitschreibungen verwenden die bereits
trainierten Parameter. Zur freien Fortsetzung geben wir nur die ersten
elf Tokens einschließlich des Tiers vor. Danach fließen bis zu zwölf
eigene Ausgaben in den Strom zurück. Das erste Ende beendet die
Auswertung. Für die freien Verbpaare zählt die ursprüngliche Wortposition.
Ein korrekter Text mit anderer Wortstellung kann hier Punkte verlieren.

* Den ersten Kontextbefund betrachten wir als stabil über die drei
  Starts, falls jeder Start mindestens 16 von 32 Testpaaren mit beiden
  Verben richtig löst. Bei der primären Paarmessung ist das Präfix bis
  zum Verb vorgegeben.
* Einen NLL-Gewinn zählen wir je Korpus, wenn das gewählte Minimum
  in jedem Seed mindestens 0,02 Nats unter dem Ausgangswert mit
  geteiltem Bias und Lernrate 0,001 liegt. Der Vergleich zur
  Matrixreferenz und zum Bigramm bleibt separat sichtbar.
* Es gibt keine Gewichtung besonderer Positionen und keinen Hinweis
  auf die Rolle eines Tokens. Die Trainingspaare bleiben wie in H101
  im selben Mini-Batch.
