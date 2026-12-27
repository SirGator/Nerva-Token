# Kalibrierung der direkten Ausgabe auf Buchtext

Bei [2.048 verschiedenen Trainingsfolgen](direct-data.md) erreicht
die direkte Architektur mehr richtige Einzelentscheidungen als die
Bigramm-Referenz und hat eine höhere NLL. Wir untersuchen die
Wahrscheinlichkeiten mit einer einzigen Temperatur für alle
Ausgabeneuronen.

## Festgelegter Test

Wir wiederholen die drei Prosa-Trainingsmengen und drei Starts aus dem
Datenvergleich. Für jeden Lauf bleibt der Graph nach Update 1.024
unverändert. Aus den 1.408 Vorhersagen des Validierungsbuchs bestimmen
wir einen positiven gemeinsamen Faktor β zwischen 0,25 und 4. Die
wirksame Temperatur ist die ursprüngliche Temperatur geteilt durch β.
Für einen Logitvektor z und das Ziel y minimieren wir den Mittelwert von

```text
L(β)  = log Σ_j exp(β z_j) − β z_y
L′(β) = Σ_j p_j(β) z_j − z_y
```

Die Ableitung ist monoton, da ihre Ableitung die Varianz der Logits
unter den aktuellen Wahrscheinlichkeiten ist. Wir wählen eine passende
Intervallgrenze oder halbieren das Intervall 32-mal. Gleiche
Logits behalten den Faktor eins. Zur Kontrolle berichten wir
Top-1-Treffer, mittlere höchste Wahrscheinlichkeit und den mit der
Häufigkeit gewichteten absoluten Kalibrierfehler in zehn gleich
breiten Intervallen.

Wir vergleichen zunächst die bekannten 256 Testpassagen und anschließend
**512 weitere Passagen ab Index 320** im selben Buch. Die zweite
Gruppe ist der primäre Test. Die Kontrollen schalten das Schreiben
neuer Kurzzeitspuren ab oder setzen die Dynamik vor jedem einzelnen
Eingabetoken zurück. Beide verwenden den am normalen Modell bestimmten
Faktor. Die Bigramm- und Unigrammkontrollen zählen die gleichen
Trainingspositionen wie bisher. Der Befund gilt für diesen Ausschnitt
aus einem einzigen getrennten Buch. Die Diagnose speichert für die
Kalibrierung Validierungslogits außerhalb des Modells. Bei der
Generierung genügt ein einzelner positiver Skalar.

Als praktisch relevante Verbesserung gilt eine Verringerung der NLL
um mindestens 0,02 Nats im Mittel bei einer Verringerung in jedem
Start desselben Trainingsumfangs. Falls NERVA danach weiter über der
Bigramm-NLL liegt, kann eine gemeinsame Temperatur den Rückstand in
diesem Versuch nicht allein erklären.
