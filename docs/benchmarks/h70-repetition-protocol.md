# H70-L · Wiederholung und lokale Schreibhemmung

[H70-K](h70-diversity.md) zeigte einen starken Einbruch beim Wiederholen
derselben vier Schlüssel. Wir prüfen vor der Änderung drei mögliche
Vorgänge getrennt. Erreichen Spuren ihre feste Grenze? Wird insgesamt
mehr geschrieben? Addieren sich Beiträge auf einzelnen Kanten häufiger
in derselben Richtung? Danach prüfen wir, ob lokale Schreibhemmung den
Abruf und das Ersetzen gemeinsam verbessert. Wir passen keine Stärke an
die Testdaten an.

## Versuchsaufbau

Zehn neue Graphen (6101–6110), LiveOpen aus K, 128 Neuronen, 2.048
Kanten, vier interne Schritte, durchgehender Zustand und offenes Lesen.
Die optionale zusätzliche Übertragungsdynamik bleibt aus. Wir trainieren
für jede Schreibregel auf jedem Graphen drei eigene lineare Köpfe mit
den drei D216-Plänen aus K. Die Gewichte des Graphen bleiben gleich.
Jeder Kopf wird vor dem Test eingefroren und erhält nur neuronale
Antworten. Die Schreibregel gilt vom ersten Token bis zum Schlussmarker
einschließlich beider möglichen Ersetzungen. Reine Fragen schreiben
weiterhin nichts.

Wir verwenden zwölf gemischte Listen mit je 16 Viererblöcken. Jeder Block
enthält die vier Schlüssel genau einmal. Für den ersten Block nehmen
wir alle sechs zyklisch verschiedenen Reihenfolgen mit je zwei Phasen.
In lexikografischer Folge der mit 3 beginnenden Repräsentanten starten
die Paare abwechselnd mit 3 und 4 bzw. 5 und 6. Damit ist jeder Schlüssel
dreimal Startsymbol. Die weiteren Blöcke entstehen durch Fisher-Yates
mit einem SplitMix64 je Liste (6201–6212). Unmittelbar gleiche Blöcke
werden neu gezogen.

| Bedingung | IDs | Konstruktion der 64 Fülltokens |
|---|---|---|
| R1 | 6201–6212 | Alle 16 Blöcke einmal |
| R4 | 6301–6312 | Die ersten vier Blöcke je viermal hintereinander |
| R16 | 6401–6412 | Ersten Block sechzehnmal hintereinander |

Die drei Bedingungen teilen pro Liste den ersten Block. Wir verwenden
jeweils den Anfang derselben Folge für kürzere Längen. Bei 16 Tokens
müssen R4 und R16 exakt übereinstimmen, bei 0 alle Bedingungen. Alle
Testfolgen müssen bereits bei Länge 16 von den Trainingsfolgen getrennt
sein. Die Zahl der verschiedenen Blöcke und die Übergangshäufigkeiten
ändern sich gemeinsam mit der Wiederholung.

## Messung auf den Kanten

Die Ausgangsspur $s_0$ liegt nach vier Paaren vor. Pro Fülltoken und
Kante berechnet die [Schreibregel aus F](h70-joint.md) den Basisbeitrag
$u$ mit Koeffizienten $(-0.5,12,9,8)$. Wir messen diesen und den
tatsächlichen additiven Beitrag $v$ direkt im Schreibvorgang. Mit
$\rho=0.9995$ gilt $s'=\mathrm{clip}(\rho s+v,-0.9,0.9)$.

| Regel | Wirksamer Beitrag $v$ |
|---|---|
| Off | $u$ wie in K |
| Half | $u/2$ als pauschale Kontrolle |
| Agreement | Bei gleicher Richtung $us>0$ gilt $v=u/(1+\lvert s\rvert/0.01)$, sonst $v=u$ |
| Depression | $v=(1-d)u$ mit eigenem Zustand $d$ pro Kante |

Depression beginnt bei $d=0$ und aktualisiert nach dem Beitrag den
Zustand mit $q=\lvert u\rvert/(0.01+\lvert u\rvert)$ und
$d'=(15/16)(d+(1-d)q)$. Die Skala 0,01 liegt in der Größenordnung
der anfänglichen Spur aus [H70-C](h70-diagnosis.md). Diese Wahl und die
Erholung pro Schreibschritt sind experimentelle Festlegungen.
Das Netz bekommt weder einen Zähler für Wiederholungen noch eine
Markierung der Ablenkung.

Wir instrumentieren je Testfolge die 15 Testbelegungen in den vier
Rotationen des ersten zurückgehaltenen Präsentationsmusters (60 Gruppen).
Nach 16 und 64 Fülltokens messen wir vor Marker und Änderung über
122.880 Kantenbeobachtungen pro Zelle. Für die Verhaltensmessung
verwenden wir alle 16 Präsentationsreihenfolgen.

- **Sättigung** ist der Anteil der Spuren bei genau ±0,9 am Messpunkt.
  Zusätzlich zählen wir alle tatsächlichen Grenzüberschreitungen vor
  Begrenzung über den gesamten Zeitraum.
- **Schreibmenge** ist die Summe der Beträge von $v$ über Zeit und Kanten.
  Wir erfassen auch die Summe der Beträge von $u$.
- **Richtung** messen wir mit $C=\sum_e\lvert\sum_t v_{et}\rvert /
  \sum_{e,t}\lvert v_{et}\rvert$. Der Quotient steigt, wenn sich
  Beiträge an derselben Kante weniger gegenseitig aufheben.
- **Spurabweichung** ist der quadratische Mittelwert (RMS) von
  $s_T-\rho^T s_0$ über die Kanten. Für den reinen Zerfall multiplizieren
  wir pro Schritt in derselben Genauigkeit wie die Runtime. Zusätzlich
  protokollieren wir die Quadratsumme der Ausgangsspur und die Summe
  des Zustands $d$.

## Vorabentscheidungen

Wir bewerten jede Frage getrennt bei mindestens acht von zehn Graphen.
Je Graph werden die zwölf gepaarten Füllfolgen zusammengefasst. Für die
Kantenmessungen summieren wir die Rohgrößen vor Quotienten und Wurzeln.
Beim Verhalten mitteln wir zusätzlich über die drei Köpfe.

1. **Ausfall unter Wiederholung** verlangt bei Off nach 64 Tokens
   mindestens 15 Prozentpunkte weniger vollständige Änderungsfälle
   bei R16 als bei R1.
2. **Mechanismen** prüfen wir bei Off nach 64 Tokens für R16 gegenüber
   R1 separat. Die Mindestanstiege sind ein Prozentpunkt Sättigung,
   10 % relative Schreibmenge, 0,05 beim Richtungsmaß und 20 % relative
   RMS-Abweichung. Ein Zusammenhang beweist keine alleinige Ursache.
3. **Lokaler Nutzen** wird für Agreement und Depression getrennt geprüft.
   Bei R16 und 64 Tokens müssen mindestens fünf Prozentpunkte gegenüber
   Off und mindestens zwei gegenüber Half an vollständigen Fällen
   gewonnen werden. Bei R1 darf der Rückstand zu Off bei keiner
   Länge (0, 16, 64) mehr als drei Punkte betragen. Der Anteil mit
   beiden neuen Werten richtig darf bei 64 Tokens weder für R1 noch
   für R16 mehr als drei Punkte hinter Off liegen.

Jeder vollständige Änderungsfall erfordert wie in K die vier richtigen
Ausgangswerte und alle acht Antworten in den beiden Alternativen.
R4 und die Zwischenmessungen dienen der Diagnose. Die Beiträge späterer
Schritte können sich durch vorherige Eingriffe selbst verändern.
Leistungsvergleiche umfassen jeweils den neu angepassten Kopf.
