# H70-M · Erkennt die lokale Schreibdynamik eine echte Änderung?

[H70-L](h70-repetition.md) konnte durch eine externe Freigabe am
Ersetzungspunkt mehr neue Werte übernehmen. Hier kennt das Modell
diesen Zeitpunkt nicht. Wir testen zuerst, welche Information der
lokale Verlauf liefert. Erst danach prüfen wir die Wirkung auf
Zuordnungen. Die Runtime und ihre Standardregel bleiben unverändert.

## Ein gemeinsames Modell

Je Kante verwenden wir die bereits vorliegenden, auf $[-1,1]$
begrenzten Quell- und Zielaktivitäten an aufeinanderfolgenden
Tokengrenzen. Wir normieren das Paar auf euklidische Länge eins und
setzen den Nullvektor auf null. Dies ergibt die lokale Richtung $x$.
Der Beitrag $u$ stammt aus der gelernten F-Regel. Depression aus L
ergibt $v_0=(1-d)u$. Zusätzlich beobachten wir die frühere Richtung
$a$, eine Referenz für die Menge $b$ und die relative Refraktärität $r$.
Alle Zustände beginnen bei null.

$$
q=\frac{|u|}{0.01+|u|},\quad n=\frac{\|x-a\|_2^2}{4},\quad
g=(1-r)n,\quad g_Q=(1-r)(q-b)^2.
$$

Zuerst wird anhand der alten Zustände entschieden, danach adaptiert
das Modell. Es gilt für jeden Schreibschritt

$$
a'=a+\tfrac q4(x-a),\quad b'=b+\tfrac q4(q-b),\quad
r'=\tfrac12(r+(1-r)q),\quad d'=\tfrac{15}{16}(d+(1-d)q).
$$

Die Kandidatenregel gibt lokal einen Teil des gedämpften Beitrags frei.
Mit $v=v_0+(u-v_0)g$ ist die nächste Spur der auf $[-0.9,0.9]$
begrenzte Wert $0.9995s+v$. Der erste Teil beobachtet nur die mögliche
Freigabe. Dort gilt im Netz weiterhin $v=v_0$. Die Konstanten sind
Modellannahmen für diese Messung. Es gibt keine Parametersuche.

## Gepaarte Diagnose ohne Eingriff

Die vier Schlüssel $k,l,m,p$ laufen durch alle 24 Permutationen.
Die drei Werte $v,w,z$ durchlaufen alle sechs Permutationen.
Damit vergleichen wir 144 Fälle pro Messpunkt. Zwischen den
drei Ausgangspaaren und der letzten Eingabe liegt dieselbe Füllfolge.

| Situation | Frühe Paare | Letzte Eingabe |
|---|---|---|
| Bestätigung | $(k,v),(l,w),(m,z)$ | $(k,v)$ |
| Korrektur | $(k,w),(l,v),(m,z)$ | $(k,v)$ |
| Neue Bindung | $(p,v),(l,w),(m,z)$ | $(k,v)$ |
| Ablenkung | $(k,w),(l,v),(m,z)$ | $(k,l)$ |

Bei Bestätigung und Korrektur stimmen Tokenhäufigkeiten und die ganze
letzte Eingabe überein. Vor dem Werttoken muss die gepaarte Rangquote
durch Vertauschen von $v$ und $w$ exakt 50 % betragen (Key).
Die neue Bindung betrifft einen vorher ungebundenen Schlüssel.
Alle Werte kamen bereits vor. Die Ablenkung verwendet zwei Schlüssel
und gibt keinen neuen Wert vor. Dieser Vergleich ist leichter durch
Tokenidentität erklärbar als Korrektur gegen Bestätigung.

Die zehn Graphen 7101–7110 verwenden die durchgehende Verarbeitung
aus L. Wir testen sofort und nach 16 sowie 64 Fülltokens, getrennt
für vier gemischte Folgen (Seeds 7201–7204 wie in K) und alle vier
Phasen des wiederholten Blocks 3, 6, 5, 4 (IDs 7301–7304).

Pro Token messen wir über alle Kanten die Summen der Beträge von
$u$ und $v_0$ (Raw, Base). Mit $h=|u-v_0|$ ist die mögliche Freigabe
Released die Summe von $hg$. Pattern, Amount und NoRefractory sind
mit $h$ gewichtete Mittel von $g$, $g_Q$ bzw. $n$. Direction mittelt
$n$ mit dem Gewicht $|u|$. Bei Gewichtssumme null ist das Mittel null.
Diese Summen sind reine Auswertung. Der Kandidat kennt nur die lokale
Richtung, Aktivität und Vorgeschichte.

Für den Wertschritt vergleichen wir Korrektur gegen Bestätigung
(Correct), neue Bindung gegen Bestätigung (New) und Korrektur gegen
Ablenkung (Distractor). Die Rangquote zählt einen Punkt für den
größeren linken Score und einen halben bei Gleichstand. Wir mitteln
je Graph über die gepaarten Fälle und Folgen einer Bedingung.
**Pattern muss mindestens 60 % erreichen und Amount um mindestens
fünf Prozentpunkte übertreffen.** Wir entscheiden jeden Vergleich
sofort und bei 64 getrennt, jeweils bei acht von zehn Graphen.
Die übrigen Größen und die Länge 16 sind diagnostisch. Eine hohe
Rangquote allein weist keine gezielte Speicherung nach.

## Wirkung bei durchgehender Kopplung

Wir verwenden dieselben Graphen und Füllfolgen. Für den Verhaltenstest
gelten die vier belegten Schlüssel und die Trennung von 54 Trainings-
und 15 Testbelegungen aus K. Pro Graph und Bedingung trainieren wir
einen gemeinsamen linearen Kopf mit dem ersten D216-Plan (36.432
gewichtete Beispiele). Wir setzen die Regel vom ersten Token an ein,
auch im Kopftraining. Die Köpfe erhalten ausschließlich neuronale
Antworten. Die ursprünglichen vier Paare werden in 16 zurückgehaltenen
Reihenfolgen präsentiert. Mögliche Endbelegungen nach einer Korrektur
können im Training vorkommen.

| Arm | Schreibbeitrag |
|---|---|
| Off | $u$ wie in K |
| Shadow | $v_0$ wie bei Depression aus L |
| Pattern | Lokale Freigabe $g$ |
| Matched | Freigabe mit dem gewichteten Mittel aller lokalen $g$ desselben Schritts |

Matched ist ein experimenteller Vergleich. Für identische Zustände
ist die zusätzliche Schreibmenge vor Begrenzung gleich groß wie bei
Pattern, aber die Freigabe ist überall gleich stark. Nachfolgende
Zustände können auseinanderlaufen. Shadow kann die unveränderte
Runtime ohne Beobachtung nutzen. Es wird keine Variante anhand der
Diagnoseergebnisse ausgewählt.

Jeder der 960 Fälle pro Zelle prüft die vier anfänglichen Antworten,
beide echten Ersetzungen wie in K, die Bestätigung des alten Werts
und eine Folge aus dem Schlüssel und seinem zyklischen Nachbarn ohne
Wert. Die zwei letzten Zweige müssen alle vier Zuordnungen erhalten.
Der strenge Gesamttreffer verlangt alle 20 Antworten. Zusätzlich wird
für jede der 240 Präsentationen das erste Paar ausgelassen und erst
nach der Ablenkung nachgereicht. Alle vier Antworten müssen dann stimmen.

Je Graph und Füllbedingung muss Pattern bei 64 Fülltokens mindestens
fünf Prozentpunkte mehr Gesamttreffer als Shadow und zwei mehr als
Matched erzielen. Die Quoten für alle sechs unbeteiligten Antworten
bei Ersetzung, für eine unveränderte Bestätigung, für eine unveränderte
Ablenkung und für die neue Bindung dürfen jeweils höchstens drei
Punkte unter Shadow liegen. Wieder gilt die Schwelle von acht aus
zehn Graphen, für gemischte und periodische Bedingungen getrennt.
Sofortabruf, Zwischenlänge und Off dienen der Einordnung. Einen
Fortschritt bei der Unterscheidung echter Änderungen setzen wir nur
dann an, wenn sowohl Correct als auch der Verhaltenstest in der
jeweiligen Bedingung bestehen.
