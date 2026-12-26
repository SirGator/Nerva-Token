# H70-N · Kann ein lokaler Vorhersagefehler die Plastizität gezielt erhöhen?

[H70-M](h70-novelty.md) zeigte eine starke Abhängigkeit von der
Position des früheren Paars. Dieser Versuch legt die Regel, zwei
Positionen und die Erfolgskriterien vor den Messungen fest.

## Modell

Wir verwenden den durchgehenden Graphen mit offenem Lesen. Für das
Zielneuron $j$ besteht $x$ aus den Quellaktivitäten seiner aktiven
Eingangskanten am Ende des vorigen Tokens. Alle neuronalen Ausgänge
werden auf $[-1,1]$ begrenzt. Jede Kante erhält einen zusätzlichen,
anfangs null gesetzten Vorhersagekoeffizienten $b_i$. Vor der neuen
Eingabe gilt

$$z=\langle b,x\rangle,\qquad p=\operatorname{clip}_{[-1,1]}(z).$$

Nach der neuen Eingabe liegt der tatsächliche Ausgang $y$ vor. Der
absolute Fehler gibt den Anteil der bisher gedämpften Schreibung frei.

$$
g_j=|y-p|/2,\qquad v_{ij}=(1-d_{ij}+d_{ij}g_j)u_{ij},\qquad
b'_i=b_i+\frac{x_i(y-z)}{0.01+\|x\|^2}.
$$

Die Vorhersage wird mit dem rohen Residuum aktualisiert. Der begrenzte
Fehler bestimmt den Schreibbeitrag. $u$ stammt aus der gelernten F-Regel,
$d$ ist die Depression aus L vor dem aktuellen Schritt. Spurenzerfall,
Begrenzung und Erholung bleiben wie in M. Die Koeffizienten sind
flüchtiger, mit der Graphgröße fester Zustand. Der Lesekopf erhält
nur die neuronalen Antworten. Keine Eingabe kennzeichnet Neuheit,
Tokenrolle oder Korrektur. Kein Parameter wird anhand der Testdaten
gewählt. Die Regel bleibt auf den Versuch beschränkt.

## Gepaarte Diagnose und Eingriff

Zehn neue Graphen (8101–8110) sehen alle 24 Permutationen von vier
Schlüsseln $k,l,m,p_0$ und alle sechs Permutationen der drei Werte
$v,w,z_0$. Die ersten Paare sind wie in M. Bei Bestätigung sind es
$(k,v),(l,w),(m,z_0)$, bei Korrektur $(k,w),(l,v),(m,z_0)$.
Die erste Bedingung lässt diese Reihenfolge bestehen, die zweite
vertauscht die beiden ersten Paare in beiden Verläufen.
Das Ende ist jeweils $(k,v)$. Bei der neuen Bindung ersetzt $p_0$
den ersten Schlüssel der Bestätigung bis zur letzten Eingabe.

Wir messen sofort und nach 16 sowie 64 Schlüsseln. Vier gemischte
Folgen (8201–8204) kommen aus derselben Erzeugung wie in M. Vier
periodische Folgen (8301–8304) verwenden die vier Phasen des Blocks
3, 5, 6, 4. In einem getrennten Wiederholungstest (8401) folgen
auf die drei Paare 15 exakte Wiederholungen derselben sechs Tokens
(90 weitere Tokens, keine Schlüsselablenkung). Wir prüfen so auch,
ob vorhersagbare Wiederkehr überhaupt gelernt werden kann.

Die Schreibung bleibt während der Diagnose bei reiner Depression.
Pro Schritt messen wir den mittleren halben absoluten Fehler aller
Neuronen (Error), den mit $h_j=\sum_i |u_{ij}-(1-d_{ij})u_{ij}|$
gewichteten Mittelwert (Gain, null bei Gewichtssumme null) und die
zusätzlich mögliche Schreibmenge $\sum_j h_jg_j$ vor Begrenzung (Extra).

Für jede Position messen wir beim letzten Wert drei Vergleiche.

- **Normal** vergleicht Korrektur C mit Bestätigung B.
- **Zero** ersetzt in beiden Fällen die Vorhersage durch null.
  Damit bleibt die Stärke des tatsächlichen Signals als Erklärung.
- **Swap** setzt einmal die Erwartung aus C und einmal die aus B in
  denselben realisierten Zustand ein. Jede Seite mittelt über beide
  realisierten Zustände. Für einen Messwert $S$ vergleichen wir also
  $[S(C,p_C)+S(B,p_C)]/2$ mit $[S(C,p_B)+S(B,p_B)]/2$.
  Nur die Erwartung ändert sich innerhalb eines Zustands. Diese
  Intervention misst die unmittelbare Wirkung auf den Schreibvorschlag.

Zusätzlich vergleichen wir den letzten Schlüssel vor dem Wert (Key,
durch Symmetrie exakt 50 %), die neue Bindung mit der Bestätigung
(New) und die Korrektur mit einem Schlüsselpaar $(k,l)$ ohne Wert
(Distractor), jeweils in der ersten Reihenfolge. Eine Rangquote gibt
einen Punkt für den größeren linken Wert und einen halben bei Gleichstand.

**Entscheidung je Graph und Bedingung** für die primäre Größe Gain.
In beiden Positionen müssen Normal und Swap mindestens 60 % erreichen,
Normal muss Zero um mindestens fünf Prozentpunkte übertreffen und die
mittlere Freigabe bei Bestätigung muss unter der mit Nullvorhersage
liegen. Innerhalb einer Bedingung mitteln wir über alle Paare und
Füllfolgen. Wir werten sofort, Wiederholung und beide Bedingungen bei
64 getrennt aus. Die Länge 16 und alle übrigen Größen sind diagnostisch.
Die Schwelle liegt bei acht von zehn Graphen.

## Fortlaufende Plastizität und Schutz bestehender Inhalte

Die getrennte Verhaltensprüfung nutzt die gleichen neuen Graphen und
Schlüsselfolgen ohne den Wiederholungstest. Wie in M trainieren wir
je Arm und Graph einen linearen Kopf mit dem ersten D216-Plan über
die Längen 0, 16 und 64. Wir verwenden die gleichen 54 Trainings-
und 15 Testbelegungen und 16 zurückgehaltenen Präsentationsreihenfolgen.
Alle Regeln gelten vom ersten Schritt an, auch während des Kopftrainings.

| Arm | Schreibregel |
|---|---|
| Off | Gelernte F-Regel ohne zusätzliche Dämpfung |
| Shadow | Reine Depression |
| Predict | Fehlerabhängige Freigabe pro Zielneuron |
| Uniform | Gleiche Freigabe für alle Kanten mit dem gewichteten Mittel Gain |
| Zero | Aktivitätsstärke $|y|/2$ bei Nullvorhersage |

Uniform hat bei identischem Start die gleiche zusätzliche Schreibmenge
wie Predict vor Rundung und Begrenzung. Die folgenden Verläufe können
auseinanderlaufen. Wir messen 960 Fälle pro Zelle. Ein Gesamttreffer
verlangt wie in M alle 20 Antworten vor und nach beiden möglichen
Ersetzungen, nach Bestätigung und nach zwei Schlüsseln ohne Wert.
Zusätzlich muss bei 240 Präsentationen ein nachgereichtes erstes Paar
gemeinsam mit allen drei übrigen richtig abrufbar sein.

Pro Graph muss Predict bei 64 mindestens fünf Prozentpunkte mehr
Gesamttreffer als Shadow und jeweils zwei mehr als Uniform und Zero
erzielen. Bei den sechs unbeteiligten Antworten, den Bestätigungen,
den Schlüsselpaaren ohne Wert und den neuen Bindungen darf Predict
jeweils höchstens drei Punkte unter Shadow liegen. Die Schwelle ist
acht von zehn Graphen, für gemischte und periodische Folgen getrennt.
Ein Erfolg der Hypothese erfordert bei 64 das Bestehen von Diagnose
und Verhalten in derselben Umgebung. Off dient zusätzlich der Einordnung.
Alle Varianten werden unabhängig vom Diagnoseergebnis gemessen.
