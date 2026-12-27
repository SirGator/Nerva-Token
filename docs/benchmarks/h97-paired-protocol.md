# H97 · Fast-Training mit gepaarten Kontextwechseln

In [H95](h95.md) gab die regulär trainierte 1.000er-Auslese
bei keinem Tierpaar beide Verben richtig aus. Eine gesonderte
lineare Auslese gewann aus denselben trainierten Zuständen
83 von 96 Paaren. H97 trainiert einen nativen Kopf, der beide
Zuordnungen über alle 135 Tokens selbst vorhersagen soll.

## Verlustfunktion

Je zwei Geschichten teilen ihren Präfix bis auf das Tier an
Position 10. Das zugehörige Verb an Position 19 unterscheidet
sich ebenfalls. Der Grundverlust bleibt die Kreuzentropie an
allen 22 Zielpositionen. Für die beiden Kontexte $x,y$ und
ihre Verben $a,b$ betrachten wir die Differenz der Logit-Summen
für die korrekte und die vertauschte Zuordnung.

$$
m=\frac{z_a(x)-z_b(x)+z_b(y)-z_a(y)}{0{,}1},
\qquad \ell_{\mathrm{paar}}=\log(1+\exp(-m)).
$$

Die Ausgabebiaswerte heben sich aus dem Paarterm heraus.
Mit Gewicht $w$ addieren wir $w$ mal diesen Verlust je Paar
und teilen durch die Zahl gewöhnlicher Zielübergänge plus
$w$ mal die Paarzahl. In einem Batch mit vier Geschichten
beträgt der Paaranteil an der Normierung bei $w=16$ rund
26,7 % und bei $w=64$ rund 59,3 %. Die Inferenz verwendet den
vorhandenen Kopf an jeder Tokenposition. Gepaarte Labels
werden nur beim Training gebraucht.

Der Paarterm verwendet vor dem Rückwärtslauf einen zusätzlichen
Vorwärtslauf bis Position 19 je Beispiel. Das sind 76 zusätzliche
Eingabetokens pro Viererbatch und 86,36 % mehr als die regulären
88 Eingabetokens. Jede Eingabe umfasst vier Ticks. Die weiterhin einmal pro
Folge berechnete Rückwärtsrechnung greift auf dieselben
Kausalzustände zu. Wir protokollieren die tatsächlich verarbeiteten
zusätzlichen Eingaben und die Updatezeit getrennt.

## Versuchsbedingungen

Wir verwenden die 256 H94-Trainingsgeschichten und je 64
Validierungs- und Testgeschichten. Die drei Seeds 13501–13503
stehen für Netzinitialisierungen. Pro Epoche entsteht die
H95-Permutation mit Mischseed 94100. Wenn eine Variante zum ersten
Mal auftaucht, wird das ganze Paar mit dieser Variante zuerst
übernommen. So enthält jeder Viererbatch zwei Paare in der
Reihenfolge der ersten Erscheinung. Dieselbe Regel verwendet die
[Kontrolle zur Datenorganisation](h97-pair-order.md).

| Neuronen | Seeds | Schreibung | Paargewicht | Updates | Zielübergänge je Lauf |
|---:|---|---|---|---:|---:|
| 1.000 | 13501–13503 | Fast oder null | 0, 16, 64 | 1.024 | 90.112 |
| 10.000 | 13501 | Fast | 0, 64 | 256 | 22.528 |

Die übrigen Lernraten und der Initialisierungspfad folgen H95.
Alle Graphen bleiben fest. Der Nullarm setzt die synaptische
Schreibstärke auf null. Bei Fast prüfen wir außerdem nach Training
den gleichen Kopf mit ausgeschalteter Schreibung.
Die 10.000er-Stufe ist ein kürzerer, explorativer Größenvergleich.

## Auswertung

Primär erwarten wir mit Fast und Gewicht 64 bei 1.000 Neuronen
gegenüber Gewicht 0 mindestens sieben zusätzliche korrekt gelöste
Paare von 32 bei jeder der drei Initialisierungen. Ein richtig
gelöstes Paar benötigt zwei korrekte Verben als jeweils höchste
Vorhersage aus dem ganzen Vokabular. Wir messen zusätzlich
Einzelverbtreffer, Treffer unter den acht Tierverben, Gesamt-NLL,
Verb-NLL und Paare, in denen die korrekte Zuordnung gegenüber
der vertauschten gewinnt. Eine positive Summendifferenz kann
zusammen mit einem falschen absoluten Token auftreten. Jede
Initialisierung bewertet dieselben Testfälle.
