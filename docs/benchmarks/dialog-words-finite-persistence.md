# Vom Erhalt eines Buchstabens zur Erhaltung seiner Position

**Die beiden Varianten mit breitem Zeittraining unterscheiden sich
vor allem in der Darstellung der Reihenfolge.** In beiden Fällen
bleiben unmittelbar nach der Eingabe alle 120 Buchstabenzellen im
Versuch um mindestens 0,5 über ihrem Zustand ohne diesen Buchstaben.
Der absolute Unterschied zwischen erster und zweiter Position ist
beim Startwert −10 im Median rund 149-mal so groß wie bei −8.
Der [direkte Austausch der Zellzustände](dialog-words-delay-transfer.md)
prüft die Bedeutung für die Entscheidung.

## Was die Zelle nach zwei Reizen anzeigt

Nachmessung an den 80 Graphen aus dem [Zeitversuch](dialog-words-delay-full.md).
Je Gruppe 20 Starts mit sechs Buchstaben. Pro Zelle betrachten wir
dieselbe Folge aus zwei Reiztakten und dann D Takten Stille. Ihr
Buchstabe kommt entweder zuerst, als zweiter oder gar nicht vor.
Die Zellen haben keine eingehenden Synapsen. Vier Folgen ohne diesen
Buchstaben müssen genau dieselbe Aktivität ergeben.

| Plan | Median des absoluten Positionsunterschieds bei D=0 | D=64 | Erste Position ≥0,1 über zweiter bei D=0 | D=64 | Vollständige Namen bei D=64 /240 |
|---|---:|---:|---:|---:|---:|
| wide-r10 | 0,21218 | 0,26909 | 120 | 120 | 147 |
| wide-r8 | 0,00142 | 0,00202 | 0 | 0 | 16 |
| fixed-r10 | 0,08853 | 0,000024 | 40 | 25 | 0 |
| fixed-r8 | 0,07374 | 0 | 0 | 0 | 0 |

Die Richtung und der Grenzwert 0,1 sind nach Sichtung der Messdaten
gewählte Diagnosen. Gleicher Abstand allein sichert keine Ausgabe.
Bei `wide-r10` scheitern 93 der 240 Namen nach 64 Takten, obwohl
beide Positionen aller Buchstaben um mindestens 0,1 getrennt bleiben.

## Endliche Schranke aus der vorhandenen Zellgleichung

Der [Lean-Beweis in NERVA_Math, Stand b7f77e0](https://github.com/SirGator/NERVA_Math/blob/b7f77e0/src/NERVA/Dynamics/FinitePersistence.lean)
verwendet den tatsächlichen Kandidaten und den zustandsabhängigen
Aktualisierungsanteil. Im Spezialfall ohne Eingabestrom sei $p$
eine untere Aktivitätsschwelle, $m$ der Gedächtnisfaktor, $b$ der
Zellbias, $r$ der rekurrente Koeffizient und $c$ der Bias der
Aktualisierung. Für $m\ge0$, $r\le0$ und $X_0\ge p$ genügt

$$
L=\min(p,\tanh(mp+b)),\quad \rho=1-\sigma(rp+c),\quad
L+\rho^N(X_0-L)\ge p.
$$

Dann bleibt der stimulierte Verlauf bis einschließlich Takt N bei
mindestens $p$. Für den Verlauf ohne Reiz prüfen wir außerdem
$Y_0\le0$ und $\tanh(b)\le0$. Damit erhält man bei $p\ge0{,}5$
einen Abstand von mindestens 0,5. Wir testen $p$ von 0,50 bis 0,99
in Schritten von 0,01. Für die strengere zeitlich unbeschränkte
Bedingung verwenden wir wie [zuvor](dialog-words-delay-persistence.md)
$p=0{,}5$ mit $\tanh(mp+b)\ge p$.

| Plan | Position | Unbeschränkt | Bis 8 | Bis 64 | Gemessener Abstand ≥0,5 bei 64 |
|---|---|---:|---:|---:|---:|
| wide-r10 | erste | 118 | 120 | 120 | 120 |
| wide-r10 | zweite | 0 | 0 | 0 | 113 |
| wide-r8 | erste | 0 | 55 | 24 | 100 |
| wide-r8 | zweite | 0 | 55 | 23 | 100 |
| fixed-r10 | erste | 0 | 0 | 0 | 22 |
| fixed-r10 | zweite | 0 | 0 | 0 | 0 |
| fixed-r8 | erste | 0 | 42 | 0 | 0 |
| fixed-r8 | zweite | 0 | 0 | 0 | 0 |

Die Schranke ist hinreichend. Beim zweiten Buchstaben entsteht
ein Teil des Abstands durch die stark negative Reaktion ohne Reiz.
Die Forderung von 0,5 für den stimulierten Zustand allein ist dort
häufig zu streng.

Für die **Reihenfolge** gibt es eine zweite Anwendung. Wir prüfen für
die erste Position die invariante Grenze 0,5 und für die zweite
$q=Y_0+0{,}00002\le0{,}4$ und $\tanh(mq+b)\le q$. Bei `wide-r10`
bestehen 100 von 120 Zellen die gemeinsame Prüfung, bei den drei
Kontrollen keine. Alle numerischen Tests verwenden einen Puffer
von $10^{-5}$ an den Aktivitätsgrenzen und den protokollierten
Parametersatz. Sie sind eigenständige Näherungen an die Bedingungen
des reellen Satzes. Eine Garantie für beliebige Rundungsfehler,
neue Reize an derselben Zelle oder das ganze Netz folgt daraus nicht.

## Reproduktion

9,01 CPU-s für die Nachmessung, höchstens 38.004 KiB RSS je Prozess.
Die Prüfung kontrolliert 14 Zeitpunkte bis 64, den Abgleich von Einzel-
und Netzwerkreaktion und das Verhalten bei verschobenem Start.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_finite_persistence.py dialog-words/finite-persistence.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_finite_persistence.py'
~~~

[Programm](tools/dialog_word_finite_persistence.py) · [Messwerte](dialog-words/finite-persistence.json.gz)
