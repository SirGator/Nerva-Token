# H100 · Von visuellen ON/OFF-Kanälen zur Token-Eingabe F

[Versuchsplan und Vergleichsbedingungen](h100-protocol.md)

**F verteilt Zunahmen und Abnahmen auf zwei getrennte, positive Kanäle.**
Die Kamera vergleicht aufeinanderfolgende Bilder. F vergleicht jedes Token
mit derselben festen Referenz. Dadurch erhält dasselbe Token an jeder
Textstelle denselben Eingabevektor. Der Encoder speichert kein Vorgängertoken.

## Was Sensory tatsächlich misst

Der [Sensor][layout] unterstützt Raster mit 8, 16 oder 64 Positionen je
Achse. Standard sind 64 × 64 Grauwerte und maximal 120 Hz vor weiterer
Verstärkung. Die [Bildvorverarbeitung][gray] mittelt je Rechteck die
Helligkeit $(0{,}2126 R + 0{,}7152 G + 0{,}0722 B)/255$.
Alternativ liefern [RGB-Ebenen][rgb] drei getrennte Farbmittel.
Die [Diagnosemodi][diagnostic] mit zwei oder sieben Kanälen leiten
Positionen aus dem Helligkeitsschwerpunkt einer bestimmten Szene ab.

Für $N$ Grundkanäle, Bildwert $b_i$ und Höchstrate $r$ gelten zwei
[Verfahren][rates].

| Modus | Kanal $i$ | Kanal $i+N$ |
|---|---|---|
| Helligkeit | $r b_i$ | entfällt |
| Änderung seit dem vorigen Bild | $r\max(b_i-b_i^{\mathrm{alt}},0)$ | $r\max(b_i^{\mathrm{alt}}-b_i,0)$ |

Im Änderungsmodus bleiben das erste und jedes unveränderte Bild stumm.
ON und OFF liegen am gleichen Rasterort. Beide [Sensorzellen][polarity]
sind erregend. OFF zeigt eine Abnahme der Helligkeit an. Im kortikalen
Standardgraphen wählt jeder Sensor [bis zu vier der 24 nächstgelegenen
Kernzellen][local] als Ziele. Die Auswahl erfolgt je Sensor separat.

Die optionale [Belichtungsanpassung][exposure] arbeitet nur im
Helligkeitsmodus. Sie führt für 4 × 4 Bildfelder je eine Referenz
der mittleren Rate. Steigt ein Feld über seine Referenz, folgt diese
sofort. Bei Abdunklung nähert sie sich dem aktuellen Mittel mit einer
Zeitkonstante von 60 Sekunden Modellzeit. Der Verstärkungsfaktor liegt
zwischen 1 und 2. Die resultierende Rate bleibt auf $r$ begrenzt.
Es gehen Bildwerte und Bilddauer ein. Eine Uhrzeit wird nicht übergeben.

[Anschließend][runtime] folgen die globale sensorische Verstärkung
und die Impulserzeugung. [Standard und ON/OFF][switch] verwenden
[Poisson-Impulse][poisson] mit festlegbarem Seed. Die explizite
[deterministische Variante][rate] integriert pro Kanal die Rate
über die Zeit.

## F für 135 Tokens und 251 Eingänge

Tokens des [H94-Korpus](h94-corpus.md) haben keine vorgegebene
räumliche Nachbarschaft. F verwendet 125 virtuelle Rezeptoren und
verzichtet auf Bildgeometrie, Belichtungsanpassung und Impulserzeugung.
Die Zuordnung verwendet nur die Token-ID. Wortlaut, Tierklasse,
Zielverb, Textposition und Beispielhäufigkeit gehen nicht ein.

1. Initialisiere [SplitMix64](../../src/rng.rs) einmal mit 100500.
   Gehe die Token-IDs 0 bis 134 und darin die Rezeptoren $j=0,\ldots,124$
   in aufsteigender Folge durch.
2. Verwende pro Rezeptor das niedrigste Bit eines neuen
   `next_u64()` als $b_j$. Setze $d_j=b_j-0{,}5$.
3. Belege die beiden Kanäle mit $x_j=2a\max(d_j,0)$ und
   $x_{j+125}=2a\max(-d_j,0)$. Kanal 250 bleibt null.

Pro Zeile sind genau 125 Werte gleich $a$. Für F gilt
$a=1/\sqrt{125}\approx0{,}08944$. Wie bei B-unit, C, D und E beträgt die
theoretische L2-Norm vor gemeinsamer Skalierung eins. Der zulässige
Höchstwert je Kanal ist eins. Die tatsächlich erreichten Spitzen
können sich unterscheiden. F-high setzt $a=\sqrt{251/375}\approx0{,}81813$.
Damit beträgt die quadrierte Norm $251/3$, der Erwartungswert für 251
unabhängige uniforme Einträge aus $[-1,1]$ wie bei der [Initialisierung][init].

## Prüfbefund und Grenze des Vergleichs

Die unabhängige Rekonstruktion liefert **135 verschiedene Zeilen**.
Die ersten 16 Bits für Token 0 in Ziehungsreihenfolge sind
`1010000010001100`. Unter den 9.045 ungeordneten Tokenpaaren
unterscheiden sich jeweils 42 bis 81 der 125 Bits. Bei $h$ Unterschieden
beträgt die Kosinusähnlichkeit $1-h/125$, hier 0,352 bis 0,664.

Jedes Kanalpaar lässt sich als $(a/2,a/2) \pm (a/2,-a/2)$ schreiben.
**Die Hälfte der quadrierten Norm entfällt auf einen für alle Tokens
gleichen Anteil.** Gleiche Gesamtenergie garantiert somit keine gleiche
Trennung der Tokenmuster. Ein Vergleich mit F erfasst auch diesen
gemeinsamen Reiz und die Belegung der Kanäle. Er erlaubt keine Aussage
über einen Nutzen zeitlicher Bildkontraste oder räumlicher Lokalität.

[layout]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory.rs#L63-L121
[gray]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/nerva-qemu/src/vision_encoder.rs#L82-L109
[rgb]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory.rs#L255-L281
[diagnostic]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory.rs#L158-L196
[rates]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/nerva-qemu/src/vision_encoder.rs#L49-L79
[polarity]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/topology.rs#L50-L57
[local]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/topology.rs#L241-L270
[exposure]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory/exposure.rs#L5-L91
[runtime]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1654-L1696
[switch]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory.rs#L226-L238
[poisson]: https://github.com/SirGator/NERVA/blob/ff9e408cc915f38a9aa2b95cb12b9c9c6f2b3c9e/src/transduction/poisson.rs#L12-L31
[rate]: https://github.com/SirGator/NERVA/blob/ff9e408cc915f38a9aa2b95cb12b9c9c6f2b3c9e/src/transduction/rate.rs#L12-L32
[init]: https://github.com/SirGator/Nerva-Token/blob/6eb5746e3ce5d80db258cbc1607f0da2d66d272e/src/model.rs#L769-L775
