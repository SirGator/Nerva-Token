# Das Netz nutzt hemmende Ausgänge und lernt bei ihrem Fehlen andere Lösungen

Die Übertragung nur positiver Quellaktivität verbessert die direkte
Tokenvorhersage auf allen acht Graphen und allen vier Büchern.
Die NLL sinkt im Mittel von **3,28548 auf 3,25617 Nats pro Token**.
Die Trefferquote steigt von **18,28 auf 19,15 %**. Der im
[Versuchsplan](direct-local-cutoff-protocol.md) gesuchte
spezifische Bedarf an hemmenden Ausgangskontakten bleibt aus.

## Zwei verschiedene Eingriffe

1. **Vor dem gemeinsamen Lernen** entfernt man alle hemmenden
   Kontakte vom Kern zu den Ausgängen. Mit denselben 944
   Trainingsfenstern sinkt der mittlere Verlust um 0,00028.
   Bei Ersatz durch gleich viele neue erregende Kontakte sinkt er
   um 0,00455. Beides erfüllt die vorab festgelegte
   Kompensationsregel. Die Hemmung innerhalb des Kerns bleibt
   erhalten.
2. **Nach dem Training** sperrt man diese Kontakte in einem Netz,
   das mit ihnen gelernt hat. Auf der vorab bestimmten Teilmenge
   steigt der Verlust um 0,06800, wenn man nur den letzten Schritt
   jeder Voraussage verändert. Er steigt um **0,74562** bei einer
   Sperre während des gesamten Blocks. Die Ausschaltung einer
   genutzten Verbindung kann auch durch eine allgemeine Verschiebung
   der Ausgangsaktivität schaden. Dies misst keine spezifische
   semantische Leistung.

## Gleiche Ausgangskontakte, andere Übertragung

Die [bisherige Reihe](direct-local-retrain.md) liefert identische
Partner, Eingriffspositionen und Datenreihenfolgen für den Vergleich.
Erst nach den 80 lokalen Fenstern greift die [Schwelle des
Frameworks](https://github.com/SirGator/NERVA/commit/a321627)
für alle Quellen. Sie lässt die ursprüngliche bipolare Zellaktivität
bestehen. Der übertragene Wert ist $x\,\sigma(0{,}5x)$ bei einem
Faktor ab dem ersten FP32-Wert über 0,5 und sonst null. Die Ableitung
im offenen Zweig enthält auch die Steigung des Faktors. Der
Schwellenwechsel ist diskontinuierlich. Die lokale Auswahl kannte
diese Übertragung noch nicht.

| Variante | Validierung 256 | 512 | 1024 | Prüfung | Top 1 | Prüfung ohne Spurenschreiben |
|---|---:|---:|---:|---:|---:|---:|
| Vollständig | 3,46596 | 3,31411 | 3,21632 | 3,25617 | 19,150 % | 3,25608 |
| I entfernt | 3,46865 | 3,31688 | 3,21615 | 3,25589 | 19,247 % | 3,25583 |
| I durch E ersetzt | 3,46636 | 3,31352 | 3,21384 | 3,25162 | 19,231 % | 3,25157 |
| Gleich viele E entfernt | 3,47187 | 3,32262 | 3,22618 | 3,26428 | 19,087 % | 3,26416 |

Der Abstand der I-Entfernung gegenüber der E-Entfernung beträgt
−0,00839 Nats. Die Entfernung erregender Kontakte schadet mehr.
Der Unterschied zwischen I-Entfernung und vollständiger Projektion
ändert sich beim Schwellenwechsel um −0,00100 Nats. Ohne Schreiben
kurzfristiger Spuren ist die NLL geringfügig niedriger. Die
Verbesserung lässt sich damit keinem Gedächtnisvorteil zuschreiben.
Die gesamte Übertragung, einschließlich Rückkopplung und des
Anteils aktiver Quellen, hat sich verändert.

## Stromkontrolle

Wie [zuvor](direct-local-current.md) prüfen wir jeden vierten
Block ab Index null, insgesamt 90.112 Ziele je Variante. Bei allen
48.660.480 Logits entspricht die nachgerechnete Ausgabe exakt der
CPU-Ausführung. Negative E-Ströme und positive I-Ströme sind null.
Die Sperre dieser leeren Gruppen ändert weder Treffer noch Verlust.

| Variante | Teilmenge intakt | I im letzten Schritt gesperrt | I im ganzen Block gesperrt |
|---|---:|---:|---:|
| Vollständig | 3,240325 | 3,308322 | 3,985947 |
| I entfernt | 3,238705 | 3,238705 | 3,238705 |
| I durch E ersetzt | 3,235087 | 3,235087 | 3,235087 |
| Gleich viele E entfernt | 3,248194 | 3,319354 | 3,678408 |

Das gleiche Eingreifen bleibt bei beiden Graphen ohne I-Projektion
wirkungslos. Auf dieser Teilmenge kostet die vorweggenommene
I-Entfernung mit erneutem Training −0,00162 Nats. Dieselben vier
Prüfbücher wurden schon mehrfach benutzt. Diese Auswertung dient der
Ursachensuche. Allgemeine Sprachqualität oder ein Vorteil auf neuen
Büchern sind damit offen.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/direct_local_cutoff.py
python3 -B docs/benchmarks/tools/direct_local_cutoff.py --export-dir NEU --books BUECHER --jobs 5
~~~

Die erste Zeile prüft [Messungen, Projektionen und Ströme](direct-local-cutoff/).
Die zweite benötigt die bisherigen Quellen und CUDA. Der Kontrolllauf
ohne Schwelle reproduzierte auf 16418 die vorherige Modelldatei und
Messwerte. Einschließlich dieser Wiederholung liefen die 33 GPU-Prozesse
zusammen 1.306,51 s bei maximal 291.372 KiB RSS und höchstens 234 MiB
beobachteter GPU-Belegung im 500-ms-Raster. Die 32 CPU-Messungen der
Ströme benötigten summiert 728,63 s Laufzeit, davon 709,83 CPU-s bei
höchstens 53.868 KiB RSS pro Prozess. Der Aufwand der übernommenen
lokalen Entwicklung ist [getrennt erfasst](direct-local-polarity-books.md).

Bei [positiver Übertragung ab der lokalen Entwicklung](direct-local-positive.md)
bleiben 85.163 der 85.528 Quell-Ziel-Paare erhalten.
