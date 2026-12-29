# Welche früheren Reize wirken über die kurzfristigen Synapsenspuren?

Nach der [Kreuzung von Textanfang und letztem Reiz](direct-local-interaction-protocol.md)
prüfen wir, wie lange eine Änderung des Anfangs die natürliche
Fortsetzung beeinflusst. Das Abschalten des Schreibens kann die
gesamte Dynamik verändern. Hier tauschen wir nur die vorhandenen
kurzfristigen Synapsenspuren zu einem festen Zeitpunkt.

## Festgelegter Versuchsaufbau

Wir verwenden die gespeicherten Graphen 16418 bis 16425 mit beiden
lokal gewählten Quellgruppen. S und P verwenden dieselbe Partnerwahl.
Nur P aktiviert die positive Übertragung im gemeinsamen Training und
bei der Anwendung. Die Schwelle war bei der Bildung der Kontakte
in beiden Fällen ausgeschaltet.

Pro Graph und Bedingung verwenden wir auf pg12, pg45 und pg36 je
256 Zeilen und die Zielpositionen 12, 17 und 22. Wir paaren Zeile i
mit i+128 und prüfen beide Richtungen. Damit bleibt die Verteilung
der Reize je Position erhalten. Für k = 0, 1, 2, 3, 4, 6, 9 und 11
bleiben die letzten k Tokens vor dem Ziel gleich. Unmittelbar vor
ihnen liegen zwei unabhängige Verläufe des gleichen eingefrorenen
Netzes vor. Wir kreuzen die beiden Bestandteile ihres Zustands.

| Kürzel | Restlicher Zustand | Kurzfristige Übertragungsstärken |
|---|---|---|
| O | eigener | eigene |
| T | eigener | fremde |
| R | fremder | eigene |
| A | fremder | fremde |

Zu den übrigen Zuständen zählen auch die lokalen Bedingungen für
spätere Schreibvorgänge. Bei k = 0 muss der bloße Tausch der Spuren
die aktuellen Ausgaben bitgenau erhalten. Die ursprüngliche
Vorhersage muss bei jedem k mit dem ununterbrochenen Verlauf
übereinstimmen. Änderungen nach dem Tausch dürfen sich fortpflanzen.

## Auswertung

Hauptgröße ist für P bei k = 3 der Anstieg der NLL bei vollständig
getauschtem Anfang A − O. Wir messen getrennt die Beiträge der
Spuren (T − O + A − R) / 2 und der restlichen Zustände
(R − O + A − T) / 2. Die Summe ist genau der Gesamtunterschied.
Die Differenz A − R − T + O beschreibt die Wechselwirkung.

Wie im [früheren Verlaufstausch](direct-history.md) verlangen wir
für einen nützlichen Einfluss des älteren Anfangs mindestens 0,02
Nats Verlustanstieg pro Ziel. Für einen eigenen Beitrag der Spuren
legen wir 0,005 Nats fest. In beiden Fällen verlangen wir einen
positiven Saldo auf sechs der acht Graphen und allen drei Büchern.
Die Schwellen gelten für k = 3. Wir zeigen die übrigen Abstände,
die Wechsel der Gewinner, die Verteilungseffekte und den Vergleich
mit S als Diagnose. Eine Änderung der Logits allein gilt nicht als
nützliche Kontextwirkung. Die Bücher sind aus der Validierung bekannt.
