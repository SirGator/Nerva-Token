# Ausgabepfade aus zeitversetzter Aktivität

**132 von 160 Satzanfängen** gelangen mit beiden trainierten Zuordnungen.
Der Anfang enthält das Tier und „können“. Die Vergleichsnetze mit
zufällig gewählten Quellen erreichten 10 von 160. Beginnt das Netz
nur mit dem Tier, erzeugt es **keinen von 320 Sätzen** vollständig.
Es sagt in 319 Fällen bereits ein Verb vorher.

## Versuchsaufbau

Das [Protokoll](direct-local-pairing-protocol.md) legt Aufgaben, Auswahl
und Kriterien fest. Jeder der 18 Ausgänge startete ohne Eingänge.
Die Quellpolaritäten und die zufälligen übrigen Verbindungen waren
vorgegeben. Quelle und Stärke der neuen Verbindungen entstanden durch
die [gemeinsame lokale Regel](https://github.com/SirGator/NERVA/blob/a86dd0b/src/development/local_pairing.rs).
Der Empfänger sieht die eigene Antwort und drei physische Schritte später
den zugehörigen Eingangsreiz. Diese feste Zuordnung liefert beim Lernen
Information über die Wortfolge. Während der Generierung bleibt allein
der direkte rekurrente Graph mit festen Langzeitparametern aktiv.

Unter den 27 Einstellungen auf fünf Entwicklungsgraphen gewannen die
dreifache Anfangsstärke des übrigen Graphen, Lernrate 0,003 und 256
Durchgänge. Das entspricht 6.144 beobachteten Übergängen pro Netz.
Drei Einstellungen erreichten 36/40 vollständige Antworten nach dem
Modalverb. Der Sieger erreichte zusätzlich 1/40 ab dem Tier und hatte
bei gleichem Trefferstand den geringeren mittleren Verbverlust.

## Prüfung auf 20 neuen Graphen

Jeder Graph lernte die gleichen acht Tiernamen einmal mit den passenden
Verben und separat mit zyklisch verschobenen Verben. Für die erste
Spalte müssen beide Fortsetzungen ab dem Modalverb einschließlich
Satzpunkt bei freier Rückgabe korrekt sein. Die weiteren Spalten werten
die beiden Zuordnungen einzeln aus. Verb und Punkt messen jeweils die
erste Vorhersage hinter einem korrekten Präfix. Gleichstand zählt als
Fehler. Bei allen Entscheidungen konkurrieren alle 18 Ausgänge.

| Bedingung | Beide / 160 | Verb / 320 | Punkt / 320 | Frei ab „können“ / 320 | Frei ab Tier / 320 |
|---|---:|---:|---:|---:|---:|
| Lokal gebildet | 132 | 290 | 320 | 290 | 0 |
| Zufällige Quellen | 10 | 67 | 308 | 59 | 0 |
| Kopplung zwischen Sätzen rotiert | 0 | 14 | 320 | 14 | 2 |
| Neue erregende Kontakte gesperrt | 12 | 137 | 158 | 70 | 0 |
| Neue hemmende Kontakte gesperrt | 117 | 278 | 318 | 276 | 0 |
| Ohne neue Kurzzeitspuren | 132 | 290 | 320 | 290 | 0 |

Die Zufallskontrolle reproduziert Zeitpunkt, Empfänger und Vorzeichen
jeder neuen Verbindung. Sie lernt die Beträge mit denselben Regeln an
selbst gewählten Quellen. Bei der Rotation sieht jede Quelle über acht
Durchgänge jede der acht späteren Antworten an der gleichen Satzposition.
Damit entfällt die zuverlässige Tier-Verb-Paarung. Die Position und die
Verteilung von Modalverb und Punkt bleiben erhalten.

Die beiden Vorgaben von mindestens 128 und mindestens 40 zusätzlichen
Erfolgen gegenüber Zufall sind erfüllt. Alle 20 Graphen gewannen gegenüber
Zufall. Die neuen hemmenden Quellen trugen auf 12 Graphen zusätzliche
Treffer bei. Auf acht blieb die Anzahl gleich. Die Sperre der neuen
Kurzzeitspuren verändert Messwerte in allen 320 Zeilen. Die Anzahl
der vollständig richtigen Antworten bleibt gleich. Auf diesem kurzen
Abstand reicht die verbleibende Dynamik.

## Warum der erste Schritt scheitert

Der mittlere Ausgabewert vor Softmax direkt nach dem Tier beträgt für
„können“ −0,031 und für das spätere richtige Verb +0,332. Ein Wechsel
zwischen den acht Verben ist damit deutlich besser gelernt als der
Zeitpunkt ihrer Verwendung. Die Kovarianz der Quelle mit der Differenz
aus späterem Reiz und eigener Antwort ist gegen einen konstanten
Versatz der Differenz unempfindlich. Ob sich der Fehler mit dem bereits
vorhandenen intrinsischen Grundstrom der Zellen korrigieren lässt,
ist ein eigener Versuch.

Der Befund betrifft das Lernen bekannter synthetischer Übergänge mit
vorgegebener Lernkopplung, zufälligem Innenraum und 256 Zellen.
Generalisierung auf andere Satzformen und freie Sprachqualität bleiben
offen. Bei vorzeichenbehafteter Zellaktivität benennt „hemmend“ die
Quellpolarität. Das momentane übertragene Signal kann sein Vorzeichen
mit der Aktivität wechseln.

## Reproduktion

Die [Rohdaten](direct-local-pairing) enthalten alle 54 Ausgabewerte pro
Satz unter korrekter Vorgabe und die freien Entscheidungen ab beiden
Anfängen. Das Prüfskript berechnet aus den Werten die Sieger und die
Protokollauswahl neu. Die 45 Entwicklungsprozesse benötigten zusammen
38,73 CPU-Sekunden bei höchstens 19.100 KiB RSS je Prozess. Die 40
Bestätigungsprozesse einschließlich der Eingriffe benötigten 104,23
CPU-Sekunden und höchstens 20.088 KiB.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_pairing.py
cargo test --locked --release --example neural_signal --features checkpoint local_pairing
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_pairing.py --collect /tmp/new-local-pairing
~~~
