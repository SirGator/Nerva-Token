# H83 · Wann ist die alte Zuordnung wieder auslesbar?

**Explorative Eingriffe nach der [ersten Auslese](h83-decode.tsv).**
Vor dem letzten Wert lässt sich die alte Zuordnung nach gemischten
Ablenkungen in 89,29 % der Fälle linear auslesen. Vier Schritte später
gelingt dies in 55,36 %. Liegt das an der Zeit, am neuen Reiz oder
an den Schreibvorgängen während dieses Reizes?

Wir behalten die [gekreuzten Fälle und drei Kontextgruppen](h83-decode-protocol.md)
einschließlich der Skala 0,65 bei. Unmittelbar nach dem letzten Schlüssel
ist der vorherige Rechteckreiz vollständig abgeklungen. Ab hier vergleichen
wir vier Schritte bei zwei unabhängigen Eingriffen.

| Faktor | Bedingungen |
|---|---|
| Eingang | Letzter Wert als Rechteckreiz (Value) oder vier Schritte ohne Reiz (Silent) |
| Schreiben | Unveränderte lokale Freigabe (Fast) oder vier Schritte mit unveränderten Spuren (Hold) |

Beide Verläufe lesen weiterhin die Spuren. Hold startet mit einer
Zustandskopie aus dem Framework. Die lokalen Detektoren braucht dieser
Zweig nicht, da er keine weitere Schreibung ausführt. Fast läuft durch.
Die erste neuronale Antwort muss bitgenau gleich sein, da die erste
Schreibung erst danach erfolgt. Wir prüfen, dass Hold die Spur erhält.

An jedem der vier Schritte T1 bis T4 messen wir, wie gut sich der alte
und der abschließende Wert separat aus den neuronalen Ausgängen ablesen
lassen. Value/Fast/T4 muss die erste Messung reproduzieren. In Silent
sieht das Netz den abschließenden Wert zu keinem Zeitpunkt. Die drei
möglichen Enden haben dann dieselbe Eingabe. Die Trefferquote für den
fehlenden Wert muss genau ein Drittel sein.

Von jedem Zustand bei T4 aus prüfen wir anschließend vier weitere
Schritte ohne jede Schreibung. Ein Zweig erhält nochmals denselben
ersten Schlüssel (Key), ein anderer bleibt ohne Reiz (Wait). Beide
lesen die vorhandenen Spuren. Zwei weitere Zweige erhalten dieselben
Eingaben bei abgeschaltetem Lesen (KeyOff und WaitOff). Die Spuren
bleiben dabei erhalten. Der Kontrast $(Key-Wait)-(KeyOff-WaitOff)$
misst, wie sich der Effekt des Schlüsselreizes beim Zugriff auf die
Spuren verändert.

Wir trainieren die gleichen linearen Auslesen separat für jeden
Messpunkt auf den jeweils erlaubten Kontexten. Vergleiche betreffen
somit die jeweilige lineare Auslesbarkeit. Ein einzelner Kopf im
laufenden Modell kennt den Zeitpunkt und den Eingriff nicht.
Alle Eingriffe und gespeicherten Zustandskopien dienen ausschließlich
der Messung. Wir ändern weder die Hauptentscheidung noch den Standard.

## Nachtrag nach dem Vergleich mit Warten

Nach vier Schritten mit Werteingabe und normaler Schreibung erreicht Key
bei gemischten Ablenkungen 91,31 %, Wait 49,20 % für den alten Wert.
Um eine unspezifische Aktivierung zu prüfen, ergänzen wir vor der
abschließenden Auswertung alle drei anderen Schlüssel als Kontrollen.
Other1 bis Other3 bezeichnen den zweiten bis vierten Schlüssel der
ursprünglichen Präsentation. Die Endung Off kennzeichnet wieder
abgeschaltetes Lesen. Über alle vier Rotationen treten die physischen
Schlüssel in jeder Bedingung gleich oft auf. Die Eingabestärke einer
einzelnen Kombination ist nicht eigens normiert. Pro Position wird
der Kopf erneut trainiert. Verglichen wird die Auslesbarkeit des ersten
alten Wertes mit seinem Schlüssel und im Mittel über alle anderen
Schlüssel, mit und ohne Lesen. Die ersten acht Messpunkte jedes
Zweiges müssen unverändert reproduziert werden.
