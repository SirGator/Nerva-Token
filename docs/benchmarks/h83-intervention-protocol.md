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
