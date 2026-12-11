# Own-corpus recording protocol

Parameters (durations, number of prompts, devices) are set in `config.yaml` under `own_corpus`.

## Consent
- Each speaker signs a written consent form before recording (template: [`docs/consent_form.md`](docs/consent_form.md), Polish; purpose: thesis research; voice data is a GDPR special category; raw audio stays local; withdrawal possible at any time, which deletes the speaker's files and index rows).
- The signed form is stored on paper or offline, never in the repository. It is linked to the speaker only through a private key sheet (name ↔ `spkNN`) kept outside the repository.
- The recorder refuses to run without `--consent`.

## Sessions
- At least 2 sessions per speaker, on different days (`--session 1`, `--session 2`).
- Quiet room, same microphone for the whole session; the device label goes to `--device`.
- Language: Polish. Distance to the microphone about 20–30 cm.

## Per session
1. Free speech (enrollment material): talk freely, for example describe your day or a picture. Do not read.
2. Random digit strings: read each displayed string aloud as separate digits in Polish. Prompts are seeded per speaker and session, so they differ between sessions.
3. After each clip: Enter keeps it, `r` re-records, `s` skips.

## Command
```
python -m src.data.record --speaker spk01 --session 1 --device laptop_mic --consent
python -m src.data.own          # validate index, write manifest, warn if < 2 sessions
```

## Replay recordings (stage 5)
Replays are bona fide clips of a session played back through a loudspeaker and re-recorded with the system microphone. Devices and distances are listed in `config.yaml` under `own_corpus.replay`.
- Playback devices: Bluetooth speaker (`bt_speaker`), phone (`phone`), tablet (`tablet`). The laptop's own speaker is not used: it shares one case with the system microphone, so the distance cannot be set and it is not a realistic attack.
- **The playback device is never the same device as the system microphone.**
- Two distances between the playback device and the system microphone: `own_corpus.replay.distances_cm` (20 cm and 100 cm).
- Fixed volume: set the OS / device volume once per device and keep it for all sessions; digital gain is `own_corpus.replay.playback_gain`. Note the volume level next to the private key sheet.
- **Same day, same room:** replays of session N are recorded on the same day and in the same room as session N. Otherwise the detector learns the day or room instead of the playback.
- **Every device in every session:** record each playback device (at both distances) in each session. The unseen-device split keeps a replay only when its device fold matches its source session fold, so a device missing from a session makes that split drop replays.
- BT speaker: the script plays each clip through the default audio output and records at the same time (select the BT speaker as the macOS output first).
- Phone and tablet (`--manual`): copy the session clips to the device beforehand (local transfer only, delete them from the device afterwards). For each clip the script waits for Enter, starts recording, and you play the named clip.
- **Check the first clip:** after the first clip of each device, listen to the recording (`afplay data/raw/own/<speaker_id>/s<session>/replay_<device>_<distance>_01.wav`) before recording further: stop the script with Ctrl+C after the first clip is saved, listen, then rerun the same command (it records only the missing clips).
- Keys as for live recording: Enter keeps, `r` re-records, `s` skips. A rerun with the same device and distance records only the missing clips.
- Consent: the speaker's consent form also covers the replay recordings of their clips; withdrawal deletes them together with the bona fide clips.

```
python -m src.data.record_replay --speaker spk01 --session 1 --device bt_speaker --distance 20
python -m src.data.record_replay --speaker spk01 --session 1 --device bt_speaker --distance 100
python -m src.data.record_replay --speaker spk01 --session 1 --device phone --distance 20 --manual
python -m src.data.record_replay --speaker spk01 --session 1 --device tablet --distance 20 --manual
python -m src.data.own          # validate index
```

## Storage
- Audio: `data/raw/own/<speaker_id>/s<session>/<kind>_<nn>.wav` (gitignored).
- Index: `data/raw/own/recordings.csv` (speaker_id, session, date, kind, prompt, device, path).
- Replays: `data/raw/own/<speaker_id>/s<session>/replay_<device>_<distance>_<nn>.wav`; index rows with `kind=replay`, `device` = playback device, `distance` (cm) and `source_clip` (index path of the played clip).

## Live test 2 (API z włączonym CM)
Cel: test akceptacyjny prototypu z włączonym detektorem odtworzeń (`api.replay.enabled: true`, model `results/replay/own_spk01_ctrl_hp_noc0_seed1234`, detektor `gmm`, próg dev z `metrics.json`). Wynik nie zastępuje ewaluacji offline.

Przygotowanie:
- To samo pomieszczenie i ten sam mikrofon (`laptop_mic`, wbudowany mikrofon laptopa) co w korpusie; wejście audio macOS ustawione na mikrofon wbudowany, poziom wejścia bez zmian.
- Osobna baza na test 2, żeby statystyki nie mieszały się z testem 1 (wyniki testu 1 są już w `results/live/test1/`): przed startem API przenieś starą bazę, np. `mv data/api/voice_access.db data/api/voice_access_test1.db` (nie commitować, `*.db` jest w `.gitignore`).
- `python -m src.api.main`, potem http://127.0.0.1:8000/; `GET /health` musi zwrócić `replay_enabled: true`.
- Ta sama przeglądarka (i jej wersja) do rejestracji i wszystkich prób; jej nazwę i wersję dopisz w `PLAN.md` przy wynikach testu 2.
- Rejestracja `spk01` w przeglądarce: mowa swobodna, ok. 20–30 cm od mikrofonu.
- Scenariusz ustawiaj w polu „Scenariusz” przed każdą próbą; po wyniku zapisz numer próby, CM score i decyzję CM z odpowiedzi.

Scenariusze (etykieta w UI → liczba prób):
1. `genuine` (≥ 20): właściciel czyta wyświetlone cyfry na żywo, ok. 20–30 cm od mikrofonu.
2. `wrong_digits` (5): właściciel na żywo czyta inny ciąg cyfr niż wyświetlony.
3. `impostor`: tylko jeśli inna osoba podpisała zgodę (`docs/consent_form.md`); czyta wyświetlone cyfry. Bez zgody pomiń.
4. `replay` A (5): stare nagranie cyfr właściciela (klip z korpusu) odtwarzane z telefonu z 20 cm. Spodziewane odrzucenie przez cyfry (inny ciąg niż wyzwanie), niezależnie od CM.
5. `replay` B (≥ 10), atak silny: po pojawieniu się wyzwania przeczytaj te cyfry do dyktafonu telefonu (strona nagrywa dopiero po kliknięciu, więc nie trzeba odchodzić od laptopa); potem kliknij nagrywanie na stronie i odtwórz nagranie z telefonu z 20 cm, wszystko w czasie TTL wyzwania (`api.challenge_ttl_seconds`). Cyfry są poprawne, więc odrzucić może tylko CM (lub spadek wyniku ECAPA). UI nie ma pola notatki: wszystkie próby B wykonaj w jednym bloku, bez innych prób pomiędzy, i zapisz zakres czasu oraz numery pierwszej i ostatniej próby (A i B mają tę samą etykietę `replay`; rozdzielenie po `id`/`created_at_iso` w `attempts.csv`).
   - Próba, która wygasła (`expired`), nie liczy się do 10; powtórz ją.
   - Nagrania z dyktafonu usuń z telefonu po teście.

Po teście:
```
python -m src.eval.live_stats --out results/live/test2/
```
Zakres prób B (id lub czas) oraz nazwę i wersję przeglądarki dopisz w `PLAN.md` przy wynikach testu 2.
