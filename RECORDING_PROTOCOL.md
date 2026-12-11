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
