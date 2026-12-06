# Phase 6 results: audio tools on signals with known answers

## Music analysis (synthetic track: 120 BPM, A minor progression Am-F-C-G)

* tempo: **120.2 BPM** (true 120)
* beats: 39 found (true 40); 100% within 70 ms of a true beat
* key candidates: F major (0.57), C major (0.53), A minor (0.52) (true: A minor / C major, same notes; the progression Am-F-C-G is genuinely ambiguous)
* loudness: -24.5 LUFS; analysis took 13.6 s

## Speech noise reduction (RAVDESS speech + white noise)

* SNR before: **1.7 dB**, after: **5.3 dB** (7.1 s for 3.8 s of audio)

## Loudness normalisation

* music normalised to -14.3 LUFS (target -14), peak -1.2 dBFS (ceiling -1)

## Ducking

* music lowered by -9.9 dB while the voice speaks, -1.5 dB in pauses (target -12 / 0)

## Stem separation (Demucs htdemucs on speech + synthetic music)

* voice SI-SDR in the mix: **2.6 dB** -> vocals stem: **20.0 dB** (13 s on CPU for 3.8 s)
