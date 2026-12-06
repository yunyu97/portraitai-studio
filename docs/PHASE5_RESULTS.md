# Phase 5 results: portrait video editing

Test clip: RAVDESS actor 8, 1280x720, 30 fps, 3 s (90 frames), happy speech. CPU only
(4 threads, after Phase 4 training had finished).

| Recipe | Speed | Face flicker, original | Face flicker, edited | Ratio |
|---|---|---|---|---|
| retouch 0.5 + smile 0.3 | 1.80 fps | 10.22 | 8.99 | 0.88 |
| retouch 0.4 + pro retouch 0.8 + smile 0.3 + eyes 0.5 | 0.96 fps | 10.22 | 9.05 | 0.89 |
| retouch 0.5 + background blur 0.6 | 1.81 fps | 10.22 | 8.69 | 0.85 |

Flicker = mean absolute frame-to-frame change inside the face oval (grey levels). A ratio
below 1 means the edit adds no flicker; it removes some sensor noise.

How it stays steady:
- Landmarks and edit amounts are smoothed with One Euro filters.
- Expression edits are added on top of the person's own movement, so speech and blinks survive.
- Edits run on a face crop, and spot removal is off for video because it can pop between frames.
- Segmentation is computed every 15 frames.
- The original audio is copied into the output.

Speed history: the first version took about 16 s per frame (full-frame retouch). Editing a
face crop with a guided filter instead of a bilateral filter brought it to about 0.55 s per frame.

Photo edits (1024x820 portrait, after analysis): 0.20 s for retouch + smile, 0.38 s with
pro retouch.
