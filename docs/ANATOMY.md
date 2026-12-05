# Facial anatomy for portrait editing

This is the knowledge the engine is built on, and the reason its edits should look natural.
The code version of this document is `portrait_ai/anatomy/facs.py`.

## 1. Why muscles, not pixels

The face's skin sits on about 20 pairs of thin *mimetic* muscles. Unlike most muscles,
they attach to the skin, not only to bone. So each expression is a small number of muscles
pulling the skin along fixed directions, from **origin** (the fixed end, usually bone) to
**insertion** (the moving end, usually skin or another muscle).

So an editor that knows the muscles can:
- change an expression by moving skin **along the real pull direction**, instead of
  free-form warping that slides features in directions no muscle can pull;
- know which **wrinkles and folds** belong to an expression. They are the skin bunching
  at right angles to the muscle's pull.
- tell a **genuine** expression from a posed one, and avoid edits that turn one into the other.

The standard description of all of this is **FACS**, the Facial Action Coding System
(Ekman & Friesen 1978; Ekman, Friesen & Hager 2002). It splits every visible movement
into *Action Units* (AUs), each made by one muscle or a small group.

## 2. Muscle map

The **AU** column shows which Action Unit drives each muscle. In the code each muscle is
drawn as a path of mesh landmarks from origin to insertion (see `MUSCLES`).

| Muscle | Origin → insertion | AU | Visible effect | Editing consequence |
|---|---|---|---|---|
| Frontalis, medial | galea aponeurotica → skin of inner brow | AU1 | inner brow up, central forehead lines | sad/worried look; keep its lines when AU1 is active |
| Frontalis, lateral | galea → skin of outer brow | AU2 | outer brow up, lateral forehead lines | surprise; AU2 alone looks theatrical |
| Corrugator supercilii | medial superciliary arch → mid-brow skin | AU4 | brows down and together, vertical "11" lines | concentration/anger; smoothing these lines softens anger |
| Procerus | nasal bone → skin between brows | AU4/AU9 | horizontal line at nose bridge | |
| Orbicularis oculi, orbital | medial orbital rim, ring around eye | AU6 | cheek lifts, lower lid bulges up, **crow's feet**, lateral brow dips | **Do not erase crow's feet on a smiling face**: they are what makes the smile read as real |
| Orbicularis oculi, palpebral | eyelids | AU7, AU45 | lids tighten / close | squint vs. blink distinguished by timing |
| Levator palpebrae superioris | lesser sphenoid wing → upper lid | AU5 | wide eyes | "eye opening" edits should mimic this: the upper lid lifts, the lower lid stays |
| Levator labii sup. alaeque nasi | frontal process of maxilla → nostril and upper lip | AU9 | nose wrinkle, nostril flare | disgust |
| Levator labii superioris | infraorbital margin → upper lip | AU10 | upper lip up, **deepens the nasolabial fold** | fold depth should follow AU10/AU12, not be removed uniformly |
| Zygomaticus minor | zygomatic bone → upper lip | AU10/11 | lateral upper lip lift | |
| Zygomaticus major | zygomatic bone (lateral) → modiolus (lip corner) | AU12 | lip corner pulled **up and back** toward the cheekbone | "more smile" means moving the corner along this line, not straight up |
| Levator anguli oris | canine fossa → modiolus | AU12/13 | lip corner lift (deep) | |
| Buccinator | molar alveoli and pterygomandibular raphe → modiolus | AU14, AU34 | dimples, cheek pressed to teeth, cheek puff | one-sided AU14 is the contempt marker |
| Risorius | parotid fascia → modiolus | AU20 | lips stretched sideways | fear / tension |
| Orbicularis oris | sphincter around the lips | AU18, 22, 24, 28 | pucker, funnel, press, suck | |
| Depressor anguli oris | mandible (oblique line) → modiolus | AU15 | lip corners down | sadness; lifting the corners without relaxing it looks forced |
| Depressor labii inferioris | mandible → lower lip | AU16 | lower lip down | |
| Mentalis | incisive fossa of mandible → chin skin | AU17 | chin raised and dimpled ("orange peel") | doubt/sadness; don't smooth the chin texture away |
| Masseter (and jaw openers) | zygomatic arch → mandible angle | AU26 when it relaxes | jaw drop | jaw-line slimming should not move the mandible angle when the jaw is open |
| Platysma | chest fascia → lower face | AU20/21 | neck cords, lower face pulled down | |

## 3. Emotions as muscle combinations

These are Ekman and Friesen's EMFACS prototypes, as used in `EMOTION_PROTOTYPES`:

| Emotion | AUs |
|---|---|
| Happiness | 6 + 12 |
| Sadness | 1 + 4 + 15 |
| Surprise | 1 + 2 + 5 + 26 |
| Fear | 1 + 2 + 4 + 5 + 7 + 20 + 26 |
| Anger | 4 + 5 + 7 + 23/24 |
| Disgust | 9 (or 10) + 15 + 16 |
| Contempt | **one-sided** 12 / 14 |

An emotion is only convincing when its AUs fire **together**. The scorer rewards complete
combinations and damps partial ones. Partial combinations are what make an edited
expression look "off".

## 4. How muscles move over time (for video)

Every muscle action has three phases: **onset** (contracting), **apex** (held) and
**offset** (relaxing). `temporal.movement_events` measures them for each AU, relative to the
person's resting baseline.

The findings below come from research on spontaneous versus posed expressions (e.g. Ekman
& Friesen 1982; Frank, Ekman & Friesen 1993; Schmidt et al. 2006). We use them as
**priors**; Phase 2 measures them on data.

- **Spontaneous smiles** have smoother onsets, and the apex and offset durations fit
  together naturally. **Posed smiles** tend to start more abruptly, can be more asymmetric,
  and often lack AU6.
- **Blinks** last about 100–400 ms. Any edit that changes the eyes must track blinks frame
  by frame, or the lids will "swim".
- **Micro-expressions** are full expressions that last only about 1/25 to 1/5 of a
  second. Heavy temporal smoothing erases them. The One Euro filter is used because it
  smooths jitter while letting fast motion through.
- Real faces rest **slightly asymmetric**. Mirroring a face to make it symmetric reads as
  uncanny, so edits should keep each person's own asymmetry.

## 5. Where the tracker and anatomy disagree (cross-talk)

MediaPipe blendshapes describe surface shape, not muscles. Things we found and corrected
(`facs._crosstalk`):

1. **The tracker misses AU6.** MediaPipe almost never fires `cheekSquint`. A genuine
   smile shows up instead as `eyeSquint` + `browDown`, which would read as lid-tightening
   plus frowning (AU7 + AU4), i.e. anger. During AU12 we credit these to AU6. On the
   test portrait, this changed the result from "happiness 0.33 / anger 0.29 / genuineness
   0%" to "happiness 0.82 / anger 0.09 / genuineness 92%".
2. **AU10 is over-reported during big smiles.** A strong AU12 lifts the upper lip
   mechanically, so `mouthUpperUp` over-reports AU10. We damp it while smiling.

These rules are still the fallback, and they feed the learned decoder as inputs (see 6).

## 6. What Phase 2 learned from data

Full numbers: [PHASE2_RESULTS.md](PHASE2_RESULTS.md) and [TIMING.md](TIMING.md).

- **Left/right is settled.** MediaPipe's `...Left` means the subject's left (ARKit
  convention). Over 1,636 frames, left-minus-right eye closure in the geometry correlates
  +0.69 with `eyeBlinkLeft − eyeBlinkRight`, and lip-corner lift correlates +0.35 with
  `mouthSmileLeft − mouthSmileRight`.
- **A learned decoder beats the hand rules by 40%.** It is a small neural network whose
  inputs are the 52 blendshapes, 37 pose-free anatomical distances (`anatomy/geometry.py`)
  and the 21 rule AU values. It was trained on FACS intensities from the LibreFace teacher
  over 480 RAVDESS clips (8 actors). On actors it never saw, the mean Pearson r rises from
  0.45 to 0.64. The biggest gains are where blendshapes carry little anatomy: lips part
  (AU25) 0.42 → 0.92, nose wrinkler (AU9) 0.05 → 0.56, lip corner depressor (AU15)
  0.12 → 0.51, chin raiser (AU17) 0.28 → 0.52.
- **The anatomy rules still win on brows and lids** (AU4, AU5), so the engine keeps them
  there. Rules and learning work best together: giving the rule AUs to the network as
  inputs raised it from 0.51 to 0.58 in early tests.
- **Emotion is easier to read from muscle groups than from single muscles.** A classifier
  on clip-level AU statistics recognizes 7 acted emotions at 54% on unseen actors (chance
  20%), against 28% for the Phase 1 prototype rules. Happy (83%) and disgust (72%) are
  easiest. Fear and surprise are hardest and mostly confused with each other; both raise
  the brows and widen the eyes.
- **Stronger emotion means more secondary muscles, not a stronger main one.** See
  TIMING.md. For editing, this means "intensify" should recruit the secondary AUs.
- **Intensity calibration.** Training to minimize squared error shrinks strong expressions
  toward the average. Quantile mapping restores the teacher's range (strong-frame bias for
  AU12 −0.47 → −0.31). Isotonic regression was tried first and made the bias worse.

## 7. Known limits and next questions

- **No strong Duchenne smiles in the training data.** RAVDESS smiles are speech smiles,
  with AU6 around 1/5, so the decoder still under-grades broad smiles (sample portrait:
  AU6 1.9 vs teacher 3.3). An out-of-range guard leans on the rules when the rule AU is
  beyond its training range. The real fix is data with broad, posed and spontaneous
  smiles, e.g. the user's own footage.
- **True expression timing is not measured yet.** RAVDESS actors talk throughout, so the
  measured "events" are speech pulses. Onset/apex/offset needs clips that start neutral.
- **The teacher is itself imperfect** (LibreFace reports r = 0.63 against human FACS
  coders on DISFA), and its labels limit everything learned from it.
- **Licence:** the learned decoder is non-commercial (see DATA.md).

## 8. How the edits use the anatomy (Phase 3)

- **Expression edits are muscle contractions.** Each AU pulls its insertion landmarks toward
  the muscle's origin, e.g. the zygomaticus major pulls the lip corner up and back toward
  the cheekbone, not straight up (`edits/warp.py`). A smooth thin-plate warp moves the skin,
  with all other landmarks pinned. Muscles can't relax below rest, so "relax" is capped at
  the current level.
- **Muscles interact.** AU1 + AU4 (sadness, fear) make the oblique brow, with the inner
  corners raised and drawn together; adding the two pulls naively cancels them out.
- **Genuine vs posed.** `--smile` adds the cheek raiser (AU6) at 0.7 × the lip-corner pull
  by default, because a smile without AU6 reads as posed (section 3).
- **Intensify = recruit more muscles.** The secondary AUs come from the Phase 2 finding
  that stronger emotions add muscles rather than strengthening the main one.
- **Retouch protects active expression lines** (crow's feet with AU6, forehead lines with
  AU1/AU2, glabellar lines with AU4, nasolabial folds with AU10/AU12, chin dimpling with
  AU17), so smoothing doesn't turn a genuine expression into a posed-looking one.
- **Verification is anatomical.** After an edit, the muscle's own distance is re-measured
  (brow height, brow gap, lid height, mouth-corner height) in SD of natural variation from
  27k RAVDESS frames.
- **Limit:** a warp moves skin but can't create the creases a real contraction makes, so a
  face recognizer reads warped brows and lids more weakly than real ones.
