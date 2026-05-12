# ClipAI Reframer v3 — Option B Patch

## What changed

This is v3 with the speaker-identification scoring rebalanced.

### The problem with stock v3

v3's scoring during speech was:

```
score = motion * 10.0 + mouth_motion * 5.0 + area * 0.00001
```

The theory was "speakers move, listeners sit still." In practice, this
penalized speakers who are smaller in frame or who hold relatively still
while talking — a fidgety listener can win on raw head motion.

### Option B: mouth-first hybrid

This patch keeps every other v3 improvement (YuNet, the safety pass, the
new smoother passes, 5 fps sampling) and only changes the speech-time
scoring formula:

```
score = mouth_motion * 15.0 + motion * 2.0 + area * 0.0001
```

Mouth motion is now the dominant signal — it is the actual speech evidence
on the face. Head motion is a tiebreaker between faces with similar mouth
activity. Area gets a small but non-zero weight (0.0001 vs v3's 0.00001),
matching v2-era behavior, so a smaller talking face still beats a larger
fidgeting listener.

Silence-time scoring is unchanged from v3.

### Sites changed

The same hybrid formula is applied at every place that picks "the best
face" during speech:

1. `Planner._s1_single_focus` — primary single-speaker tracker
2. `Planner._s2_speaker_switch` Method 2 — no-diarization fallback
3. `Planner._validate_face_in_crop` — post-strategy validation pass
4. `Planner.generate` safety pass 1 — corrects existing keyframes
5. `Planner.generate` safety pass 2 — inserts missing keyframes
6. GUI live preview renderer — keeps the on-screen overlay consistent
   with what the export will produce

### Expected behavior change vs stock v3

- Small but actively talking faces are now correctly chosen over larger
  but quieter faces during speech.
- Fidgety listeners no longer hijack the crop while someone else is
  speaking.
- Audio diarization (S2 Method 1) still takes absolute priority when
  available; this patch only affects fallback scoring and S1.
- Silent scenes behave identically to stock v3.

### Audio diarization unchanged

If pyannote diarization is loaded, S2 still uses it as the authoritative
speaker source. The scoring formula here only matters when diarization
isn't available or when the active speaker isn't mapped to a face track.
