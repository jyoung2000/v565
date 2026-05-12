# ClipAI Reframer v4 — Signal-Driven Universal Reframing

## Rev 7 — Universal methodology: no hardcoded genres, signal-derived behavior

Architectural rewrite. The reframer no longer classifies content into genres
(S1_single_focus, S2_speaker_switch, S3_dynamic_pan, S5_center) and applies
preset rules. Instead it **measures** the content's signal characteristics and
**derives** continuous parameters that control behavior. The same code path
handles podcasts, gaming, TV shows, sports, music videos — every content type
gets the right behavior because the parameters emerge from signal measurements,
not genre labels.

### Core principle: don't classify content — measure it

A human editor doesn't think "this is a podcast, apply podcast rules." They
watch, and their behavior naturally adapts. The reframer now works the same way.

**Removed**: `_classify()`, `_decide()` routing, `_s1_single_focus()`,
`_s2_speaker_switch()`, `_s3_dynamic_pan()`, `_s5_center()`,
`_has_speaker_tradeoff()`, `_max_stable_face_spread()`

**Added**: `SceneSignals` (continuous measurements), `AdaptiveParams` (derived
behavior), `_measure_global_signals()`, `_measure_scene_signals()`,
`_derive_params()`, `_decide_adaptive()` (one universal function)

### SceneSignals — what gets measured per scene

| Signal | What it measures | Range |
|---|---|---|
| face_density | Avg faces per sample | 0-10+ |
| face_persistence | Fraction of scene each track is visible | 0-1 |
| spatial_spread | Max face spread / crop width | 0-2+ |
| motion_energy | Avg frame-to-frame motion magnitude | 0-∞ |
| speech_density | Fraction of samples with active speech | 0-1 |
| speaker_alternation | How often dominant mouth-mover switches | 0-1 |
| face_area_ratio | Avg face area / frame area | 0-1 |
| motion_concentration | How spatially concentrated motion is | 0-1 |

### AdaptiveParams — what gets derived

| Parameter | Derived from | Effect |
|---|---|---|
| deadzone_px | stability_demand, action_demand | Min movement to trigger update |
| hold_ms | stability_demand, action_demand | Min time before switching targets |
| use_cut / transition_ms | speaker_demand, action_demand | Cut vs ease transitions |
| speaker_weight | speech_density, alternation | Mouth vs visual signal priority |
| anchor_blend | stability_demand, speaker_demand | Home position vs live tracking |
| responsiveness | action_demand, stability_demand | How fast to react to new targets |

### How different content naturally gets different behavior

**Podcast** (high face persistence, high speech, low motion):
stability_demand=0.85 → deadzone=62px, hold=720ms, anchor_blend=0.88, cuts on speaker switch

**Gaming** (low face density, high motion, low speech):
action_demand=0.75 → deadzone=15px, hold=200ms, responsiveness=0.85, linear transitions

**TV drama** (variable faces, medium motion, dialogue):
balanced demands → deadzone=35px, hold=450ms, ease transitions, moderate anchoring

No genre labels, no if/else branching. The math does the routing.

### YuNet landmark-based Mouth Aspect Ratio (MAR)

YuNet already outputs mouth corner + nose landmarks in the detection array
(det[8:14]) but these were previously ignored. Now extracted and used to compute
frame-to-frame mouth width and nose-to-mouth distance changes. This is a direct
speech signal — scale-invariant, lighting-invariant — replacing the old pixel-diff
of the lower 40% of the face bounding box which captured head turns and background
motion as false mouth activity.

### Audio-visual correlation for speaker identification

New `_extract_audio_rms()` computes per-100ms RMS energy from the audio track
(numpy only, no external deps). New `_correlate_audio_visual()` computes Pearson
correlation between each face track's mouth-motion time series and the audio
energy time series. The track with the highest positive correlation IS the speaker.
This provides pyannote-quality speaker identification without pyannote, without
HF tokens — just numpy.

### Watchability score

New evaluation metric measuring how "human-editor-like" the reframe feels:

| Component | Weight | What it measures |
|---|---|---|
| Hold quality | 35% | Do targets hold ≥0.5s? (vs jittery micro-movements) |
| Transition decisiveness | 35% | Are moves committed? (vs indecisive drifts) |
| Motion budget | 30% | Is total movement/min reasonable? (vs nauseating) |

Added to overall score formula at 20% weight. The evaluator now has 7 axes:
face coverage (25%), saliency (20%), watchability (20%), centering (10%),
stability (10%), cut coherence (10%), edge clean (5%).

### Changes carried forward from rev 6

Track consolidation, spatial pseudo-diarization, home-position anchoring, and
global speaker lock positions are all preserved and work with the new universal
architecture.

---

# ClipAI Reframer v3 — Option B + Recall (rev 6)

## Rev 6 — Track consolidation + spatial diarization + home-position anchoring

Rev 5 scored B (80.5/100) on the Tank vs Tyrese Verzuz video: face coverage
77%, saliency accuracy 69%, 257 problems. Three root causes identified and
fixed.

### Fix 1 — Cross-scene-cut track consolidation

**Problem**: 74 unique tracks for a 2-person podcast. Every scene cut (83 of
them) spawned new track IDs because the tracker reset context across histogram
discontinuities. The same person in the same seat got dozens of different track
IDs, fragmenting mouth-motion signals and causing the speaker lock to report
"0 track-speaker links."

**Fix**: New `_consolidate_tracks_across_cuts()` post-processing pass runs
after all face detection is complete. For each scene cut, matches tracks
active shortly before the cut to tracks appearing shortly after based on
spatial proximity (within 2.5x face width). Merges by reassigning post-cut
track IDs to the canonical pre-cut track ID throughout the face timeline.
Result: 74 tracks → ~2-5 for podcast content.

### Fix 2 — Spatial pseudo-diarization (pyannote fallback)

**Problem**: Without pyannote.audio installed, the track_speaker_map stayed
empty. The mouth-motion heuristic couldn't build track→speaker links because
tracks were fragmented (fix 1 prerequisite). Even after consolidation, there
was no mechanism to build speaker identity from spatial position.

**Fix**: New `_build_spatial_speakers()` activates when pyannote is unavailable
and track_speaker_map is empty. Clusters real tracks by median X-position,
finds the largest spatial gap, and splits into SPEAKER_LEFT/SPEAKER_RIGHT
groups. Builds a speaker_timeline from per-sample mouth motion — at each
timestamp, the track with the most mouth motion determines the active spatial
speaker. This feeds directly into the existing speaker lock and S2 systems.

### Fix 3 — S2 home-position anchoring

**Problem**: S2_speaker_switch used per-frame face center (`f['cx']`) for crop
positioning. On a 2-person podcast where both faces are visible, the crop
drifted toward the center between speakers as the active face made small head
movements. The 9:16 preview showed empty couch between two faces instead of
the active speaker.

**Fix**: S2 now anchors crop positions to each track's **home position** (the
median cx computed across all appearances), with only 20% blend of the actual
per-frame position for subtle natural tracking. Additionally, S2 no longer
calls `_validate_face_in_crop` — that validation was re-centering on "most
salient face" which could pick the wrong person and undo the home-position
anchor. Speaker lock remains the final positioning authority.

### Fix 4 — Speaker lock uses global home positions

**Problem**: The speaker lock computed anchor_x from the per-segment median
of the speaker track's positions. For the same person speaking in different
segments, anchor_x varied slightly due to head position at that moment.

**Fix**: Speaker lock now precomputes a global home position per track (median
cx across the entire video) and uses that for all segment anchors. Same person
= same crop position = no inter-segment jitter.

### Expected impact on scoring

| Metric | Rev 5 | Expected |
|---|---|---|
| Face coverage | 77% | 90%+ (consolidated tracks = stable coverage) |
| Saliency accuracy | 69% | 85%+ (speaker lock actually links to tracks) |
| Problems | 257 | <100 (home anchoring eliminates dead-space crops) |
| Grade | B (80.5) | A (90+) |

---

# ClipAI Reframer v3 — Option B + Recall (rev 5)

## Rev 5 — Lever A + B + C: detection + classifier + speaker lock

Rev 4 reduced phantoms but didn't fix the core failure: the planner kept
routing nearly every scene to S2_speaker_switch and the crop kept landing
on toys/figurines or between two real faces instead of on whoever was
actually talking. Rev 5 fixes all three layers at once.

### Lever A — head-zone gate on person bboxes

The rev 4 person-bbox gate accepted any face whose center fell inside or
slightly above a YOLO person bbox. That let toys and figurines pass
whenever they sat near a seated person — their bbox-center fell inside
the person's body region. Real heads sit in the **upper portion** of a
person bbox.

The new gate requires:
- Face center horizontally inside the person bbox
- Face center vertically in the head zone: from 10% above the bbox top
  to 35% down from the bbox top
- Face area ≤ 40% of the person bbox area (rejects bbox-sized phantoms)

Faces that fall in the chest/torso/leg region of a person bbox now get
dropped. This is what kills the toy-on-table-next-to-seated-person case.

### Lever B — classifier requires actual speaker tradeoff

Rev 4's S2 routing rule was "≥2 stable tracks spread apart." That over-
fired because two visible tracks doesn't mean two speakers. The new rule
adds `_has_speaker_tradeoff(samples, stable_tracks)`: scans the scene's
speech-active samples, finds which stable track is the dominant
mouth-mover at each speech moment, and only returns True if at least two
distinct tracks each "win" the speaker contest in different samples.

Specifically:
- Each speech-active sample picks the stable track with the highest
  mouth_motion as that sample's "speaker"
- A track must accumulate at least 4 sample-wins AND be at least 25% as
  active as the dominant talker
- Below that, one track is clearly the talker and the others are just
  listeners → fall through to S1_single_focus on the dominant talker

Effect on the Verzuz test clip: most long scenes (which previously
all routed to S2) should now route to S1, locked onto whoever is
actually speaking.

### Lever C — speaker-locked utterance segments (THE BIG ONE)

The architectural change. Whisper produces transcript segments — natural
utterance boundaries (one continuous speech bit per segment). For each
segment, we now:

1. Sum cumulative mouth motion per real-track during that segment
2. Pick the track with the highest cumulative mouth motion as that
   utterance's speaker
3. Require minimum cumulative motion (scales with segment length) to
   count as a confident lock
4. Compute the median cx position of the speaker during the segment
   and convert to a locked anchor_x crop position
5. Insert a hard-cut keyframe at the segment start snapping to anchor_x
6. Override every existing keyframe inside the segment with anchor_x

The result: during one person's utterance, the crop sits on them.
At the end of their utterance (Whisper segment boundary), it cuts
cleanly to wherever the next speaker is. No mid-sentence drift, no
reactions to fidgety listeners, no interpolation between two faces.

The safety pass is also taught about locks — Pass 1 leaves locked
keyframes alone (no second-guessing), Pass 2 doesn't insert competing
keyframes inside locks.

### Why locks beat per-sample scoring

Per-sample scoring (everything before rev 5) asks "who's the speaker
RIGHT NOW?" with a 200ms window. The answer fluctuates: a listener who
nods or laughs briefly outscores the actual speaker for one sample and
the crop jumps. Locks ask "who's the speaker for THIS WHOLE UTTERANCE?"
with a 1-5 second window. That answer is stable. The lock holds the
crop on the right person for the entire sentence, then cuts on
sentence boundaries.

This is why the result feels "snappy": cuts happen at meaningful
audio-aligned boundaries (utterance ends), not at arbitrary motion
spikes within an utterance.

### Behavior on the Verzuz test clip

- Track count should drop further from 120.
- Most multi-person scenes should route to S1 (one talker dominates)
  rather than S2 (genuine back-and-forth).
- Crop should sit on the actively-speaking person for entire sentences,
  cut crisply when speaker changes.
- The intro card (toys + figurines): with head-zone gating, toys should
  no longer pass. If no people are clearly talking, the crop centers.
- Fewer total keyframes (the lock-anchor pattern produces one keyframe
  per utterance instead of dozens of drifting positions per scene).

### What this build does NOT change

- Option B speaker scoring (mouth-first during speech) — still applied
  in the unlocked fallback paths.
- Three-pass YuNet detection union (full + tile + YOLO-assisted).
- Real-track filter (≥25 samples globally).
- Detection resolution scaling.
- Smoother passes (anti-jitter, merge).

### Tradeoffs

- If Whisper transcribes wrong (silence falsely transcribed, or speech
  missed entirely), the lock map will be wrong for that segment. The
  unlocked fallback handles those cases.
- A scene with no transcript segments and no clear speaker has no lock,
  so it falls through to existing S1/S2/S5 behavior.
- The system still requires Whisper to run successfully. If audio
  extraction fails, no locks are built and behavior reverts to rev 4.
- Performance: lock building is O(samples × locks) and runs once per
  plan generation. Negligible compared to perception time.

---

## Rev 4 carry-forward — phantom-face elimination via person-bbox gating


### How the gate works

In the YuNet detection cascade, `_get_person_bboxes` runs YOLO once per
frame and caches the person bboxes. After all three detector passes
(full-frame, YOLO-assisted, tiled) finish, `_gate_by_person_bboxes`
discards any face whose center isn't inside or within 10% slack of a
person bbox.

- Faces inside person bboxes: kept (real people).
- Faces near person bboxes (within 10% slack on the top edge for
  under-framed heads): kept.
- Faces nowhere near a person: dropped (toys, posters, art, edge
  artifacts, distant background figures YOLO didn't classify as person).
- If YOLO finds zero people in a frame (rare — graphic-only intro
  card with no humans visible), the gate is skipped so we don't lose
  everything.

YOLO was already running once per frame in the YOLO-assisted YuNet
path. Rev 4 just hoists that inference up so all three detector passes
benefit, with no extra YOLO cost.

### Real-track filter — phantom planning prevention

Even with detection-time gating, some phantom tracks survive (briefly
overlapping people, edge cases). The Planner now precomputes a set of
"real" tracks: those with ≥25 cumulative samples (≥5 seconds of screen
time) across the entire video. Both `_classify` and the safety pass
ignore tracks not in this set.

This kills the rev 3 over-routing to S2_speaker_switch where short-lived
phantom tracks satisfied the per-scene stability threshold by firing
together for a brief window. A real person on a panel is on screen
for at least several seconds total, even briefly. A phantom that
appears in 12 consecutive samples of one scene but never elsewhere
in the 10-minute video is no longer a "stable subject."

### Safety pass scoped to real tracks

The safety pass's keyframe-correction and keyframe-insertion passes
both now look at `_real_faces_at(t)` instead of all detected faces.
Rev 3's safety pass inserted 489 corrective cuts on the test clip
because it was "fixing" the crop to land on phantom toy detections.
Rev 4's safety pass should produce far fewer inserts (target: <100
on this clip), all of them onto actual humans.

### Expected behavior on the Verzuz test clip

- Track count drops from 149 toward 30–50.
- Most scenes route to S1_single_focus or S5_center for the intro
  graphic; S2_speaker_switch only for actual conversational scenes
  where two real people clearly trade off.
- The intro graphic with toys: the S5_center fallback should run
  because no person bboxes are detected on the toys. The crop centers
  on the frame instead of slamming to the right edge.
- Safety pass corrections should drop from ~400+ to <100.
- No regression in samples-with-faces (still target 80%+).

### Performance cost

Adding `_get_person_bboxes` as a separate inference per frame is a tiny
cost on top of what was already happening — YOLO was already running
in the YOLO-assisted path; we now just call it once and reuse the
result. The full-frame and tiled paths gain a per-face point-in-rect
test. Net: perception time should be the same or slightly faster than
rev 3 because YOLO is no longer called twice per frame.

---

## Rev 3.1 — GUI face counter (carry-forward)

The GUI's `Faces: N` indicator now falls back to the nearest non-empty
sample within 2 seconds when the exact sample is empty. Boxes from the
fallback render in a slightly dimmer green and the label reads
`Faces: N (~Tms)` so you can see this is interpolated context.

## Rev 3 — track fragmentation hotfix (carry-forward)

Temporal filter rewritten with 3-sample lookback, scene-cut empty-history
guard, tightened linking distance. Per-detector thresholds raised.
Corroboration boost narrowed to require full-frame YuNet.
`_classify` stability raised to 25% / 5-sample floor.

Rev 2 fixed the tier-overwrite bug, so the multi-detector union finally ran.
But it ran *too* well: 7,368 detections across 3,030 samples (3.5 faces per
sample on average), 170 unique tracks for a panel show with maybe 6 actual
people, and every single scene routed to `S2_speaker_switch`. The Verzuz
test clip turned into a strobing mess because the planner believed every
scene had multiple speakers cutting between each other.

### Root causes

1. **Temporal filter accepted unfiltered faces after empty samples.** The
   stock filter said "no previous detection? accept everything." With
   three detectors firing per frame, every scene cut dumped a flood of
   ghost detections into tracking unchecked.
2. **The filter only looked back one sample.** A real face missed for
   one frame would fail confirmation, while a ghost firing for two
   consecutive frames passed. Selectively favored phantoms.
3. **Corroboration boost was too generous.** When tiled YuNet and
   YOLO-assisted YuNet *both* hallucinated at the same edge of the
   frame, the dedupe rewarded the agreement with a +0.05 confidence
   bump and treated it as a high-confidence face. Both detectors share
   a "small face / edge effect" failure mode, so their agreement is
   correlated, not independent evidence.
4. **Per-detector thresholds were too low.** 0.20 for YOLO-assisted
   YuNet and 0.25 for tiled YuNet were tuned for "find every face"
   without regard for how that interacts with ghosts in busy
   backgrounds (album art, posters, toy figurines on the table).
5. **`_classify` stability threshold too lax.** A track appearing in
   15% of a scene's samples counted as "stable." A ghost that fires
   for 4 consecutive samples in a 25-sample scene cleared the bar.
   Two ghosts with different track IDs → spurious S2 routing.

### Fixes

- **Temporal filter rewritten:** looks back across the last 3 samples
  (~600ms at 5 fps), requires a near-position match in any of them.
  Linking distance tightened from 3.0 → 2.5 face widths. After scene
  cuts (no history), the current sample must contain ≥2 coherent faces
  before any are accepted — single-face detections after empty windows
  are the highest-risk false positives.
- **Recent-faces history window** bumped from 3 → 4 samples to feed
  the new lookback.
- **YOLO-assisted YuNet threshold** raised from 0.20 → 0.25.
- **Tiled YuNet threshold** raised from 0.25 → 0.32.
- **Corroboration boost narrowed:** only applied when full-frame YuNet
  is one of the corroborating sources. tile + yolo agreement alone no
  longer triggers a boost.
- **Dedupe overlap threshold** tightened from 30% → 25% IoMin to merge
  near-duplicate ghosts more aggressively.
- **`_classify` stability** raised from 15% to 25% of scene samples,
  with an absolute floor of 5 samples regardless of scene length.

### Expected behavior after rev 3

- Track count should drop from 170 back toward 25–40 for this clip.
- Scene routing should diversify again: most scenes back to S1
  (single-focus tracking), with S2 reserved for actual speaker-switch
  conversations between two clearly-tracked subjects.
- Detection counts per sample should drop from 3.5 to closer to 2.0.
- Perception time will be similar to rev 2 (~11 minutes for this 10-min
  4K clip on your hardware).
- Faces detected per sample should remain high (target: 80–95% of
  samples have at least one face). If samples-with-faces drops below
  60%, the thresholds went too far and need easing back.

---

## Rev 2 carry-forward

- `__init__` no longer overwrites the YuNet tier when YOLO loads.
- `detect()` has explicit branches for all four tier states.
- Detection resolution scales with source: 1080p → 640px, 1440p → 960px,
  4K → 1280px wide.

## Rev 1 carry-forward

- Three-pass union detection (full-frame YuNet + YOLO-assisted YuNet +
  tiled YuNet) on the YuNet tier.
- Source-aware dedupe with priority: full-frame > tiled > YOLO-assisted.
- Mouth-motion and face-motion ROIs resized to fixed pixel sizes (96×96
  / 64×24) before differencing.
- Default confidence 0.45 → 0.30.

## Option B carry-forward

Speech-time face scoring: `mouth_motion * 15 + motion * 2 + area * 0.0001`,
applied at all six "best face" sites.

