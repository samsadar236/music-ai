# AI_USAGE

Which AI tools were used, what was delegated, what was reviewed line by line, and
concrete cases where the AI was wrong or subtly off and how it was caught.
(They grade the review, not the abstinence — fill this honestly as you build.)

## Tools used
- Claude Code (Claude Sonnet 5.5) wrote Parts 1 and 2 code, tests and docs in this branch; the human owner reviews and merges.

## Delegated vs reviewed line-by-line
- **Delegated:** repo scaffold, docstrings, markdown plans, research summarisation.
- **Reviewed line-by-line:** the grid refinement maths (tempo fit, drift), the
  sync time-map construction, anything that touches sample indices or the reported
  metrics. (These must be correct, so they are not trusted blindly.)

## Cases where the AI was wrong / subtly off (need ≥ 2 real ones)
All of these were in code the AI (Claude) wrote in this build; how each was caught is stated.
1. **Constant-tempo test hid tempo steps.** First draft classified constant-vs-variable using the outlier-rejecting fit; beats in the second half of a tempo step are "outliers", so a variable track looked constant. Caught by re-reading the code before running; fix: plain least squares for the test.
2. **Ramp not resolved.** Change-point segmentation on the inter-beat-interval series cannot see a slow accelerando (per-beat step < noise): 226 ms error. Caught by a unit test; fix: select knots in beat-position space.
3. **Bar length said 2/4 on a 4/4 clip.** Mode of tracker downbeat gaps; the tracker also tags a loud mid-bar kick as a downbeat. Caught by running real Beat This! on the demo (downbeat F 0.667 *below* raw 0.778), then inspecting activations (0.995 vs 0.54). Fix: vote on downbeat activation.
4. **Vacuous sync metric.** An "unsynced baseline" printed median 0.0 ms because only one kick fell in the 30 ms match window. Caught by the suspicious zero; fix: always report matched count and warn below 80%.
5. **Boring-section heuristic invented sections.** z-scoring a uniform track still yields a "lowest" window (0.9 std). Caught by my own uniform-track test; fix: require an absolute dB/activity drop.
6. **Splice crashed/mis-sized at file edges.** `np.clip` with lo>hi silently returned garbage when repeating the whole clip; output length was wrong. Caught by the planner/splice length guard in a session run; fix: dip-to-zero fallback + regression tests.
7. Test-side slips (not product bugs): a wrong sample count, a fixture that was not actually discontinuous, a fade assertion ignoring the last beat's tail. Also an over-strict "<= 1.05x source slope" click criterion: a crossfade between different phases of a low tone legitimately exceeds it; replaced with a criterion tied to the hard-cut jump.

> Keep these concrete and specific — "it hallucinated an API" is weaker than
> "it used `librosa.beat.beat_track` returning frames where the code assumed
> seconds; caught when click audition landed a bar early."
