# AI_USAGE

Which AI tools were used, what was delegated, what was reviewed line by line, and
concrete cases where the AI was wrong or subtly off and how it was caught.
(They grade the review, not the abstinence — fill this honestly as you build.)

## Tools used
- _e.g._ Claude / Cursor / Copilot — for scaffolding, boilerplate, and research synthesis.

## Delegated vs reviewed line-by-line
- **Delegated:** repo scaffold, docstrings, markdown plans, research summarisation.
- **Reviewed line-by-line:** the grid refinement maths (tempo fit, drift), the
  sync time-map construction, anything that touches sample indices or the reported
  metrics. (These must be correct, so they are not trusted blindly.)

## Cases where the AI was wrong / subtly off (need ≥ 2 real ones)
1. _TODO — record a real case, e.g. an off-by-one in beat→bar indexing, or a
   tempo-doubling the tracker produced that was caught by listening to the click
   audition._
2. _TODO — e.g. a sync stretch that looked right numerically but flammed on the
   kick, caught by the kick-onset verifier / by ear._

> Keep these concrete and specific — "it hallucinated an API" is weaker than
> "it used `librosa.beat.beat_track` returning frames where the code assumed
> seconds; caught when click audition landed a bar early."
