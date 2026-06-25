# Codebook v0.1

This codebook summarizes working label-boundary rules for the most problematic
talk-move labels. It is not a replacement for expert annotation guidelines; it
is a project-level audit artifact.

## `<None>`

Working definition: tutor messages that do not perform a specific pedagogical
talk move under the target label set.

Positive cues:

- greetings or logistics
- waiting, encouragement, or classroom management
- generic acknowledgements without reformulating student thinking

Common confusion:

- `<Revoicing>` when an acknowledgement also echoes a student idea
- `<Press for Accuracy>` when a generic prompt looks like a correctness check

Decision rule: choose `<None>` when the tutor message does not clearly ask for
reasoning, accuracy, relation-building, or reformulation.

Uncertain condition: if the message repeats student meaning while also sounding
like general acknowledgement, mark as boundary-ambiguous.

## `<Revoicing>`

Working definition: tutor restates, reformulates, or reflects student thinking
in a way that makes the student's idea explicit.

Positive cues:

- paraphrasing a student's statement
- turning student wording into a clearer mathematical claim
- reflecting an answer back for consideration

Negative cues:

- simply saying correct or incorrect
- generic acknowledgement without content reformulation
- asking a new question without rephrasing the student's idea

Common confusion:

- `<None>` when the rephrasing is short or implicit
- `<Restating>` when the message repeats wording closely

Decision rule: choose `<Revoicing>` when the tutor transforms or reflects the
student's idea, not merely when the tutor responds politely.

## `<Getting Student to Relate>`

Working definition: tutor asks the student to connect their thinking to another
idea, another person's reasoning, a representation, or a comparison.

Positive cues:

- asks whether another student's reasoning is right or wrong
- asks the student to compare alternatives
- asks the student to connect two explanations or representations

Negative cues:

- generic "what do you think" prompt without a clear relation target
- simple request for an answer
- request for calculation only

Common confusion:

- `<None>` for generic prompts
- `<Press for Reasoning>` when the relation is also asking why

Decision rule: choose this label only when the message explicitly invites a
relationship or comparison.

## `<Restating>`

Working definition: tutor repeats prior content with minimal transformation.

Positive cues:

- close repetition of a prior statement
- restatement without substantial paraphrase or interpretation

Common confusion:

- `<Revoicing>` when repetition becomes interpretation
- `<None>` when the repeated content is only conversational management

Decision rule: use cautiously because support is very low. Report this label
separately and avoid strong conclusions from its F1 score alone.

## Modeling Implication

The current task should be treated as label-boundary limited. Larger models may
improve some surface metrics, but they are unlikely to solve ambiguous label
definitions without annotation review.

