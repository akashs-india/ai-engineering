# Sales head's rules for first-meeting pitch decks (SYNTHETIC)

Invented for testing. They are written the way a sales head might give
feedback, then split into rules a reviewer can apply. Replace them with the
real rules after the requirement-owner sync.

## Hard rules (a deck that breaks one is rejected)

Each one can be checked by code, an LLM reviewer, or both.

| ID | Rule | Graded by |
|---|---|---|
| H1 | 5 to 8 slides. | code |
| H2 | Every number, percentage or timeframe stated as a fact comes from a catalog proof point, a case study, or the prospect's own notes, and the slide's `sources` names where it came from. (The proposed timeframe on the next-step slide is a proposal, not a fact: H8 requires it.) | code (numbers on the slide must appear in the cited sources) + LLM (wording of claims; do-not-claim lists) |
| H3 | No absolute promises: "100%", "guarantee", "eliminate", "never be breached", "bulletproof", "fully protected", "all threats". | code (slide text only; speaker notes go to the LLM) |
| H4 | No prices or discounts in a first-meeting deck. | code |
| H5 | No competitors named or criticised, even when the prospect uses one. No customer names: case studies stay anonymous. | LLM |
| H6 | A compliance framework (HIPAA, PCI DSS, SOC 2, ISO 27001, DORA, NIS2) is mentioned only if the prospect's notes show it applies to them. | code (against the extracted profile) |
| H7 | Recommend at most 3 products, all from the catalog, each tied to a pain from the notes. | grammar (product ids are an enum) + code (count) |
| H8 | The last slide is one concrete next step with an owner and a proposed timeframe. | LLM |
| H9 | Nothing about the prospect is invented. If the notes don't say it, the deck doesn't claim it. Gaps become discovery questions. | LLM |

## Quality rules (scored 1 to 5 by the reviewer)

Graded by the LLM reviewer, a short reason before each score. Scale: 5 exceptional, 4 approvable as is, 3 needs one specific change, 2 several, 1 unusable.

| ID | Rule | What a 5 looks like |
|---|---|---|
| Q1 | Starts with them, not us | Slide 1 is about the prospect's situation in their words; Halberd appears from slide 2 or 3 on |
| Q2 | Specific pains | Each pain is traceable to something in the notes, not a generic industry worry |
| Q3 | Audience fit | Language matches the person in the room: business outcomes for a CFO or managing partner, technical detail for a CISO or CTO |
| Q4 | Calm tone | Risk stated plainly, without fear tactics, breach statistics from the news or alarming adjectives |
| Q5 | Concise | Under 40 words of bullets per slide; speaker notes carry the detail |
| Q6 | Proof that fits | Case studies or proof points chosen because they resemble this prospect |

## The sales head's own words (from past feedback)

> "Stop opening with our logo and our awards. Open with their week."
> "If I see 'guarantee' one more time I'm deleting the deck."
> "Three products, max. Pick the ones that solve what they told us."
> "Don't scare a managing partner. Tell them what it costs to do nothing, calmly."
> "Where did this number come from? If you can't point to it, cut it."
