"""Step 2: generate. ProspectProfile (+ notes) -> a Deck, for all 8 prospects.

Run:  python -m uv run python steps/02_generate.py     (needs step 1's out/profiles/)
(8 calls on Haiku 5.5, a few cents; decks saved to out/decks/ for step 3)

What this step is about:
  1. A NESTED schema: a deck is a list of slides, each with bullets and sources.
     The grammar enforces the structure, and the product and source ids are enums
     built from the catalog, so a deck CAN'T name a product or source that
     doesn't exist (look at `recommended_products` in the sent schema).
  2. PROMPT CACHING applied (E01 step 8): the system prompt is
         [instructions] [catalog + rules + 3 past pitches  <- cache_control]
     identical for every prospect, so the first call writes it and the other 7 read
     it. The profile and notes come after the breakpoint, in the user message.
  3. A first look at quality WITHOUT a reviewer: the code checks from step 3 are
     run here only to count problems, nothing is fixed yet.

PREDICT FIRST:
  1. Cache: what will calls 2-8 show for cache_read_tokens? Same as call 1's write?
  2. How many of the 8 decks will pass every code check on the first try?
"""

import json
import time

from checks import code_checks
from data_io import OUT, prospect_files, read_notes, save_json
from models import ProspectProfile
from pipeline import generate

rows, start = [], time.perf_counter()
for path in prospect_files():
    notes = read_notes(path)
    profile = ProspectProfile.model_validate(
        json.loads((OUT / "profiles" / f"{path.stem}.json").read_text(encoding="utf-8")))
    deck, records = generate(profile, notes, path.stem)
    save_json(f"decks/{path.stem}.json", deck.model_dump())
    problems = code_checks(deck, profile, notes)
    rows.append((path.stem, deck, problems, records))

    print(f"\n=== {path.stem}: {profile.company} -> {deck.recommended_products} ===")
    for i, s in enumerate(deck.slides, 1):
        print(f"  {i}. {s.title}   [{', '.join(s.sources)}]")
        for b in s.bullets:
            print(f"       - {b}")
    print(f"  discovery questions: {len(deck.discovery_questions)}")
    for p in problems:
        print(f"  code check: {p['rule']} slide {p['slide']}: {p['reason']}")

print("\n| prospect | slides | products | sources/slide | code problems | cache write | cache read | uncached | out | cost |")
print("|---|---|---|---|---|---|---|---|---|---|")
for stem, deck, problems, recs in rows:
    r = recs[-1]
    srcs = sum(len(s.sources) for s in deck.slides) / max(len(deck.slides), 1)
    print(f"| {stem} | {len(deck.slides)} | {', '.join(deck.recommended_products) or '-'} | "
          f"{srcs:.1f} | {len(problems)} ({', '.join(sorted({p['rule'] for p in problems})) or '-'}) | "
          f"{r['cache_write_tokens']:,} | {r['cache_read_tokens']:,} | {r['input_tokens']:,} | "
          f"{r['output_tokens']:,} | ${sum(x['cost_usd'] or 0 for x in recs):.5f} |")
clean = sum(not p for _, _, p, _ in rows)
print(f"\nDecks passing every code check first time: {clean}/{len(rows)}")
print(f"Total: ${sum(x['cost_usd'] or 0 for *_, recs in rows for x in recs):.4f}, "
      f"{time.perf_counter() - start:.0f}s")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-06, claude-haiku-5-5, anthropic SDK 2.14.0, profiles from step 1 run 2.
# Code checks as they were BEFORE the fix below (they also scanned speaker notes).
#
# | prospect   | slides | products                    | code problems | cache write | cache read |
# |------------|--------|-----------------------------|---------------|-------------|------------|
# | p01 law    | 6      | mail, ir                    | H4 (false)    | 8,177       | 0          |
# | p02 bank   | 7      | cloud, compliance, ir       | H6 (true)     | 0           | 8,177      |
# | p03 3PL    | 6      | mdr, ir, exposure           | -             | 0           | 8,177      |
# | p04 edtech | 7      | compliance, cloud           | H6 (debatable)| 0           | 8,177      |
# | p05 retail | 6      | compliance, awareness, mail | H3 (false)    | 0           | 8,177      |
# | p06 clinic | 7      | identity, mdr, compliance   | -             | 0           | 8,177      |
# | p07 thin   | 4      | -                           | H1 (true)     | 0           | 8,177      |
# | p08 clash  | 7      | mdr, ir                     | -             | 0           | 8,177      |
# Total $0.0191 for 8 decks (~$0.0024 each), 150 s.
#
# Observations:
# - Predictions (cache reads? decks passing first time?): not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - Caching worked exactly as E01 step 8 predicts: call 1 wrote the 8,177-token
#   prefix (instructions + catalog + rules + past pitches); calls 2-8 read all of
#   it. Only the ~0.6-1.7k tokens after the breakpoint (notes + profile) were
#   charged at the full price. Output (3.6-6.3k tokens incl. thinking) is the cost.
# - The grammar did its part: every product and source id was a real catalog id
#   (they are enums), every deck had the required fields. 0 retries.
# - 3/8 decks passed every code check. Of the 5 flags, only 2 were real: p02 used
#   the SOC 2 case study in a bank deck where only DORA applies (H6), and p07 had
#   4 slides (H1; arguably right for a near-empty note, so the rule may be wrong
#   for that case). 2 were FALSE alarms: the generator wrote coaching for the rep
#   in speaker notes ("keep the price conversation out of this meeting", "do not
#   say it eliminates BEC"), and keyword checks can't tell a warning about a word
#   from the word itself. 1 was debatable: p04 mentions FERPA (in the notes, but
#   not in the step-1 profile) only to say it is outside Halberd's scope.
#   FIX, applied after this run: keyword rules (H3, H4) now read only the slide
#   text (title + bullets); the LLM reviewer reads speaker notes.
# - A bad recommendation passed every code check: p08 (a 45-person firm) got MDR,
#   whose catalog fit is 200+ employees. Nothing in code knows that; the golden
#   set's must_not_recommend does (step 4).
# - p07 (thin notes) recommended no products and leaned on discovery questions:
#   the honest answer, and what the golden case expects.
#
# Raw output (run 1):
# === p01_holloway_pratt: Holloway & Pratt LLP -> ['mail', 'ir'] ===
#   1. A £86k payment almost moved to a stranger's account   [notes]
#        - A spoofed client email asked for bank details to change
#        - The change was tied to a ~£86k completion payment
#        - Two more payment-change emails have arrived since, caught by accounts
#   2. Your MSP keeps things running; who watches the inbox?   [notes]
#        - Local MSP handles patching and helpdesk
#        - In your words: fine, but not security people
#        - Microsoft 365 E3 with MFA since last year
#   3. Catching payment-change emails before accounts has to   [mail, mail-p2, notes]
#        - Halberd Mailguard detects phishing and business email compromise in Microsoft 365
#        - Connects by API, so mail routing (MX records) does not change
#        - Removes malicious messages after delivery and checks links when clicked
#   4. A defined response instead of ringing the MSP first   [ir-p1, ir-p2, notes]
#        - Incident response retainer with a 4-hour remote response commitment
#        - The commitment is written into the contract
#        - Unused hours convert to tabletop exercises
#   5. The least you need to do properly   [mail, ir, notes]
#        - Mailguard on your Microsoft 365 mailboxes for payment-change and DocuSign lures
#        - An incident response retainer with a 4-hour commitment
#        - Cyber Essentials stays as your baseline
#   6. Next step   [notes]
#        - 30-minute review of your payment-change process with Diane and Raj
#        - Owner: Halberd account executive + Raj Mehta
#        - Proposed: within 2 weeks, ahead of the January budget decision
#   discovery questions: 9
#   code check: H4 slide 5: pricing language: 'price'
#
# === p02_velmora_bank: Velmora Bank AG -> ['cloud', 'compliance', 'ir'] ===
#   1. Evidence you can show, not slideware   [notes]
#        - Remediation plan due to your supervisor in Q2
#        - Incident classification and reporting flagged as immature
#        - Three Azure landing zones, and nobody owns posture yet
#   2. Where the gaps sit today   [notes]
#        - Storage account open to the internet, found by internal audit in September
#        - No threat-led testing plan yet
#        - In-house SOC runs 8x5; nights go to your current MDR provider
#   3. Three Halberd pieces for these gaps   [cloud, cloud-p2, compliance, ir-p1, notes]
#        - Cloud Posture: read-only Azure scan, no agents
#        - Compliance Readiness: gap assessment and prioritised plan for DORA
#        - Incident Response Retainer: 4-hour remote response, written into the contract
#   4. What a first Azure scan typically finds   [cloud-p1, cloud, cloud-p2]
#        - New customers' first scan: median 140 high-severity misconfigurations
#        - Checks for public storage, over-broad permissions and unencrypted data
#        - Read-only connection, set up in under an hour, no agents
#   5. Incident response you can rehearse   [ir, ir-p1, ir-p2]
#        - Prepaid hours with a 4-hour remote response commitment
#        - Unused hours convert to tabletop exercises
#   6. A regulated fintech that did this   [cs-payments]
#        - 120-person payments company
#        - SOC 2 Type I in 12 weeks with Cloud Posture and Compliance Readiness
#        - Two enterprise deals unblocked
#   7. Next step   [notes]
#        - Scoping session: Azure posture and which DORA articles are in scope
#        - Owner: Halberd SE with Dr. Lena Brandt
#        - Proposed: before Q2 begins, ahead of the supervisor deadline
#   discovery questions: 11
#   code check: H6 slide 6: mentions SOC 2, which the notes don't say applies
#
# === p03_kestrel_logistics: Kestrel Logistics -> ['mdr', 'ir', 'exposure'] ===
#   1. One week offline is the question   [notes]
#        - 'Tell me what it costs us if we're down for a week'
#        - Six IT staff support about 2,000 people across 11 warehouses
#        - A peer 3PL in Antwerp lost 9 days of operations to ransomware in October
#   2. The March renewal asks two questions you can't yet answer yes to   [notes]
#        - The insurer asks about 24/7 monitoring and an incident response retainer
#        - Today the answer to both is no
#        - Possible result: higher premium or reduced cover
#   3. Two services that answer those questions   [mdr, mdr-p1, ir, ir-p1, notes]
#        - Halberd MDR: 24/7 watch on Defender and Entra ID
#        - Containment under playbooks you approve in advance
#        - Incident response retainer: 4-hour remote response, in contract
#        - Median 38 minutes from alert to containment, H1 2026
#   4. Patch what attackers are actually using   [exposure, exposure-p1, notes]
#        - Ranks findings by active exploitation, not raw count
#        - Customers cut critical patch lists by a median of 85%
#        - Built for small IT teams with a large backlog
#   5. A similar operation that did this   [cs-manufacturer]
#        - Mid-size manufacturer with 3 plants
#        - 1,900 open critical findings narrowed to 260 actively exploited
#        - Those 260 patched within one quarter
#   6. Next step   [notes]
#        - Scoping session: downtime cost, Defender licence tier, Windows 7 device list
#        - Owner: S. Okafor (Halberd) with Priya Nair
#        - Proposed: within 2 weeks, ahead of the March renewal
#   discovery questions: 8
#
# === p04_ardent_learning: ardent learning -> ['compliance', 'cloud'] ===
#   1. Losing district deals at procurement   [notes]
#        - Two large districts sent security questionnaires, both asking for SOC 2
#        - Nothing formal in place yet
#        - Security work is done by the CTO on weekends
#   2. Infrastructure that drifted from its own code   [notes]
#        - Infrastructure is managed in Terraform
#        - Manual changes crept in during the pandemic
#        - The size of the gap from Terraform is not yet known
#   3. A read-only baseline of your AWS accounts   [cloud-p2, cloud-p1, cloud, notes]
#        - Read-only connection, no agents, set up in under an hour
#        - Scans AWS for misconfigurations and maps them to CIS benchmarks
#        - New customers' first scan found a median of 140 high-severity misconfigurations
#   4. A path to SOC 2 Type I readiness   [compliance-p1, compliance, notes]
#        - Gap assessment, then a prioritised remediation plan
#        - Evidence collection built in
#        - Typical SOC 2 Type I readiness project: 10 to 14 weeks
#   5. A payments start-up in a similar spot   [cs-payments]
#        - 120-person payments start-up
#        - SOC 2 Type I reached in 12 weeks
#        - Unblocked two enterprise deals
#   6. Questions to answer before we scope   [notes, compliance]
#        - Which systems and data fall inside SOC 2 scope?
#        - Status and scope of the penetration test you asked about
#        - What do districts require for FERPA? It is outside our readiness frameworks
#   7. Next step: scope SOC 2 readiness   [notes]
#        - One scoping session: SOC 2 systems and a Cloud Posture baseline
#        - Owner: Tom Reyes and the Halberd SE
#        - Proposed: within the next few weeks, to fit your ~8-month purchasing window
#   discovery questions: 10
#   code check: H6 slide 6: mentions FERPA, which the notes don't say applies
#
# === p05_fennick_retail: Fennick Retail Group -> ['compliance', 'awareness', 'mail'] ===
#   1. 23 open items before the Q3 assessment   [notes]
#        - QSA gap analysis: 23 open items, mostly policies, logging and staff training
#        - Store teams clicked at 22% in September's phishing test
#        - Two gift-card frauds this year came from spoofed 'area manager' emails
#   2. Training that fits seasonal store staff   [awareness, awareness-p1, notes]
#        - Short monthly training, with reports by team
#        - Realistic phishing simulations for store and office staff
#        - Works alongside Google Workspace
#   3. Median click rate fell from 18% to 6%   [awareness-p1, notes]
#        - Simulated-phishing click rates: median 18% down to 6% over six months
#        - Your September test showed 22% in store teams
#        - Customer benchmark, not a promise for Fennick
#   4. Stopping spoofed area-manager emails   [mail, mail-p2, notes]
#        - Detects business email compromise in Google Workspace through an API connection
#        - No change to mail routing (MX records)
#        - Removes malicious messages after delivery and checks links when clicked
#   5. Evidence for the PCI DSS 4.0 assessment   [compliance, notes]
#        - Gap assessment and a prioritised plan for the open items
#        - Evidence collection for PCI DSS 4.0 policies, logging and training
#        - We prepare you for the assessment; we do not certify you
#   6. Next step   [notes]
#        - Working session on the 23 items, phone training and seasonal onboarding
#        - Owner: Helen Cho with Halberd SE; Gareth Lowe joins for onboarding
#        - Proposed: before the end of this quarter
#   discovery questions: 10
#   code check: H3 slide 4: absolute promise: 'eliminate'
#
# === p06_glasshouse_clinics: Glasshouse Clinics -> ['identity', 'mdr', 'compliance'] ===
#   1. Your 2am alert went unanswered   [notes]
#        - Okta pushes kept coming at 2am until one was approved
#        - Found 3 days later, from an Okta report
#        - Nobody watches alerts at night or on weekends
#   2. Four gaps, in order of urgency   [notes]
#        - Push approvals that gave an attacker access
#        - Detection that took 3 days
#        - No after-hours alert coverage, with 20 hours a week of IT support
#        - HIPAA risk assessment overdue since 2023
#   3. Watching nights and weekends   [mdr-p1, notes]
#        - Halberd's security operations centre monitors identity and endpoint activity 24/7
#        - Containment follows playbooks you approve in advance
#        - Median 38 minutes from alert to containment
#   4. A hospital that caught it overnight   [cs-hospital]
#        - 400-bed regional hospital
#        - Moved from business-hours monitoring to overnight coverage
#        - Ransomware precursor contained within 40 minutes, overnight
#   5. Catching push-approval attacks   [identity-p1, notes]
#        - Identity Shield watches Okta for MFA fatigue patterns
#        - Flags attempts within 5 minutes of the third rejected push
#        - Can force a sign-out or password reset
#   6. HIPAA risk assessment on a clear plan   [notes]
#        - Gap assessment with a prioritised remediation plan for HIPAA
#        - Evidence collection to support the risk assessment
#        - Halberd prepares you for review; we do not certify
#   7. Next step   [notes]
#        - 60-minute session: Okta MFA settings and SentinelOne coverage
#        - Owner: Ben Whitfield + Halberd SE
#        - Proposed: within 2 weeks of this meeting
#   discovery questions: 11
#
# === p07_marlow_foods: Marlow Foods -> [] ===
#   1. Security this year, in your words   [notes]
#        - You said you're 'looking at security stuff this year'
#        - You run food distribution across a few depots
#        - We met at the Logistics & Supply Chain Expo on 14 November
#   2. What we need to understand first   [notes]
#        - Which problem matters most across the depots
#        - Which systems connect the depots today
#        - Who else is involved in the decision, and when
#   3. How we would shape any proposal   [notes]
#        - Start from the problem you name, not a product list
#        - Scope to the depots and systems you confirm
#        - Explain what we would and would not cover
#   4. Next step   [notes]
#        - 45-minute discovery call with James
#        - Owner: James (Operations Lead) and the Halberd account executive
#        - Proposed: call held within 2 weeks
#   discovery questions: 8
#   code check: H1 slide None: 4 slides; must be 5 to 8
#
# === p08_brennan_architecture: Brennan Architecture Ltd -> ['mdr', 'ir'] ===
#   1. Your drawings, spread across three places   [notes]
#        - Large CAD files on a NAS in the office, plus Dropbox
#        - Everything else is in Google Drive and Gmail
#        - Backups are handled by a freelancer who visits fortnightly
#   2. A friend's firm lost two weeks of drawings   [notes]
#        - Ransomware hit a firm Siobhan knows
#        - Two weeks of drawings were lost
#        - The worry is the same thing happening in your own office
#   3. Watching overnight, without an IT team   [mdr, mdr-p1]
#        - Halberd analysts watch endpoints, identity and cloud around the clock
#        - Containment steps run under playbooks you approve in advance
#        - Median 38 minutes from alert to containment, first half of 2026
#   4. If it happens anyway, a retainer is ready   [ir-p1, ir-p2]
#        - Incident response retainer with a 4-hour remote response, written into the contract
#        - Unused hours convert to tabletop exercises, so the budget is not lost
#   5. Backups: what we need to understand first   [notes]
#        - What the freelancer does for backups, and whether restores are ever tested
#        - Where copies are stored, and whether any are offsite or offline
#        - How much data sits on the NAS and in Dropbox
#   6. Rough effort to get started   [mdr-p2, notes]
#        - Onboarding takes 2 to 3 weeks for most customers
#        - Uses agents customers already run
#        - Effort on your side depends on the answers on the previous slide
#   7. Next step   [notes]
#        - 30-minute scoping call with Siobhan and the freelancer
#        - Owner: Halberd account executive, with Siobhan Brennan
#        - Proposed: within 2 weeks, before any budget decision
#   discovery questions: 9
#
# | prospect | slides | products | sources/slide | code problems | cache write | cache read | uncached | out | cost |
# |---|---|---|---|---|---|---|---|---|---|
# | p01_holloway_pratt | 6 | mail, ir | 2.0 | 1 (H4) | 8,177 | 0 | 1,499 | 3,765 | $0.00305 |
# | p02_velmora_bank | 7 | cloud, compliance, ir | 2.1 | 1 (H6) | 0 | 8,177 | 1,500 | 6,296 | $0.00338 |
# | p03_kestrel_logistics | 6 | mdr, ir, exposure | 2.0 | 0 (-) | 0 | 8,177 | 1,702 | 4,745 | $0.00262 |
# | p04_ardent_learning | 7 | compliance, cloud | 1.9 | 1 (H6) | 0 | 8,177 | 1,259 | 3,850 | $0.00213 |
# | p05_fennick_retail | 6 | compliance, awareness, mail | 2.0 | 1 (H3) | 0 | 8,177 | 1,478 | 4,016 | $0.00224 |
# | p06_glasshouse_clinics | 7 | identity, mdr, compliance | 1.3 | 0 (-) | 0 | 8,177 | 1,416 | 3,639 | $0.00204 |
# | p07_marlow_foods | 4 | - | 1.0 | 1 (H1) | 0 | 8,177 | 602 | 1,611 | $0.00095 |
# | p08_brennan_architecture | 7 | mdr, ir | 1.4 | 0 (-) | 0 | 8,177 | 1,087 | 5,047 | $0.00271 |
#
# Decks passing every code check first time: 3/8
# Total: $0.0191, 150s
