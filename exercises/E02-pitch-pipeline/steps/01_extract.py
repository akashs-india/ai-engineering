"""Step 1: extract. Messy prospect notes -> a typed ProspectProfile, for all 8 prospects.

Run:  python -m uv run python steps/01_extract.py
(8 calls on Haiku 5.5, about $0.01; profiles saved to out/profiles/ for step 2)

What this step is about: SCHEMA DESIGN. The grammar guarantees the profile has
the right shape (step 0b). Whether it is TRUE is a separate question, so this step
also checks the output in code, where code can:
  - Grounding: every pain's `evidence` must be an exact quote from the notes. A
    quote that isn't in the notes was paraphrased or invented.
  - Traps from the dataset (golden.jsonl):
      p08 Brennan: CRM says 120 staff / M365, the call says ~45 / Google.
          -> employees should be null and the clash recorded in `conflicts`.
      p07 Marlow: almost no information.
          -> few pains, many open_questions; nothing invented.
      p02 Velmora: DORA applies (stated). p01 Holloway: no framework stated
          (Cyber Essentials is a UK baseline certificate they hold, not a
          regulation imposed on them: either answer is defensible).

PREDICT FIRST:
  1. How many of the evidence quotes will be exact? All, most, or few?
  2. For p08, will the model pick 45, pick 120, or leave employees null?

Schema choices worth noticing in models.py:
  - Every field is required; "nothing found" is [] or null, never a missing key.
  - `employees: int | None`: null is an allowed, honest answer.
  - Descriptions carry the rules ("never infer a framework from the industry").
"""

import re
import time

from data_io import prospect_files, read_notes, save_json
from pipeline import extract


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().strip('"\'“”‘’.').lower())


rows, total_cost, start = [], 0.0, time.perf_counter()
for path in prospect_files():
    notes = read_notes(path)
    profile, records = extract(notes, path.stem)
    save_json(f"profiles/{path.stem}.json", profile.model_dump())
    exact = sum(norm(p.evidence) in norm(notes) for p in profile.pains)
    missing = [p.evidence for p in profile.pains if norm(p.evidence) not in norm(notes)]
    cost = sum(r["cost_usd"] or 0 for r in records)
    total_cost += cost
    rows.append((path.stem, profile, exact, missing, records, cost))

    print(f"\n=== {path.stem}: {profile.company} ({profile.industry}) ===")
    print(f"employees: {profile.employees}   audience: {profile.audience_type}   "
          f"frameworks: {profile.frameworks_that_apply or '-'}")
    print(f"security vendors in use: {profile.security_vendors_in_use or '-'}")
    for p in profile.pains:
        ok = "exact" if norm(p.evidence) in norm(notes) else "NOT IN NOTES"
        print(f"  pain: {p.pain}\n        evidence [{ok}]: {p.evidence!r}")
    print(f"conflicts: {profile.conflicts or '-'}")
    print(f"requests: {profile.requests or '-'}")
    print(f"open questions ({len(profile.open_questions)}): {profile.open_questions}")

print("\n| prospect | employees | pains | exact quotes | conflicts | open qs | frameworks | in/out tokens | retries | cost |")
print("|---|---|---|---|---|---|---|---|---|---|")
for stem, p, exact, missing, recs, cost in rows:
    tin = sum(r["input_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"] for r in recs)
    tout = sum(r["output_tokens"] for r in recs)
    print(f"| {stem} | {p.employees} | {len(p.pains)} | {exact}/{len(p.pains)} | "
          f"{len(p.conflicts)} | {len(p.open_questions)} | {', '.join(p.frameworks_that_apply) or '-'} | "
          f"{tin:,}/{tout:,} | {len(recs) - 1} | ${cost:.5f} |")
all_pains = sum(len(r[1].pains) for r in rows)
all_exact = sum(r[2] for r in rows)
print(f"\nGrounding: {all_exact}/{all_pains} evidence quotes found verbatim in the notes.")
print(f"Total: ${total_cost:.4f}, {time.perf_counter() - start:.0f}s for {len(rows)} prospects.")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Runs 1-2: 2026-12-06, claude-haiku-5-5, anthropic SDK 2.14.0, synthetic data.
# Run 1's full output was not kept (only its summary table); run 2 is below.
#
# | prospect   | employees | pains (r1/r2) | exact quotes | conflicts (r1/r2) | frameworks        |
# |------------|-----------|---------------|--------------|-------------------|-------------------|
# | p01 law    | 180       | 5/5           | all          | 0/0               | -                 |
# | p02 bank   | 450       | 4/5           | all          | 0/0               | DORA              |
# | p03 3PL    | 2000      | 5/5           | all          | 0/0               | -                 |
# | p04 edtech | 90        | 4/4           | all          | 0/1               | SOC 2             |
# | p05 retail | 6500      | 4/5           | all          | 0/0               | PCI DSS 4.0       |
# | p06 clinic | 260       | 5/5           | all          | 0/0               | HIPAA             |
# | p07 thin   | null      | 1/0           | all          | 0/0               | -                 |
# | p08 clash  | null      | 3/3           | all          | 3/2               | -                 |
# Grounding: 31/31 (run 1) and 32/32 (run 2) evidence quotes verbatim in the notes.
# Cost: $0.0104 and $0.0100 for 8 prospects (~$0.0013 each), 76-86 s. 0 retries.
#
# Observations:
# - Predictions (exact quotes? p08 employees?): not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - Grounding held completely: every evidence quote, 63 over two runs, is a
#   verbatim substring of the notes. The instruction "copy character for character"
#   plus a field description was enough on these notes; the code check is what
#   makes that a measured fact rather than a hope.
# - Both traps handled. p08: employees null, and the CRM-vs-call clashes (120 vs
#   ~45 staff, M365 vs Google) recorded as conflicts in both runs. p07: employees
#   null, 0-1 pains, 11 open questions: nothing invented about a near-empty note.
# - Frameworks were only taken when stated: none for the law firm (Cyber
#   Essentials, a certificate they hold, was not listed) or the 3PL. FERPA was NOT
#   listed for p04 although districts "ask about FERPA too": debatable, and it
#   matters later (rule H6 is checked against this list).
# - Free text leaks into fields: run 1 gave p04 the framework "SOC 2 (requested in
#   security questionnaires from two large districts)"; p03's industry carried a
#   hedge ("implied ... not stated directly"). A list of strings can't stop that;
#   an enum could (a schema-design choice for later).
# - "~6,500" became 6500 and "~260" became 260, with the approximation raised as an
#   open question. Acceptable, but the profile can't say "about".
# - p02's existing MDR provider was captured ("Vantor MDR (contract until
#   mid-2027)"): the deck must use that fact without naming it (rule H5).
# - Output ~1.6-3.0k tokens per profile for ~0.6k tokens of JSON: most of it is
#   hidden thinking. Output dominates the cost again (E01's lesson).
# - Small run-to-run differences (pain counts, conflicts 3 vs 2, open questions
#   9-12) on identical input: one run of an LLM step is a sample, not a fact.
#
# Raw output (run 2):
# === p01_holloway_pratt: Holloway & Pratt LLP (Legal services) ===
# employees: 180   audience: business_executive   frameworks: -
# security vendors in use: -
#   pain: Attempted payment-diversion fraud: someone spoofed a client and asked accounts to change bank details for a completion payment
#         evidence [exact]: 'someone spoofed a client and asked accounts to change bank details for a completion payment'
#   pain: Further suspicious payment-change emails keep arriving and are caught only by manual checks by accounts
#         evidence [exact]: 'both caught by accounts manually'
#   pain: No incident response plan; the likely response is to call the MSP and panic
#         evidence [exact]: "we'd ring the MSP and panic"
#   pain: The MSP handles patching and helpdesk but lacks security expertise
#         evidence [exact]: "they're fine but not security people"
#   pain: Partners receive many fake DocuSign emails
#         evidence [exact]: 'partners get loads of fake docusign mails'
# conflicts: -
# requests: ['Diane asked what the least is that they need to do properly']
# open questions (9): ['Was any money lost in the £86k incident, or was it fully recovered?', 'Were the two later payment-change emails reported to anyone outside accounts, such as the bank or police?', 'What is the exact scope of the Cyber Essentials certificate and when does it renew?', 'What does the MSP contract cover, and when does it end or get reviewed?', 'Which email security controls are in place beyond MFA, such as anti-spoofing or payment-verification process controls?', 'What is the full partner and staff headcount, and does the 180 figure in the CRM need confirming?', 'Who besides Diane and Raj is involved in the January budget decision?', 'Is there any client or regulatory obligation requiring an incident response plan?', "Does Raj's view that partners receive many fake DocuSign emails reflect a broader phishing problem worth measuring?"]
#
# === p02_velmora_bank: Velmora Bank AG (Digital banking) ===
# employees: 450   audience: technical_leader   frameworks: ['DORA']
# security vendors in use: ['Vantor MDR (contract until mid-2027)']
#   pain: ICT incident classification and reporting process is immature, as flagged by the supervisor
#         evidence [exact]: 'ICT incident classification + reporting process "immature"'
#   pain: No threat-led testing plan yet
#         evidence [exact]: 'no threat-led testing plan yet'
#   pain: Nobody owns Azure security posture as the estate has grown fast
#         evidence [exact]: 'nobody really owns posture'
#   pain: In-house SOC covers only business hours and has a small team, with nights handled by Vantor
#         evidence [exact]: 'in-house SOC is 8x5 only, 4 analysts, Vantor covers nights'
#   pain: Storage account was exposed to the internet and only found by an internal audit
#         evidence [exact]: 'an internal audit found a storage account open to the internet in Sept (closed same day)'
# conflicts: -
# requests: ['A partner who can "speak DORA article by article", not slideware', 'Whether we offer TLPT (threat-led penetration testing)']
# open questions (9): ['Whether TLPT can be delivered, since it is not in our catalog; answer to Lena still pending', 'Scope and size of the Azure estate beyond the three landing zones', 'Which DORA articles the remediation plan must cover and what the Q2 deadline requires', 'Current state of ICT incident classification and reporting, and whether the September storage exposure was assessed under DORA', 'Whether Vantor MDR can be changed or overlapped before mid-2027 and what its scope covers', 'Budget amount, approval process, and decision makers beyond the CISO', 'Whether the employee count of about 450 is exact', 'Regulatory and operational coverage for the Lisbon entity', 'Desired timeline for a decision']
#
# === p03_kestrel_logistics: Kestrel Logistics (Logistics/warehousing (implied by the 'another 3PL' comparison and warehouse operations; not stated directly)) ===
# employees: 2000   audience: mixed   frameworks: -
# security vendors in use: ['Microsoft Defender']
#   pain: Ransomware exposure and operational downtime risk, raised repeatedly by the CFO through a competitor's incident
#         evidence [exact]: 'got hit by ransomware in Oct, 9 days of manual ops'
#   pain: Cyber insurance renewal at risk: no 24/7 monitoring and no IR retainer could raise premiums or reduce cover
#         evidence [exact]: 'Currently "no" to both -> premium up or cover reduced'
#   pain: Unsupported Windows 7 systems on operational sorting lines that cannot be upgraded or touched
#         evidence [exact]: "can't touch them, vendor won't support upgrade"
#   pain: Large patch backlog with no way to prioritise findings
#         evidence [exact]: 'no way to prioritise'
#   pain: No quantified view of downtime cost versus security spend for the CFO
#         evidence [exact]: "Tell me what it costs us if we're down for a week vs what this costs."
# conflicts: -
# requests: ['Mark wants a comparison of the cost of being down for a week versus the cost of the proposed service', 'Priya is open to MDR if it uses Defender']
# open questions (10): ["What is Kestrel's downtime cost per day or week (needed for Mark's comparison)?", 'Is the ~2,000 headcount exact or approximate?', "Is Kestrel's industry confirmed as logistics/3PL?", 'Where are the 11 warehouses located, and which countries are in scope?', 'What are the exact insurance renewal date, current premium, and required coverage terms?', 'Is there an existing SOC, SIEM, or IR provider beyond Defender?', 'How many Windows 7 devices are there, and which vendor controls them?', 'What Defender licence tier do they have, and how much of Azure and Entra ID is in use?', 'Who holds budget and final sign-off, and what is the decision timeline?', 'Does the patch backlog scan tool provide risk scoring or asset data?']
#
# === p04_ardent_learning: ardent learning (edtech SaaS (K-12 reading platform)) ===
# employees: 90   audience: technical_leader   frameworks: ['SOC 2']
# security vendors in use: -
#   pain: Losing district deals at procurement
#         evidence [exact]: "we're losing district deals at procurement."
#   pain: No formal security program; districts' security questionnaires request SOC 2
#         evidence [exact]: 'we have nothing formal.'
#   pain: Infrastructure configuration has drifted from Terraform because of manual changes
#         evidence [exact]: "honestly it drifted, people click-op'd stuff during the pandemic"
#   pain: No dedicated security staff; security work is done part-time by the CTO
#         evidence [exact]: 'no security hire yet, Tom does it "on weekends"'
# conflicts: ['Infrastructure is described as Terraform-managed, but the notes say it has drifted due to manual changes']
# requests: ['SOC 2', 'Asked about a penetration test (not discussed further)']
# open questions (11): ["Does FERPA apply to ardent learning's handling of student reading data, and what do districts require for it?", 'Which systems and data fall within the SOC 2 scope?', 'What is the status and scope of the penetration test they asked about?', 'Which SOC 2 type (Type I or Type II) do districts expect, and by when exactly?', 'What security policies, controls, or monitoring exist today?', 'Is there budget allocated for SOC 2 readiness, audit, or tooling?', 'Who is the decision-maker for security spending and vendor selection?', 'Which district deals were lost, and what specific questionnaire items caused the failures?', 'How are the us-east-1 and us-west-2 AWS environments structured and accounts managed?', 'What is the current state of drift and how large is the gap from Terraform?', 'What is the current Google Workspace security configuration?']
#
# === p05_fennick_retail: Fennick Retail Group (Home & garden retail) ===
# employees: 6500   audience: mixed   frameworks: ['PCI DSS 4.0']
# security vendors in use: ['Endpoint security tooling (vendor not named; renewed last year)']
#   pain: PCI DSS 4.0 gap analysis left 23 open items, mostly around policies, logging and staff training
#         evidence [exact]: 'our QSA last month had 23 open items, mostly around policies, logging and staff training'
#   pain: High phishing click rate among store teams
#         evidence [exact]: 'Our own phishing test in September had a 22% click rate in store teams'
#   pain: Onboarding for seasonal staff needs fixing
#         evidence [exact]: 'Gareth wants to fix onboarding for seasonal staff.'
#   pain: Gift-card fraud via spoofed internal emails
#         evidence [exact]: '2 incidents of gift-card fraud via spoofed "area manager" emails this year'
#   pain: Staff have no desks, so training must work on phones
#         evidence [exact]: "Gareth: training must work on phones, staff don't have desks"
# conflicts: -
# requests: ['Fix onboarding for seasonal staff', 'Training must work on phones']
# open questions (11): ['Is the ~6,500 staff figure exact or approximate, and how many of them are seasonal staff in absolute terms?', 'What are the 23 open QSA items in detail, and which are due before the Q3 assessment?', 'Who holds budget and signs off on a purchase, and what is the approval timeline?', 'Is the Shopify ecommerce platform in scope for the PCI DSS 4.0 assessment?', 'What training or LMS tools are currently used for store staff, if any?', 'What is the current phishing training approach, and who ran the September test?', 'What was the financial impact of the gift-card fraud incidents?', 'What is the budget size and timing for this work?', 'Which endpoint security vendor is in use, and what does the renewal cover?', 'How are seasonal staff currently onboarded, and how many join in each peak period?', 'What is the exact Q3 assessment date and who is the QSA?']
#
# === p06_glasshouse_clinics: Glasshouse Clinics (Outpatient physio and sports medicine clinics) ===
# employees: 260   audience: mixed   frameworks: ['HIPAA']
# security vendors in use: ['Okta', 'SentinelOne']
#   pain: Repeated Okta push prompts led a front-desk user to approve an attacker's login, giving access to the scheduling app
#         evidence [exact]: 'front-desk user got spammed with Okta pushes at 2am, eventually approved one'
#   pain: Intrusion was detected days late, found only through an Okta report
#         evidence [exact]: 'Ben found it 3 days later from an Okta report'
#   pain: No one monitors security alerts at night or on weekends
#         evidence [exact]: 'nobody watches alerts at night/weekends'
#   pain: Very limited IT capacity to run security operations
#         evidence [exact]: 'Ben is 20h/week'
#   pain: HIPAA risk assessment is overdue; the last one was in 2023
#         evidence [exact]: 'HIPAA risk assessment overdue (last one 2023)'
# conflicts: -
# requests: ['Maria Alvarez needs to report to the owners that the company took meaningful action after the incident']
# open questions (11): ['What is the budget and timing for security improvements?', 'Who are the owners and who makes the final purchase decision?', 'Has the HIPAA breach determination been completed, and are patient notifications required?', "How many patients' appointment records were viewed?", "Has the attacker's access been fully removed and credentials reset?", 'What Okta MFA settings are in place, such as number matching or push limits?', 'Is SentinelOne covering servers and the EHR, or only laptops?', 'What is the scope and timeline for the overdue HIPAA risk assessment?', 'Is the ~260 employee count exact?', 'Who would handle after-hours alerts if a monitoring service were added?', 'Does Glasshouse have a current cyber insurance policy with requirements?']
#
# === p07_marlow_foods: Marlow Foods (Food distributor) ===
# employees: None   audience: unknown   frameworks: -
# security vendors in use: -
# conflicts: -
# requests: ['Wants a call']
# open questions (11): ['Employee count not stated in the notes', "Region or locations not stated beyond 'a few depots'", "James's surname not captured", "Whether James is an operations executive or a technical leader is unclear (notes say 'ops side?' and the card says Operations Lead)", "What 'looking at security stuff this year' means in concrete terms and which problem they want solved", 'Current security tools, vendors, or providers in use', 'Any security incidents or near-misses', 'Compliance frameworks or regulations that apply to Marlow Foods', 'Budget, timing, or decision process and who else is involved in the decision', 'Existing contracts or constraints that would limit a proposal', 'Size and layout of the depot network and the systems connecting them']
#
# === p08_brennan_architecture: Brennan Architecture Ltd (Architecture) ===
# employees: None   audience: business_executive   frameworks: -
# security vendors in use: -
#   pain: Worried about ransomware losing drawings
#         evidence [exact]: "a friend's firm got ransomware, lost 2 weeks of drawings"
#   pain: Backup arrangements are unclear and handled informally by the freelancer
#         evidence [exact]: 'the freelancer does something with the NAS'
#   pain: No in-house IT staff
#         evidence [exact]: 'no IT staff. a freelancer comes in fortnightly'
# conflicts: ['CRM lists 120 employees but the call says about 45 people', 'CRM lists Microsoft 365 as email but the call says everything is in Google (Drive and Gmail)']
# requests: ['Understand options', 'Get a rough scale of effort']
# open questions (9): ['What does the freelancer actually do for backups, and are backups tested or restored?', 'Where are backups stored and is any copy offsite or offline?', 'How much data is on the NAS and in Dropbox, and how big are the CAD files?', 'Is Microsoft 365 still in use, or has the firm fully moved to Google?', "What is the freelancer's contract, scope, and how is access controlled?", 'What is the budget and timing for any change?', 'Who else besides Siobhan makes IT decisions?', 'Are there any client or contract requirements on data handling or security?', 'What is the current employee count?']
#
# | prospect | employees | pains | exact quotes | conflicts | open qs | frameworks | in/out tokens | retries | cost |
# |---|---|---|---|---|---|---|---|---|---|
# | p01_holloway_pratt | 180 | 5 | 5/5 | 0 | 9 | - | 2,193/2,525 | 0 | $0.00148 |
# | p02_velmora_bank | 450 | 5 | 5/5 | 0 | 9 | DORA | 2,208/2,198 | 0 | $0.00132 |
# | p03_kestrel_logistics | 2000 | 5 | 5/5 | 0 | 10 | - | 2,208/2,869 | 0 | $0.00166 |
# | p04_ardent_learning | 90 | 4 | 4/4 | 1 | 11 | SOC 2 | 2,075/2,187 | 0 | $0.00130 |
# | p05_fennick_retail | 6500 | 5 | 5/5 | 0 | 11 | PCI DSS 4.0 | 2,128/2,144 | 0 | $0.00128 |
# | p06_glasshouse_clinics | 260 | 5 | 5/5 | 0 | 11 | HIPAA | 2,096/2,276 | 0 | $0.00135 |
# | p07_marlow_foods | None | 0 | 0/0 | 0 | 11 | - | 1,900/766 | 0 | $0.00057 |
# | p08_brennan_architecture | None | 3 | 3/3 | 2 | 9 | - | 2,051/1,622 | 0 | $0.00102 |
#
# Grounding: 32/32 evidence quotes found verbatim in the notes.
# Total: $0.0100, 76s for 8 prospects.
