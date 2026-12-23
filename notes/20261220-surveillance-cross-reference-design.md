> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

# Design for using surveillance counts to sharpen the national estimates and to study race and economic status

Design dated 20 December 2026. It asks two questions. Can the surveillance database narrow the uncertainty in the national estimates of live births with Down syndrome? Can it show how maternal race and economic status affect prevalence, recording, termination and so live births? Nothing proposed here is built. The figures come from tracked files, the [refit tables](data/20261219-dsp-refits/) and new aggregate tables in [`data/20261220-surveillance-cross-reference/`](data/20261220-surveillance-cross-reference/). None has been reviewed.

The [live-birth level note](20261222-live-birth-level.md) of 22 December 2026 changes two conclusions here. The published national estimates count stillbirths and terminations, so the gap of 15% to 30% is not evidence that the anchor is too low for live births. The national total can also be estimated without stages 2 and 3 of the state model.

## Summary

- **The current intervals are narrower than the evidence allows.** DSP008, one of the anchored DSP models, gives expected live births for 2016–2024 an 89% interval of about ±4.5%. DSP010 gives about ±5%. These intervals assume the de Graaf anchor has the right level and a fixed observation error. Published national estimates lie 15% to 30% above the anchor. Without Massachusetts, the state ratio model's level for its reference programme type has an interval of about ±14%. Using the surveillance data well will probably widen the intervals before it narrows them.
- **The level is the main uncertainty, and it must come from outside the certificates.** In the models without an anchor, shifting the reduction prior moves the total by 13% to 15%. Recording drift moves it by under 3%, and false positives by under 1%.
- **Programmes that count terminations seem to count few of them.** Without Massachusetts, they report 14.1 per 10,000 live births. Programmes that exclude terminations report 14.0. If every termination were counted, the count could not fall below the rate expected from maternal age with no terminations, about 21.9 nationally. So totals from these programmes say little about prenatal reduction.
- **The split by maternal age agrees with the de Graaf age estimates.** In programmes that exclude terminations, mothers aged 35 or over have 4.6 to 4.9 times the rate of younger mothers. De Graaf's 2018 estimates give 4.6 for live births and 6.8 with no terminations.
- **Five approaches could help, in this order of value.** A national level built from state counts, a calibration of case finding, the age split in the DSP models, the annual registries for drift, and false-positive priors from linked studies. The first two act on the level. The third fixes the age pattern but not the total.
- **Race can be studied now.** Within states, the ratio of certificate to surveillance counts for Black mothers is 0.82 of that for White mothers. It measures relative recording only if case finding and the outcomes counted do not differ between the groups. A new extract of births by state, race and maternal age would let the surveillance counts show live births against expectation by race.
- **Economic status appears only on the certificate side.** At the same single year of age, Medicaid births have 1.01 times the recorded rate of privately insured births under 25 and 1.80 times at 40 or over. The pattern holds within White and Hispanic mothers. The public files cannot say whether it comes from termination, recording or state.

## How the sources fit together

For births in group `g` at maternal age `a`, the DSP models use:

```text
expected live birth rate = Morris(a) * (1 - reduction[g, a])
recorded rate            = expected live birth rate * recording[g] + false positives
```

`Morris(a)` is the published rate of Down syndrome among live births at each maternal age when no pregnancy is terminated. `reduction` is the share of those live births lost to termination after a prenatal diagnosis. `recording` is the share of affected live births that the certificate records.

Each source sees part of this:

| Source | What it measures | Groups it reports | Years |
| --- | --- | --- | --- |
| Certificates, microdata | Recorded rate | Maternal age, race, payment source, education; no state from 2005 | 1989–2025 |
| Certificates, CDC WONDER | Recorded rate | State, race | 2016–2024 |
| Surveillance, programmes that exclude terminations | Case finding × live birth rate, plus fetal deaths for most | State; maternal age under or over 35; race | Mostly 2012–2016 and 2018–2022 |
| Surveillance, programmes that count terminations | As above, plus the terminations the programme finds | As above | As above |
| Linked studies | Recording and the share of entries that are true | Atlanta, Florida | 1995–2005, 2007–2011 |

A ratio of two sources for the same population cancels what they share. Certificates over surveillance give recording, up to case finding and the outcomes counted. Surveillance over the Morris rate gives the live birth share, `1 - reduction`, up to case finding. Within a programme, a ratio between two groups also cancels case finding, if case finding does not differ between them. Most approaches below rest on such ratios.

## Where the uncertainty in live births comes from

| Source of uncertainty | Evidence | Effect on 2016–2024 expected live births |
| --- | --- | --- |
| The model's stated interval | DSP008, 89% interval | −4.4% to +4.5% |
| The anchor's observation SD, 0.05 by default | DSP008 with 0.20 | Interval 3.4 times as wide; total 1.7% lower |
| The anchor's level | Published national estimates for 2016–2020 | They lie 15% to 30% above the anchor; no fit has tried a higher anchor |
| The reduction prior, in models without an anchor | DSP004 shifted by ±0.4 on the logit scale | −15.0% to +13.4% |
| Correlated yearly reduction errors | DSP004 with a correlation of 0.9 | −7.6% |
| Recording drift after 2020 | DSP009 scenarios | Under 3% |
| False-positive rate | DSP004 with 0 and 0.00012 | −0.2% to +0.5% |

The [refit note](20261219-dsp-refits.md) gives every figure except the published estimates, which come from the [database note](20261210-surveillance-database.md#national-estimates). Those estimates count stillbirths and some terminations, so part of the gap may come from what they count.

No source gives the observation SD. The anchored models fit the anchor closely, so their level is close to the anchor's. In the models without an anchor, the level comes from the reduction prior. In both, the level rests on outside evidence whose uncertainty the current intervals leave out.

## What the surveillance data say about the level

### Rates by programme type

Statewide programmes in the 2026 NBDPN release, 2018–2022:

| Outcomes counted | Programmes | Live births (millions) | Surveillance per 10,000 | Certificates per 10,000 | Pooled ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live births only | 7 | 2.7 | 12.7 | 4.5 | 0.35 |
| Live births and fetal deaths | 18 | 7.2 | 14.4 | 6.1 | 0.42 |
| Live births, fetal deaths and terminations | 10 | 4.2 | 15.7 | 5.1 | 0.32 |
| The same, without Massachusetts | 9 | 3.9 | 14.1 | 5.0 | 0.35 |
| All | 35 | 14.1 | 14.5 | 5.5 | 0.38 |

The certificate columns use the 28 programmes whose state has no hidden certificate count. The pooled ratio divides certificate cases by those that each state's surveillance rate implies. The outcome flags come from the 2026 submission where it states them, and otherwise from the 2024 directory.

For comparison, over 2016–2024:

- certificates recorded 5.3 cases per 10,000 live births;
- DSP008 and DSP010 give 13.2 and 13.5 expected live births with Down syndrome per 10,000;
- the Morris rates give 21.9 per 10,000 for the maternal ages of those births, with no terminations.

The DSP models lie between programmes that count live births only (12.7) and those that add fetal deaths (14.4). Most programmes that exclude terminations rely on reports, so they may miss cases. Minnesota, the only one with active case finding, reports 16.4. The [state ratio model](20261218-state-ratio-heldout-checks.md#results-side-by-side) puts typical prevalence for its reference type, an active programme that counts live births and fetal deaths, at 16.1 (13.6 to 19.0) per 10,000. Without Massachusetts it is 15.2 (13.2 to 17.4). That interval spans about ±14%, three times the width of the DSP008 interval.

### Programmes that count terminations count few of them

If a programme counted every termination, its count per live birth could not fall below the Morris rate. Each live birth lost to termination stands for at least one terminated pregnancy, which the programme would count. For 2016–2024 maternal ages that floor is 21.9 per 10,000 nationally. States' maternal ages move an age-expected rate by about −20% to +30% ([held-out checks](20261218-state-ratio-heldout-checks.md#maternal-ages-do-not-help-to-predict-a-programmes-total)).

Nine of the ten programmes that count terminations report 8.5 to 19.0 per 10,000. Seven report under 18. Only Massachusetts, at 34.3, lies above 22. Without Massachusetts the group reports about the same rate as programmes that exclude terminations. The state ratio model reached the same point from the counts. Its relative count for programmes that count terminations is 0.96 (0.81 to 1.12).

Three readings fit this:

- the programmes find only part of terminations;
- the Morris rates overstate the rate for current US pregnancies;
- the programmes miss live births as well.

The second would also lower the reduction that the DSP models imply. For 2016–2024 it is 0.40 in DSP008 and 0.38 in DSP010. These data cannot tell the three apart.

Under the first reading, a programme's total holds live births, fetal deaths and an unknown share of terminations. Stage 2 of the [state model design](20261217-state-surveillance-model-design.md#stage-2-structural-layer) has a term for that share, `kT`. It cannot be set to 1. With `kT` unknown for each programme, the totals of these programmes identify little about reduction.

### The age split agrees with the de Graaf estimates

The surveillance tables split cases by maternal age, under 35 and 35 or over. Within a programme, the ratio of the two rates cancels the programme's case finding, if case finding does not depend on maternal age. The [held-out checks](20261218-state-ratio-heldout-checks.md#one-shared-rate-ratio-does-not-describe-the-split-by-age) pooled this ratio over 58 windows from 35 programmes.

| Source | Years | Rate at 35 or over ÷ rate under 35 |
| --- | --- | ---: |
| De Graaf estimate, no terminations | 2018 | 6.8 |
| De Graaf estimate, live births | 2018 | 4.6 |
| Programmes that count live births only | Mostly 2012–2016 and 2018–2022 | 4.9 |
| Programmes that count fetal deaths but not terminations | As above | 4.6 |
| Programmes that count terminations | As above | 5.9 |

The de Graaf rows come from `data/us-births-estimated-prevalence-maternal-age-1989-2018.csv`. They imply reduction of 22% under 35 and 47% at 35 or over in 2018.

Programmes that exclude terminations give the same ratio as de Graaf's live births. Programmes that count terminations lie between the two de Graaf values. So they count some terminations among older mothers, but not all. This seems to conflict with their overall rate, which suggests they count few. The groups differ in maternal ages and in states, so neither reading is firm. A model that sets each programme's expected count from its own maternal ages would be needed to reconcile them.

De Graaf's estimates draw on surveillance data, so the agreement is partly expected. The national ages within each band also differ from each programme's. The comparison is a rough check.

## Approaches to narrowing the uncertainty

### 1. A national level from state counts

Build the national live birth series from state surveillance counts, as stage 3 of the [state model design](20261217-state-surveillance-model-design.md#stage-3-link-to-the-national-models) proposes. Offer it to the anchored models in place of the de Graaf windows.

- **What it changes.** The level and its uncertainty would come from about 35 programmes, not one modelled series with a fixed error. The interval would carry the spread between programmes and the doubt about case finding.
- **How precise it could be.** Without Massachusetts, log surveillance prevalence has an SD of 0.19 across the 34 statewide programmes in [`programme_type_states.csv`](data/20261220-surveillance-cross-reference/programme_type_states.csv). Across the 28 that the [recording evidence note](20261211-surveillance-recording-evidence.md#states-differ-more-in-recording-than-in-prevalence) compares with certificates, it is 0.17. Over 25 to 35 programmes, that spread alone gives the mean a standard error of about 3% to 4%. The larger unknown is the average case finding, which shifts every programme together.
- **What this note adds.** Treat termination counts as incomplete. Either give `kT` a prior that allows small values, or build the level from the 25 programmes that exclude terminations, with 9.9 million live births.
- **What it needs.** Births by state, year and maternal age from CDC WONDER; a prior for fetal deaths per affected live birth; and the anchor interface change the design note describes, for an annual series with its own covariance.
- **What to expect.** A wider interval than the current one, centred near or above it. It narrows only as approach 2 pins down case finding.

### 2. Calibrate case finding

Programmes that rely on reports can miss cases. The state ratio model estimates the counts of other programme types relative to active programmes: 0.97 for mixed, 0.84 for passive with confirmation and 0.94 for passive without. Without Massachusetts they are 1.03, 0.88 and 0.99. These rest on comparisons between states.

Comparisons within a state would be stronger:

- **Programmes that changed method.** The profiles record a change in outcomes or case finding between releases for nine programmes. Colorado moved to passive case finding in 2021.
- **Two sources for one state.** Wisconsin's tracking data and its NBDPN counts draw on different records and give different ratios, about 0.64 against 0.86 ([recording evidence note](20261211-surveillance-recording-evidence.md#states-differ-more-in-recording-than-in-prevalence)). Such pairs show how much the choice of sources moves a count.
- **Published completeness studies.** Capture–recapture studies, which estimate missed cases from the overlap between two sources, or audits of registry completeness. The [completeness note](20261222-surveillance-completeness.md) reviews the ones found.

Case finding is the term that moves every state together, so this is where narrowing the level would come from.

### 3. The age split in the DSP models

Add the surveillance age split to the DSP models as an observation of the age ratio of live birth prevalence. Use programmes that exclude terminations.

- **What it identifies.** Certificate counts by age give recording × (1 − reduction) at each age, and cannot separate the two. The DSP models that hold reduction constant across ages fit only one or two of seven age bands. DSP003 fits all seven by letting reduction vary with age. The surveillance ratio does not involve certificates, so it can test whether the age pattern comes from reduction or from recording.
- **What it does not narrow.** The total. The level of reduction stays tied to recording in the certificate counts. This approach fixes the shape across ages, which matters for age-specific estimates and for a model that fits.
- **What it needs.** A likelihood term in the core models, and Morris rates weighted by single-year births within each band. Every fitted window prints the split, so the data are in hand.

### 4. Annual registries for recording drift

The Texas, New York and Michigan series could enter the state ratio model as yearly observations, or serve as checks on the DSP009 drift scenarios. The design note's rule still applies: a trend that comes partly from certificate counts must not set a prior for models that fit the same counts. The split of the post-2020 fall between prevalence and recording moves the total by under 3%, so the gain is modest.

### 5. False-positive priors from linked studies

In the linked studies, 97.4% (Atlanta) and 87.3% (Florida) of certificate entries were confirmed cases. A prior for `f` built from them would narrow recording sensitivity, which runs from 0.31 to 0.40 across the false-positive rates tested. It would barely move the total, which changes by 0.5% at most.

### What will not narrow the intervals

- **Longer runs.** The intervals come from the model and its assumptions, not from Monte Carlo error.
- **More windows from the same programmes.** In the state ratio model, adding overlapping windows raised the extra spread of surveillance counts from 0.054 to 0.102 and widened the interval for the national ratio's trend.
- **Independent window errors.** They make the DSP008 interval 0.65 times as wide, but by assumption, not by evidence.

## Race and Hispanic origin

### What can be identified

For group `g` in state `s`, within programmes that exclude terminations:

```text
surveillance rate[g, s] ≈ k[s] * age-expected rate[g, s] * (1 - reduction[g])
certificate rate[g, s]  ≈ age-expected rate[g, s] * (1 - reduction[g]) * recording[g]
```

`k[s]` is the programme's case finding. The age-expected rate applies the Morris rates to the group's births by maternal age. Ratios between groups within a state cancel `k[s]`. That leaves two relative quantities for each group:

- **Recording,** from certificates over surveillance.
- **The live birth share,** from surveillance over the age-expected rate.

Both assume one Morris curve for every group. These data cannot test that.

### Analyses

1. **Certificate-to-surveillance ratios by race within states.** This is done. The ratio for non-Hispanic Black mothers is 0.82 of that for non-Hispanic White mothers, pooled over 32 states. It equals relative recording only if case finding and the outcomes counted, such as fetal deaths, do not differ between the groups. For Hispanic mothers there is no clear difference within states. The [recording evidence note](20261211-surveillance-recording-evidence.md#recording-by-maternal-race-and-hispanic-origin-within-states) and the [held-out checks](20261218-state-ratio-heldout-checks.md#one-ratio-per-state-does-not-hold-for-black-and-white-mothers) give the details. A model with a recording term for each group would carry this into stage 2.
2. **Live births against expectation by race within states.** For each programme that excludes terminations, compare each group's surveillance rate with its age-expected rate. The ratio between groups within a state estimates the relative live birth share, `1 - reduction`. A lower value means more affected pregnancies end before birth, or a lower rate at conception. This needs births by state, race, Hispanic origin and maternal age from CDC WONDER. The repository holds births by state and race, and by state, race and year, but not by age.
3. **Termination by race from programme type.** Compare analysis 2 between programmes that count terminations and those that do not. This contrast lies between states, so geography confounds it. Termination counts are also incomplete. Treat it as a weak check.

Together, analyses 1 and 2 give each group's live birth prevalence relative to White mothers. A group-specific DSP model could then take them as observations. The [subgroup note](20260803-group-reduction-recording-identification.md) of August explains why certificate counts alone cannot do this.

### Limits

- The surveillance tables have no joint split by race and age. The age adjustment must come from each group's births by age, an approach called indirect standardisation.
- CDC WONDER hides counts from 1 to 9. Small groups will be usable in few states.
- NBDPN programmes and CDC WONDER may classify race differently.
- Stillbirths are more common among Black mothers in general. If that holds for affected pregnancies, programmes that count fetal deaths would show a higher rate for Black mothers with no difference in live births.

## Economic status

### What the data hold

No surveillance table in the database splits cases by income, insurance or education. The natality records hold payment source for the delivery, maternal education and receipt of WIC, the federal nutrition programme for low-income mothers and young children. They hold no state from 2005. Payment source is a rough proxy for income, and Medicaid eligibility rules differ by state.

### Medicaid against private insurance

The [subgroup note](20260803-group-reduction-recording-identification.md) of August compared payers by age band. The tables here repeat that comparison on the current database, match each birth to private-insurance rates at the same single year of maternal age, and add a split by race.

Recorded cases per 10,000 live births, 2016–2024:

| Payment source | Under 25 | 25–34 | 35–39 | 40 or over | All ages | Births at 35 or over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Medicaid | 2.74 | 3.39 | 13.70 | 46.91 | 5.35 | 12.9% |
| Private insurance | 2.61 | 3.03 | 8.32 | 25.87 | 5.06 | 24.6% |
| Self-pay | 2.51 | 3.87 | 14.09 | 48.59 | 7.33 | 21.2% |

Medicaid recorded cases divided by those expected at private-insurance rates for the same single year of age:

| Maternal age | All flags | Confirmed flags only | Non-Hispanic White | Hispanic | Non-Hispanic Black |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 25 | 1.01 | 0.88 | 1.07 | 0.91 | 1.44 |
| 25–34 | 1.17 | 1.18 | 1.18 | 1.37 | 1.33 |
| 35–39 | 1.62 | 1.49 | 1.49 | 1.68 | 1.37 |
| 40 or over | 1.80 | 1.73 | 1.73 | 1.70 | 1.53 |
| All ages | 1.34 | 1.28 | 1.30 | 1.40 | 1.40 |

The race columns use all flags and match on race as well as age. Every cell holds at least 238 Medicaid recorded cases.

Among White and Hispanic mothers, the two payers have similar rates under 25, and the Medicaid excess grows with age. Among Black mothers the excess is 33% to 53% at every age. Self-pay births also have high rates at older ages. This note does not examine them further.

### What the pattern could mean

Prenatal diagnosis and termination are most common at older maternal ages. De Graaf's 2018 estimates imply reduction of 22% under 35 and 47% at 35 or over. Less of either among Medicaid births would raise their recorded rate most at older ages. That fits the pattern among White and Hispanic mothers.

The public files cannot rule out other explanations:

- **Recording.** A difference in recording between payers would not need to depend on age. It fits the pattern among Black mothers better. If recording depends on whether the diagnosis was made before birth, a difference in prenatal diagnosis would change recording too. The direction of that effect is not known.
- **State.** The share of births paid by Medicaid varies by state, and so does recording. Certificate prevalence over surveillance prevalence runs from 0.18 to 0.86 across states. The microdata have no state, so this cannot be removed.
- **Prevalence at conception.** The comparison assumes that payers share one Morris curve at each age.

As the August note concluded, a payer contrast cannot be split into recording and reduction without more evidence.

### Routes to separating the effects

1. **Describe it now.** Report payment source, education and WIC, standardised by single year of age and race, with the state caveat. This needs no new data.
2. **Restricted-use NCHS files.** These natality files carry state and county of residence and need an application to NCHS. They would allow comparisons within states, a match to the state ratio model's state ratios, and a link to county income measures. They would also let the race analyses run on the microdata.
3. **Surveillance by insurance or education.** Some programmes may tabulate cases by payer if asked. None of the published tables does.
4. **Published evidence.** Studies of prenatal testing and termination by insurance or income could serve as priors.

A group-specific DSP model for payment source would rest on priors for both reduction and recording. No surveillance count would constrain it.

## Order of work

1. **Race analysis 2.** Extract births by state, race, Hispanic origin and maternal age from CDC WONDER. Compute live births against expectation by race within states. It uses tracked aggregates and bears on paper 2.
2. **The age split in the DSP models.** Test whether the age misfit comes from reduction or from recording. Neither paper in the [paper plan](../plans/2026-12-20-papers.md) needs this. It matters for estimates of prenatal reduction.
3. **A national level from state counts, with case-finding calibration.** This needs stage 2 of the state model, priors for case finding and fetal deaths, and the anchor interface change. It is the largest piece of work. The [live-birth level note](20261222-live-birth-level.md) gives a simpler route to a national total, so this is on hold.
4. **Registries and false-positive priors.** Add them as checks once the above exist.
5. **Economic status.** Describe it from the certificates now. Decide whether to apply for the restricted files.

## Open decisions

- Whether to build the level from programmes that exclude terminations only, or to model termination capture in every programme.
- Which programme type is the reference for case finding. Minnesota is the only active programme that excludes terminations.
- Whether CDC WONDER offers births by state, race and single year of age without hiding counts, or only by age band.
- Whether to apply for the restricted NCHS files.

## Limits

- The comparisons here were chosen after seeing the data. They are exploratory.
- For most programmes, the outcomes counted and the case finding come from directory entries. Programme comments sometimes contradict them.
- National maternal ages differ from each programme's. The floor argument and the age split use national figures as a guide.
- The payment tables leave out births with no Down syndrome checkbox value and births with other or unknown payment sources.
- Nothing here validates the `ds_pred_missing*` flags or identifies which births were missed.

## Reproduction and outputs

The queries and their outputs are in [`data/20261220-surveillance-cross-reference/`](data/20261220-surveillance-cross-reference/):

- `programme_types.sql` reads tracked CSVs and writes `programme_type_states.csv` and `programme_type_summary.csv`.
- `payment.sql` reads the accepted natality database, which is not tracked, and writes `payment_rates.csv`, `medicaid_vs_private.csv` and `medicaid_vs_private_by_race.csv`.
- `manifest.json` records the SHA-256 hash of each input and query, and the definitions used.

Run each query in DuckDB from the repository root, as its header shows. Each writes its CSVs with `COPY`. Figures for the DSP models come from the tracked [refit tables](data/20261219-dsp-refits/main_fits/). Figures for the state ratio model come from the [held-out checks](20261218-state-ratio-heldout-checks.md).
