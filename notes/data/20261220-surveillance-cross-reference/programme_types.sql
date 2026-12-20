-- Surveillance and certificate prevalence by programme type, 2018-2022.
-- Reads tracked CSVs only. Run from the repository root; it writes the two CSVs beside this file:
--   duckdb < notes/data/20261220-surveillance-cross-reference/programme_types.sql
-- One row per statewide programme in the 2026 NBDPN state pages. Outcome flags and case finding
-- come from the profile for the same source, which uses the 2026 submission where it states them.
-- Case finding is the profile's `ascertainment` category, the one the state ratio model (SSR001) uses.

create or replace temp view states as
with c as (
    select *
    from read_csv_auto('data/surveillance/state-certificate-comparison.csv')
    where period_start = 2018 and period_end = 2022 and statewide
      and source_id like 'nbdpn_2026_state_html_%'
), p as (
    select source_id, geography_code, outcomes_basis, includes_terminations, includes_fetal_deaths,
           ascertainment
    from read_csv_auto('data/surveillance/programme-profiles.csv')
    where source_id like 'nbdpn_2026_state_html_%'
)
select c.geography_code,
       case when p.includes_terminations then 'includes terminations' else 'excludes terminations' end as outcomes,
       case when p.includes_terminations then 'live births, fetal deaths and terminations'
            when p.includes_fetal_deaths then 'live births and fetal deaths'
            else 'live births only' end as outcome_group,
       p.outcomes_basis,
       coalesce(p.ascertainment, 'unknown') as case_finding,
       c.surveillance_cases, c.surveillance_live_births, c.surveillance_prevalence_per_10000,
       c.certificate_cases, c.certificate_live_births, c.certificate_prevalence_per_10000,
       c.certificate_to_surveillance,
       c.certificate_cases is not null and coalesce(c.certificate_years_suppressed, 0) = 0 as has_certificate
from c join p using (source_id, geography_code);

copy (select * from states order by outcomes, geography_code)
to 'notes/data/20261220-surveillance-cross-reference/programme_type_states.csv' (header);

-- programme_type_summary.csv: pooled rates by outcome group, with and without Massachusetts.
-- The pooled ratio divides certificate cases by those implied by each state's surveillance rate,
-- over states with an unsuppressed certificate count.
copy (
with g as (
    select 'all statewide' as grp, * from states
    union all select outcomes, * from states
    union all select outcomes || ', without MA', * from states where geography_code <> 'MA' and outcomes = 'includes terminations'
    union all select outcome_group, * from states
)
select grp as "group",
       count(*) as states,
       count(*) filter (where has_certificate) as states_with_certificate_count,
       sum(surveillance_live_births)::bigint as surveillance_live_births,
       round(sum(surveillance_cases) / sum(surveillance_live_births) * 1e4, 2) as surveillance_per_10000,
       round(sum(certificate_cases) filter (where has_certificate)
             / sum(certificate_live_births) filter (where has_certificate) * 1e4, 2) as certificate_per_10000,
       round(sum(certificate_cases) filter (where has_certificate)
             / sum(certificate_live_births * surveillance_cases / surveillance_live_births) filter (where has_certificate), 3) as pooled_ratio
from g group by grp order by grp
) to 'notes/data/20261220-surveillance-cross-reference/programme_type_summary.csv' (header);
