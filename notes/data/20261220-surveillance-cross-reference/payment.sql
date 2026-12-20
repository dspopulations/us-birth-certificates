-- Recorded Down syndrome by payment source for delivery, 2016-2024.
-- Run from the repository root against the accepted natality database (gitignored). It writes the
-- three CSVs beside this file:
--   duckdb -readonly data/staging/natality/us_births.db < notes/data/20261220-surveillance-cross-reference/payment.sql
-- Recorded means the confirmed or pending checkbox (ca_down_c C or P). Births with no checkbox value are left out.
-- pay_rec: 1 Medicaid, 2 Private insurance, 3 Self-pay. mracehisp_c: 1 non-Hispanic White, 2 non-Hispanic Black, 5 Hispanic.

create or replace temp view cells as
select case pay_rec when 1 then 'Medicaid' when 2 then 'Private' else 'Self-pay' end as payment,
       mracehisp_c as race, mager as age,
       case when mager < 25 then 'under 25' when mager < 35 then '25-34'
            when mager < 40 then '35-39' else '40 and over' end as age_band,
       count(*) as births,
       sum(case when ca_down_c in ('C', 'P') then 1 else 0 end) as recorded,
       sum(case when ca_down_c = 'C' then 1 else 0 end) as confirmed
from us_births
where year between 2016 and 2024 and ca_down_c is not null and pay_rec in (1, 2, 3)
group by all;

copy (
select payment, coalesce(age_band, 'all ages') as age_band, sum(births)::bigint as births,
       sum(recorded)::bigint as recorded, sum(confirmed)::bigint as confirmed,
       round(sum(recorded) / sum(births) * 1e4, 2) as recorded_per_10000
from cells group by grouping sets ((payment, age_band), (payment)) order by payment, age_band
) to 'notes/data/20261220-surveillance-cross-reference/payment_rates.csv' (header);

-- medicaid_vs_private.csv and medicaid_vs_private_by_race.csv:
-- Medicaid recorded cases against those expected if private-insurance rates at the same single year
-- of age (and race, in the second table) applied to Medicaid births.
create or replace temp view oe_cells as
with m as (select race, age, age_band, sum(births) b, sum(recorded) r, sum(confirmed) c from cells where payment = 'Medicaid' group by all),
     p as (select race, age, sum(births) b, sum(recorded) r, sum(confirmed) c from cells where payment = 'Private' group by all),
     pa as (select age, sum(b) b, sum(r) r, sum(c) c from p group by age),
     ma as (select age, age_band, sum(b) b, sum(r) r, sum(c) c from m group by age, age_band)
select 'all' as race, ma.age_band, ma.b, ma.r, ma.c,
       ma.b * coalesce(pa.r / pa.b, 0) as e, ma.b * coalesce(pa.c / pa.b, 0) as ec
from ma left join pa using (age)
union all
select case m.race when 1 then 'non-Hispanic White' when 2 then 'non-Hispanic Black' else 'Hispanic' end,
       m.age_band, m.b, m.r, m.c, m.b * coalesce(p.r / p.b, 0), m.b * coalesce(p.c / p.b, 0)
from m left join p using (race, age)
where m.race in (1, 2, 5);

create or replace temp view oe as
select race, coalesce(age_band, 'all ages') as age_band,
       sum(b)::bigint as medicaid_births, sum(r)::bigint as medicaid_recorded,
       round(sum(e), 1) as expected_from_private, round(sum(r) / sum(e), 3) as observed_over_expected,
       sum(c)::bigint as medicaid_confirmed, round(sum(c) / sum(ec), 3) as observed_over_expected_confirmed
from oe_cells group by grouping sets ((race, age_band), (race));

copy (select * exclude (race) from oe where race = 'all' order by age_band)
to 'notes/data/20261220-surveillance-cross-reference/medicaid_vs_private.csv' (header);

copy (select * from oe where race <> 'all' order by race, age_band)
to 'notes/data/20261220-surveillance-cross-reference/medicaid_vs_private_by_race.csv' (header);
