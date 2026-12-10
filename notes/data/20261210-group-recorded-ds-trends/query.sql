
-- Year by maternal group by age-stratum counts, 2000-2025.
-- group_code: 1-6 from mracehisp_c, 7 where Hispanic origin is unknown (mhisp_c = 5).
-- age: 19 means under 20, 45 means 45 and over, otherwise single years (mage_c).
SELECT year,
       CASE WHEN mhisp_c = 5 THEN 7 ELSE mracehisp_c END AS group_code,
       CASE WHEN mage_c < 20 THEN 19 WHEN mage_c > 44 THEN 45 ELSE mage_c END AS age,
       COUNT(*) AS births,
       COUNT(*) FILTER (WHERE ca_down_c IN ('C', 'P', 'N')) AS known,
       COUNT(*) FILTER (WHERE ca_down_c IN ('C', 'P')) AS recorded,
       COUNT(*) FILTER (WHERE ca_down_c = 'C') AS confirmed,
       COUNT(*) FILTER (WHERE ca_down_c = 'P') AS pending,
       COUNT(*) FILTER (WHERE ca_down_c IS NULL OR ca_down_c = 'U') AS unknown,
       COALESCE(SUM(p_ds_lb_nt) FILTER (WHERE ca_down_c IN ('C', 'P', 'N')), 0)
           AS expected,
       -- COALESCE keeps NULL status and NULL chances inside both checks.
       COUNT(*) FILTER (WHERE
           COALESCE(ca_down_c IN ('C', 'P'), FALSE) <> COALESCE(down_ind = 1, FALSE)
           OR COALESCE(ca_down_c = 'N', FALSE) <> COALESCE(down_ind = 0, FALSE))
           AS status_mismatches,
       COUNT(*) FILTER (WHERE p_ds_lb_nt IS NULL
           OR abs(p_ds_lb_nt - 1 / (1 + exp(7.33 - 4.211 / (1 + exp(-0.2815 * (mage_c - 37.23)))))) > 1e-12)
           AS morris_mismatches
FROM us_births
WHERE year BETWEEN 2000 AND 2025
GROUP BY ALL
ORDER BY ALL
