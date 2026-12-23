"""Study variable definitions and ordered feature lists."""

from enum import StrEnum


class Variables(StrEnum):
    """Column names, with the source codes of each imported column.

    ``Years:`` lists the data years in which the CDC import fills a column. In
    other years the column is NULL, even if the source file has such a field.
    A test compares these years with ``config/natality/layouts``.
    """

    DATAYEAR = "datayear"
    """Year Birth of Child (Data Year). Positions 1-4. Years: 1989-2002."""
    BIRYR = "biryr"
    """Year of Birth. Positions 176-179. Years: 1989-2002."""
    DOB_YY = "dob_yy"
    """Year of birth (4-digit, e.g. 2023). Years: 2003-2025."""
    DOB_MM = "dob_mm"
    """Month of birth (01 January ... 12 December). Years: 2003-2025."""
    DOB_WK = "dob_wk"
    """Birth day of week (1 Sunday ... 7 Saturday). Years: 2003-2025."""
    DOB_TT = "dob_tt"
    """Time of Birth (HHMM, 0000-2359; 9999 Not Stated). Years: 2009-2025."""
    BFACIL3 = "bfacil3"
    """Birth place recode (1 In Hospital, 2 Not in Hospital, 3 Unknown or Not Stated). Years: 2003-2025."""
    MAGER = "mager"
    """Mother's Single Years of Age (12 = 10-12 years, 13-49 = single years, 50 = 50 years and over). Years: 2004-2025."""
    DMAGE = "dmage"
    """Age of Mother (1989 cert). Single years, 10-49 to 1996 and 10-54 from 1997; this is the age item NCHS publications used. Years: 1989-2002."""
    DMAGERPT = "dmagerpt"
    """Reported Age of Mother (1989 cert). Single years as for DMAGE; 99 Unknown or not stated. Years: 1989-2002."""
    MAGER14 = "mager14"
    """Mother's Age Recode 14 (01 Under 15, 03 15, 04 16, 05 17, 06 18, 07 19, 08 20-24, 09 25-29, 10 30-34, 11 35-39, 12 40-44, 13 45-49, 14 50-54). Years: 2003-2025."""
    MAGER9 = "mager9"
    """Mother's Age Recode 9 (1 Under 15, 2 15-19, 3 20-24, 4 25-29, 5 30-34, 6 35-39, 7 40-44, 8 45-49, 9 50-54). Years: 2003-2025."""
    MAGE36 = "mage36"
    """Age of Mother Recode 36 (1989 cert). 01 Under 15, 02 15, 03 16 ... 41 54; single-year bins. The recode was extended from 36 to 41 categories in 1997 - pre-1997 it tops out at code 36 (age 49), from 1997 at code 41 (age 54). In mage_c the +13 offset maps code 01 ("Under 15", a 10-14 bin) to age 14 - a lower-bound approximation that is immaterial above the lowest analytic age boundary (20). Years: 1989-2002."""
    MAGER12 = "mager12"
    """Age of Mother Recode 12 (named MAGE12 in the source; the import does not read it). 01 Under 15, 03 15, 04 16, 05 17, 06 18, 07 19, 08 20-24, 09 25-29, 10 30-34, 11 35-39, 12 40-44, 13 45-49, 14 50-54. Years: none."""
    MAGER41 = "mager41"
    """Mother's Age Recode 41 (2003 transition file only). 01 Under 15, 02 15, 03 16 ... 41 54; single-year bins in the same coding as MAGE36. The 2003 file carries no MAGER/DMAGE/MAGE36, so this is the only single-year maternal-age source for 2003 (mage_c = mager41 + 13). Years: 2003."""
    MBSTATE_REC = "mbstate_rec"
    """Mother's Nativity (1 Born in the U.S. [50 states + DC], 2 Born outside the U.S. [includes possessions], 3 Unknown or Not Stated). Years: 2003-2004, 2014-2025."""
    RESTATUS = "restatus"
    """Mother's Residence Status. US occurrence: 1 Resident, 2 Intrastate non-resident, 3 Interstate non-resident, 4 Foreign resident. Territories use analogous codes. Years: 1989-2025."""
    MBRACE = "mbrace"
    """Mother's Bridged Race. 2003-2013 uses 2-digit codes: 01-14 for one race and 21-24 for more than one race bridged to a single race. 2014-2019 uses one digit: 1 White, 2 Black, 3 AIAN, 4 Asian or Pacific Islander. Blank = not on certificate. mrace_c uses it only for births without a listed MRACE15 code: about 132,000 in 2014 and 2,923 in 2015. Years: 2003-2019."""
    MRACE = "mrace"
    """Mother's Race, 1989 cert. All years: 01 White, 02 Black, 03 AIAN, 04 Chinese, 05 Japanese, 06 Hawaiian, 07 Filipino. 1989-1991 only: 08 Other Asian or Pacific Islander, 09 All other races. From 1992: 18/28/38/48/58 Asian Indian/Korean/Samoan/Vietnamese/Guamanian, 68 Other A/PI in areas reporting 18-58, 78 Combined other A/PI (includes 18-68). NCHS imputed a listed race for code 09 from 1992. mrace_c puts every code from 04, 09 included, in Asian or Pacific Islander. Years: 1989-2013."""
    MRACEREC = "mracerec"
    """Mother's Race Recode. 1 White, 2 Black, 3 AIAN, 4 Asian/Pacific Islander; Puerto Rico: 0 Other, 1 White, 2 Black. Years: 2003-2013."""
    MRACE31 = "mrace31"
    """Mother's Race Recode 31. 01 White only ... 31 Black, AIAN, Asian, NHOPI, and White; single-race 01-05, multi-race 06-31. Years: 2014-2025."""
    MRACE6 = "mrace6"
    """Mother's Race Recode 6. 1 White only, 2 Black only, 3 AIAN only, 4 Asian only, 5 NHOPI only, 6 More than one race. Years: 2018-2025."""
    MRACE15 = "mrace15"
    """Mother's Race Recode 15. 01 White only ... 14 Other Pacific Islander only, 15 More than one race. The 2015 file also has 2,923 births with the unlisted code 99. Years: 2014-2025."""
    MRACEIMP = "mraceimp"
    """Mother's Race Imputed Flag (Blank Not imputed, 1 Unknown race imputed, 2 All other races [formerly coded 09] imputed; code 2 starts in 1992). Years: 1989-2025."""
    ORMOTH = "ormoth"
    """Hispanic Origin of Mother (1989 cert). 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Other and unknown Hispanic, 9 Origin unknown or not stated. Not reported by Puerto Rico, Northern Marianas, American Samoa. Years: 1989-2002."""
    ORRACEM = "orracem"
    """Hispanic Origin and Race of Mother Recode (1989 cert). 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central/South American, 5 Other/Unknown Hispanic, 6 Non-Hispanic White, 7 Non-Hispanic Black, 8 Non-Hispanic other races, 9 Origin unknown or not stated. Years: 1989-2002."""
    UMHISP = "umhisp"
    """Mother's Hispanic Origin, 1989-cert variant (position 148). 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Other and Unknown Hispanic, 9 Origin unknown or not stated. Years: 2003-2013."""
    MHISPX = "mhispx"
    """Mother's Hispanic Origin (positions 112-114, which are FILLER in 2014-2017). 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Dominican, 6 Other and Unknown Hispanic, 9 Origin unknown or not stated. The Dominican (5) breakout was introduced in 2018. Years: 2018-2025."""
    MHISP_R = "mhisp_r"
    """Mother's Hispanic Origin Recode. 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central and South American, 5 Other and Unknown Hispanic origin, 9 Hispanic origin not stated. Years: 2014-2025."""
    MRACEHISP = "mracehisp"
    """Mother's Race/Hispanic Origin. NCHS uses two incompatible schemes across eras: 2003-2013 = combined Hispanic-origin-and-race (1-5 Hispanic subgroups, 6 NH White, 7 NH Black, 8 NH Other, 9 unknown); 2014+ = race recode built from MRACE31/MRACE6/MRACE15 (1 NH White only, 2 NH Black only, 3 NH AIAN only, 4 NH Asian only, 5 NH NHOPI only, 6 NH more than one race, 7 Hispanic, 8 Origin unknown or not stated). NOTE: this raw field is NOT used for the combined mracehisp_c, which is reconstructed from mhisp_c + mrace_c for one consistent coding across all years (see MRACEHISP_C). Years: 2003-2025."""
    MAR = "mar"
    """Mother's Marital Status. The DMAR column carries the same item in the other years. US/Virgin Islands/Guam/AS/NMI: 1 Married, 2 Unmarried, 9 Unknown or not stated. Puerto Rico: 1 Married, 2 Unmarried parents living together, 3 Unmarried parents not living together, 9 Unknown or not stated. Years: 2003-2013."""
    MAR_P = "mar_p"
    """Paternity Acknowledged (Y Yes, N No, U Unknown, X Not Applicable). Years: 2009-2025."""
    DMAR = "dmar"
    """Marital Status. The MAR column carries the same item in the other years. 1 Married, 2 Unmarried. The US files have no unknown code. Puerto Rico file (not imported): 1 Married, 2 Unmarried parents living together, 3 Unmarried parents not living together, 9 Unknown or not stated. Years: 1989-2002, 2014-2025."""
    DMEDUC = "dmeduc"
    """Mother's Education, 1989-cert variant. 00 No formal education, 01-08 elementary years, 09-12 high school years, 13-16 college years, 17 5+ years college, 99 Not stated, Blank Not on certificate. Read from UMEDUC in 2003. The 2003-cert education item is MEDUC. Years: 1989-2008."""
    MEDUC = "meduc"
    """Mother's Education, 2003 cert. 1 8th grade or less, 2 9th-12th grade no diploma, 3 HS grad/GED, 4 Some college no degree, 5 Associate (AA/AS), 6 Bachelor's, 7 Master's, 8 Doctorate/Professional, 9 Unknown. Years: 2003-2025."""
    UMEDUC = "umeduc"
    """Mother's Education, 1989-cert variant. The NCHS 2003 transition-file record layout names this item UMEDUC (positions 156-157), but the import puts that item in DMEDUC and leaves this column NULL. Codes match DMEDUC: 00 No formal education, 01-08 elementary, 09-12 high school, 13-16 college, 17 5+ years college, 99 Not stated, Blank Not on certificate. Years: none."""
    MEDUC6 = "meduc6"
    """Education of Mother Recode 6 (1989 cert). 1 0-8 years, 2 9-11 years, 3 12 years, 4 13-15 years, 5 16+ years, 6 Not stated. Years: 1989-2002."""
    MEDUC_REC = "meduc_rec"
    """Mother's Education Recode, 1989-cert variant (same code structure as MEDUC6). 1 0-8 years, 2 9-11 years, 3 12 years, 4 13-15 years, 5 16+ years, 6 Not stated, Blank Not on certificate. Years: 2003-2008."""
    MPLBIR = "mplbir"
    """Place of Birth of Mother (1989 cert; replaced by the UMBSTATE/MBSTATE_REC nativity recode from the 2003 revision). 01-51 US states/DC (09 = DC), 52 Puerto Rico, 53 Virgin Islands, 54 Guam, 55 Canada, 56 Cuba, 57 Mexico, 59 Remainder of the World, 61 American Samoa, 62 Northern Marianas, 99 Not classifiable. Years: 1989-2002."""
    DFAGE = "dfage"
    """Age of Father (1989 cert). 10-98 single years, 99 Unknown or not stated. Years: 1989-2002."""
    DFAGERPT = "dfagerpt"
    """Reported Age of Father (1989 cert). 10-98 single years, 99 Unknown or not stated. Years: 1989-2002."""
    FAGE11 = "fage11"
    """Age of Father Recode 11 (1989 cert). 01 Under 15, 02 15-19, 03 20-24, 04 25-29, 05 30-34, 06 35-39, 07 40-44, 08 45-49, 09 50-54, 10 55-98, 11 Not stated. Years: 1989-2002."""
    FAGERPT = "fagerpt"
    """Father's Reported Age. 09-98 single years, 99 Unknown or not stated. Years: 2003-2005."""
    UFAGECOMB = "ufagecomb"
    """Father's Combined Age, 1989-cert variant. 10-98 single years, 99 Unknown or not stated, Blank Not on certificate. Years: 2003-2011."""
    FAGECOMB = "fagecomb"
    """Father's Combined Age, 2003 cert. 09-98 single years, 99 Unknown or not stated. Years: 2004-2025."""
    FAGEREC11 = "fagerec11"
    """Father's Age Recode 11 (from both the 1989 and 2003 certs). 01 Under 15, 02 15-19, 03 20-24, 04 25-29, 05 30-34, 06 35-39, 07 40-44, 08 45-49, 09 50-54, 10 55-98, 11 Not stated. Years: 2003-2025."""
    FBRACE = "fbrace"
    """Father's Bridged Race. 2003-2013 uses 2-digit codes: 01-14 single-race, 21-24 multiple-race bridged to single race, 99 Unknown/not stated/non-reporting, Blank Not on certificate. 2014-2016 uses one digit: 1-4 as for MBRACE, 9 Unknown or not stated. Years: 2003-2016."""
    ORFATH = "orfath"
    """Hispanic Origin of Father (1989 cert). 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Other and unknown Hispanic, 9 Origin unknown or not stated. Not reported by Puerto Rico, Northern Marianas, American Samoa. Years: 1989-2002."""
    ORRACEF = "orracef"
    """Hispanic Origin and Race of Father Recode (1989 cert). 1-5 Hispanic subgroups, 6 Non-Hispanic White, 7 Non-Hispanic Black, 8 Non-Hispanic other or unknown race, 9 Origin unknown or not stated. Years: 1989-2002."""
    FRACE = "frace"
    """Race of Father, 1989 cert. Same codes as MRACE, including 08 and 09 in 1989-1991 only, and 99 Unknown or Not Stated. Years: 1989-2013."""
    FRACEIMP = "fraceimp"
    """Father's Race Imputed Flag (1989 cert). Blank race not changed, 3 All other races formerly coded 09 changed to code 99. Years: 1992-2002."""
    FRACEREC = "fracerec"
    """Father's Race Recode. 1 White, 2 Black, 3 AIAN, 4 Asian/Pacific Islander, 9 Unknown or not stated; Puerto Rico adds 0 Other (not classified as White or Black). Years: 2003-2013."""
    UFHISP = "ufhisp"
    """Father's Hispanic Origin, 1989-cert variant. 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central American (guide wording; equivalent to Central or South American), 5 Other and Unknown Hispanic, 9 Origin unknown or not stated. Years: 2003-2013."""
    FRACEHISP = "fracehisp"
    """Father's Race/Hispanic Origin. 2014+ (built from FRACE31/FRACE6/FRACE15): 1-6 as for MRACEHISP, 7 Hispanic, 8 Origin unknown or not stated, 9 Race unknown or not stated (Non-Hispanic). NOTE: the identically named field in 2003-2013 carries the old 1989-cert recode (1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Other/Unknown Hispanic, 6 NH White, 7 NH Black, 8 NH Other Races, 9 Origin unknown) - do not pool the raw codes across the 2014 break. Years: 2003-2025."""
    FRACE31 = "frace31"
    """Father's Race Recode 31. 01-31 same structure as MRACE31; 99 Unknown or Not Stated. Years: 2014-2025."""
    FRACE6 = "frace6"
    """Father's Race Recode 6. 1 White only, 2 Black only, 3 AIAN only, 4 Asian only, 5 NHOPI only, 6 More than one race, 9 Unknown or Not Stated. Years: 2014-2025."""
    FRACE15 = "frace15"
    """Father's Race Recode 15. 01-15 same structure as MRACE15; 99 Unknown or Not Stated. Years: 2014-2025."""
    FHISPX = "fhispx"
    """Father's Hispanic Origin (position 159, which is FILLER in 2014-2017). Same codes as MHISPX: 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central or South American, 5 Dominican, 6 Other and Unknown Hispanic, 9 Origin unknown or not stated. Years: 2018-2025."""
    FHISP_R = "fhisp_r"
    """Father's Hispanic Origin Recode. Same codes as MHISP_R: 0 Non-Hispanic, 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Central and South American, 5 Other and Unknown Hispanic origin, 9 Hispanic origin not stated. Years: 2014-2025."""
    FEDUC = "feduc"
    """Father's Education (2003 cert). Same codes as MEDUC: 1 8th grade or less, 2 9th-12th grade no diploma, 3 HS grad/GED, 4 Some college no degree, 5 Associate, 6 Bachelor's, 7 Master's, 8 Doctorate/Professional, 9 Unknown. Years: 2009-2025."""
    PRIORLIVE = "priorlive"
    """Prior Births Now Living. 00-30 count of children still living from previous live births, 99 Unknown or not stated. Years: 2003-2005, 2014-2025."""
    PRIORDEAD = "priordead"
    """Prior Births Now Dead. 00-30 count of children dead from previous live births, 99 Unknown or not stated. Years: 2003-2005, 2014-2025."""
    PRIORTERM = "priorterm"
    """Prior Other Terminations. 00-30 count of other terminations (spontaneous/induced at any time after conception), 99 Unknown or not stated. Years: 2003-2005, 2009-2025."""
    LBO_REC = "lbo_rec"
    """Live Birth Order Recode. 1-7 live-birth order, 8 8 or more live births, 9 Unknown or not stated. Years: 2003-2025."""
    TBO_REC = "tbo_rec"
    """Total Birth Order Recode. 1-7 total-birth order, 8 8 or more total births, 9 Unknown or not stated. Years: 2003-2025."""
    ILLB_R11 = "illb_r11"
    """Interval Since Last Live Birth Recode 11. 00 0-3 months (plural delivery), 01 4-11, 02 12-17, 03 18-23, 04 24-35, 05 36-47, 06 48-59, 07 60-71, 08 72+ months, 88 Not applicable (1st live birth), 99 Unknown or not stated. Years: 2009-2025."""
    ILOP_R11 = "ilop_r11"
    """Interval Since Last Other Pregnancy Recode 11. Same bins as ILLB_R11 but measured since last other pregnancy; 88 Not applicable (1st natality event). Years: 2009-2025."""
    ILP_R11 = "ilp_r11"
    """Interval Since Last Pregnancy Recode 11. Same bins as ILLB_R11 but measured since last pregnancy of any kind; 88 Not applicable (no previous pregnancy). Years: 2009-2025."""
    PRECARE = "precare"
    """Month Prenatal Care Began. 00 No prenatal care, 01-10 month care began, 99 Unknown or not stated. Years: 2003-2025."""
    PAY = "pay"
    """Payment Source for Delivery. 1 Medicaid, 2 Private Insurance, 3 Self-Pay, 4 Indian Health Service, 5 CHAMPUS/TRICARE, 6 Other Government (Fed/State/Local), 8 Other, 9 Unknown. Years: 2009-2025."""
    PAY_REC = "pay_rec"
    """Payment Recode. 1 Medicaid, 2 Private Insurance, 3 Self Pay, 4 Other, 9 Unknown. Years: 2009-2025."""
    APGAR5 = "apgar5"
    """Five-Minute APGAR Score. 00-10 raw score, 99 Unknown or not stated. Named FMAPS in 1989-2002, renamed APGAR5 from the 2003 revision. Years: 2003-2025."""
    APGAR5R = "apgar5r"
    """Five-Minute APGAR Recode. 1 score 0-3, 2 score 4-6, 3 score 7-8, 4 score 9-10, 5 Unknown or not stated. Named FMAPSR in 1989-2002 (where code 5 = Not stated), renamed APGAR5R from the 2003 revision. Years: 2003-2025."""
    APGAR10 = "apgar10"
    """Ten-Minute APGAR Score. 00-10 raw score, 88 Not applicable, 99 Unknown or not stated. Years: 2009-2025."""
    APGAR10R = "apgar10r"
    """Ten-Minute APGAR Recode. 1 score 0-3, 2 score 4-6, 3 score 7-8, 4 score 9-10, 5 Not stated/not applicable. Years: 2009-2025."""
    DPLURAL = "dplural"
    """Plurality Recode. 1989-2019: 1 Single, 2 Twin, 3 Triplet, 4 Quadruplet, 5 Quintuplet or higher. From 2020 collapsed to four categories with 4 = Quadruplet or higher (no code 5). Years: 1989-2025."""
    IMP_PLURAL = "imp_plural"
    """Plurality Imputed Flag (IMP_PLUR in source). Blank Plurality not imputed, 1 Plurality is imputed. Years: 2014-2025."""
    SETORDER_R = "setorder_r"
    """Set Order Recode (for multiples). 1 1st, 2 2nd, 3 3rd, 4 4th, 5 5th-16th, 9 Unknown or not stated. Years: 2009-2025."""
    SEX = "sex"
    """Sex of Infant. M Male, F Female. In 1989-2002 infant sex is the CSEX field (coded 1 Male, 2 Female), which is not imported here. Years: 2003-2025."""
    GESTREC10 = "gestrec10"
    """Combined Gestation Recode 10. 01 Under 20 weeks, 02 20-27, 03 28-31, 04 32-33, 05 34-36, 06 37-38, 07 39, 08 40, 09 41, 10 42+ weeks, 99 Unknown. The 1989-2002 field (named GESTAT10) uses different boundaries (04 32-35, 05 36, 06 37-39, 07 40, 08 41, 09 42+) with 10 = Not stated (no 99). Years: 2003-2025."""
    DBWT = "dbwt"
    """Birth Weight in grams (edited). 0227-8165 grams, 9999 Not stated birth weight. Named DBIRWT in 1989-2002, renamed DBWT from the 2003 revision. Years: 2003-2025."""
    DWGT_R = "dwgt_r"
    """Delivery Weight Recode (pounds). 100-400 weight in pounds, 999 Unknown or not stated. Years: 2009-2025."""
    AB_AVEN1 = "ab_aven1"
    """Assisted Ventilation (immediately), 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    AB_AVEN6 = "ab_aven6"
    """Assisted Ventilation > 6 hrs, 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    AB_NICU = "ab_nicu"
    """Admission to NICU, 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    AB_SURF = "ab_surf"
    """Newborn Surfactant Replacement (NCHS field name "Surfactant"), 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    AB_ANTI = "ab_anti"
    """Antibiotics for Newborn, 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    AB_SEIZ = "ab_seiz"
    """Seizures (newborn), 2003 cert. Y Yes, N No, U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    NO_ABNORM = "no_abnorm"
    """No Abnormal Conditions Checked. 1 True, 0 False, 9 Not Reported. Years: 2014-2025."""
    CA_ANEN = "ca_anen"
    """Anencephaly (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_MNSB = "ca_mnsb"
    """Meningomyelocele / Spina Bifida (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_CCHD = "ca_cchd"
    """Cyanotic Congenital Heart Disease (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_CDH = "ca_cdh"
    """Congenital Diaphragmatic Hernia (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_OMPH = "ca_omph"
    """Omphalocele (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_GAST = "ca_gast"
    """Gastroschisis (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_LIMB = "ca_limb"
    """Limb Reduction Defect (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_CLEFT = "ca_cleft"
    """Cleft Lip w/ or w/o Cleft Palate (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    CA_CLPAL = "ca_clpal"
    """Cleft Palate alone (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown or not stated, Blank Not on certificate (non-reporting area). Years: 2004-2025."""
    DOWNS = "downs"
    """Down's syndrome, 1989 cert. Checkbox-style item: 1 Anomaly reported, 2 Anomaly not reported, 8 Anomaly not on certificate, 9 Anomaly not classifiable. Years: 1989-2002."""
    UCA_DOWNS = "uca_downs"
    """Down Syndrome, 1989-cert variant. Checkbox-style item: 1 Anomaly reported, 2 Anomaly not reported, 9 Anomaly not classifiable, Blank Not on certificate. 2003 also has 8 Anomaly not on certificate, which ca_down_c treats as missing. Years: 2003-2015."""
    CA_DOWN = "ca_down"
    """Down Syndrome, 2003 cert. C Confirmed, P Pending, N No, U Unknown, Blank Not on certificate. The import puts this item in CA_DOWN in some years and in CA_DOWNS in the others, and the choice does not always match the NCHS field name. Use COALESCE(ca_down, ca_downs), or ca_down_c, for more than one year. Years: 2004-2007, 2011, 2018-2025."""
    CA_DOWNS = "ca_downs"
    """The same item as CA_DOWN, with the same C/P/N/U codes, in the years when CA_DOWN is empty. Its reporting flag is F_CA_DOWNS in all years. Years: 2008-2010, 2012-2017."""
    CA_DOWN_C = "ca_down_c"
    """Combined Down Syndrome indicator — harmonises DOWNS/UCA_DOWNS/CA_DOWN/CA_DOWNS across years to a single C/P/N/U categorical."""
    CA_DISOR = "ca_disor"
    """Suspected Chromosomal Disorder (2003 cert). C Confirmed, P Pending, N No, U Unknown, Blank Not on certificate. Years: 2004-2025."""
    CA_HYPO = "ca_hypo"
    """Hypospadias (2003 cert). Y Yes (anomaly reported), N No (anomaly not reported), U Unknown, Blank Not on certificate. Years: 2004-2025."""
    NO_CONGEN = "no_congen"
    """No Congenital Anomalies Checked. 1 True, 0 False, 9 Not Reported. Years: 2014-2025."""
    BFED = "bfed"
    """Infant Breastfed at Discharge. Y Yes, N No, U Unknown or not stated. Years: 2009-2025."""
    PREVIS = "previs"
    """Number of Prenatal Visits. 00-98 visits, 99 Unknown or not stated. Years: 2014-2025."""
    PREVIS_REC = "previs_rec"
    """Number of Prenatal Visits Recode. 01 No visits, 02 1-2, 03 3-4, 04 5-6, 05 7-8, 06 9-10, 07 11-12, 08 13-14, 09 15-16, 10 17-18, 11 19+ visits, 12 Unknown or not stated. Years: 2003-2025."""
    WIC = "wic"
    """WIC food received during pregnancy. Y Yes, N No, U Unknown or not stated. Years: 2009-2025."""
    M_HT_IN = "m_ht_in"
    """Mother's Height in Total Inches. 30-78 inches, 99 Unknown or not stated. Years: 2009-2025."""
    BMI = "bmi"
    """Body Mass Index (computed from M_HT_IN and PWGT_R). 13.0-69.9 BMI, 99.9 Unknown or not stated. Years: 2009-2025."""
    BMI_R = "bmi_r"
    """Body Mass Index Recode. 1 Underweight (<18.5), 2 Normal (18.5-24.9), 3 Overweight (25.0-29.9), 4 Obesity I (30.0-34.9), 5 Obesity II (35.0-39.9), 6 Extreme Obesity III (>=40.0), 9 Unknown or not stated. Years: 2009-2025."""
    PWGT_R = "pwgt_r"
    """Pre-pregnancy Weight Recode (pounds). 075-375 weight in pounds, 999 Unknown or not stated. Years: 2009-2025."""
    WTGAIN = "wtgain"
    """Weight Gain during pregnancy (pounds). 00-97 pounds, 98 98 pounds and over, 99 Unknown or not stated. Years: 1989-2025."""
    RF_PDIAB = "rf_pdiab"
    """Pre-pregnancy Diabetes. Y Yes, N No, U Unknown or not stated. Years: 2014-2025."""
    RF_GDIAB = "rf_gdiab"
    """Gestational Diabetes. Y Yes, N No, U Unknown or not stated. Years: 2014-2025."""
    RF_PHYPE = "rf_phype"
    """Pre-pregnancy Hypertension. Y Yes, N No, U Unknown or not stated. Years: 2014-2025."""
    RF_GHYPE = "rf_ghype"
    """Gestational Hypertension. Y Yes, N No, U Unknown or not stated. Years: 2014-2025."""
    RF_EHYPE = "rf_ehype"
    """Hypertension Eclampsia. Y Yes, N No, U Unknown or not stated. Years: 2014-2025."""
    RF_PPTERM = "rf_ppterm"
    """Previous Preterm Birth. Y Yes, N No, U Unknown or not stated. Years: 2004, 2006-2025."""
    RF_INFTR = "rf_inftr"
    """Infertility Treatment Used. Y Yes, N No, U Unknown or not stated. Years: 2009-2025."""
    RF_FEDRG = "rf_fedrg"
    """Fertility-Enhancing Drugs. Y Yes, N No, X Not applicable, U Unknown or not stated. Years: 2009-2025."""
    RF_ARTEC = "rf_artec"
    """Assisted Reproductive Technology. Y Yes, N No, X Not applicable, U Unknown or not stated. Years: 2009-2025."""
    RF_CESAR = "rf_cesar"
    """Previous Cesarean. Y Yes, N No, U Unknown or not stated. Years: 2004, 2006-2025."""
    RF_CESARN = "rf_cesarn"
    """Number of Previous Cesareans. 00 None, 01-30 count, 99 Unknown or not stated. Years: 2004, 2006-2025."""
    NO_RISKS = "no_risks"
    """No Risk Factors Reported. 1 True, 0 False, 9 Not Reported. Years: 2014-2025."""
    LD_INDL = "ld_indl"
    """Induction of Labor. Y Yes, N No, U Unknown or not stated. Years: 2004, 2006-2025."""
    LD_AUGM = "ld_augm"
    """Augmentation of Labor. Y Yes, N No, U Unknown or not stated. Years: 2004, 2006-2025."""
    LD_ANES = "ld_anes"
    """Anesthesia. Y Yes, N No, U Unknown or not stated. Years: 2004, 2006-2025."""
    ME_PRES = "me_pres"
    """Fetal Presentation at Delivery. 1 Cephalic, 2 Breech, 3 Other, 9 Unknown or not stated. Years: 2004, 2006-2025."""
    RDMETH_REC = "rdmeth_rec"
    """Delivery Method Recode (detailed). 1 Vaginal (excludes VBAC), 2 Vaginal after previous c-section, 3 Primary C-section, 4 Repeat C-section, 5 Vaginal (unknown if previous c-section), 6 C-section (unknown if previous c-section), 9 Not stated. Years: 2005-2025."""
    DMETH_REC = "dmeth_rec"
    """Delivery Method Recode (collapsed). 1 Vaginal, 2 C-Section, 9 Unknown. This
    collapsed form applies from 2006; in 2003-2004 the same column is
    instead the DETAILED recode (1 Vaginal, 2 VBAC, 3 Primary C-section, 4 Repeat
    C-section, 5 Not stated, 6 Vaginal unknown-if-previous, 7 C-section
    unknown-if-previous) and it is absent in 2005 - the detailed role passes to
    RDMETH_REC/UDMETH_REC from 2005. Note code 5 = Not stated in the 2003-2004 detailed
    form, not Unknown. Years: 2003-2004, 2006-2025."""
    ATTEND = "attend"
    """Attendant at Birth. 1 Doctor of Medicine (MD), 2 Doctor of Osteopathy (DO), 3 Certified Nurse Midwife/Certified Midwife (CNM/CM), 4 Other Midwife, 5 Other, 9 Unknown or not stated. Years: 2003-2025."""

    # added/computed columns

    YEAR = "year"
    """Birth year harmonised across eras: COALESCE(dob_yy, datayear). dob_yy is the
    4-digit Year of Birth on 2003-revision files (present 2003 onward, including the
    2003 transition file); datayear is the 1989-revision Year Birth of Child (positions
    1-4, present 1989-2002). The two never co-occur, so the COALESCE is unambiguous."""

    MAGE_C = "mage_c"
    """Combined maternal age in single years, harmonised across eras via
    COALESCE(mager, dmage, mage36 + 13, mager41 + 13). mager (2004+) and dmage (<=2002)
    are already single-year ages; mage36 (<=2002 recode) and mager41 (2003 transition
    file only) share the 41-category coding (01 "Under 15", 02 "15 years", ... 41 "54
    years"), so adding 13 maps each code to its single-year age. The 2003 file carries
    none of mager/dmage/mage36, so mager41 is its only single-year source. Code 01 (the
    10-14 "Under 15" bin) maps to 14, a lower-bound approximation that is immaterial
    above the lowest analytic age boundary (20)."""

    MRACE_C = "mrace_c"
    """Combined maternal race, harmonised across all years to 1 White, 2 Black, 3 AIAN,
    4 Asian or Pacific Islander, 5 More than one race, via the fallback chain
    MRACE15 > MRACEREC > MBRACE > MRACE. Asian and NHOPI single-race codes are
    collapsed into 4. Category 5 is only identifiable from MRACE15=15 (2014+) and
    MBRACE bridged-multiple 21-24 (2003-2013, when MRACEREC decides first); MRACEREC
    and the 1989-cert MRACE carry no multi-race code, so multi-race births in
    1989-2013 are folded into single-race categories. Unknown/out-of-range codes
    are NULL (the 1989-cert MRACE has no unknown code - race is imputed)."""

    MHISP_C = "mhisp_c"
    """Combined maternal Hispanic origin, harmonised across all years to 0 Non-Hispanic,
    1 Mexican, 2 Puerto Rican, 3 Cuban, 4 Other and Unknown Hispanic, 5 Origin
    unknown or not stated, via the fallback chain MHISP_R > MHISPX > UMHISP >
    ORRACEM (ORRACEM's non-Hispanic race codes 6-8 map to 0)."""

    MRACEHISP_C = "mracehisp_c"
    """Combined maternal race/Hispanic origin: 1 NH White, 2 NH Black, 3 NH AIAN,
    4 NH Asian or Pacific Islander, 5 Hispanic, 6 NH more than one race. Reconstructed
    from mhisp_c + mrace_c (NOT the raw NCHS MRACEHISP, which is dual-coded across eras
    and absent pre-2003) so the coding is consistent across all years: mhisp_c 1-4 -> 5
    (Hispanic); mhisp_c = 5 (origin unknown) -> NULL (race discarded); non-Hispanic
    multi-race (mrace_c = 5) -> 6; mhisp_c = 0 or NULL -> mrace_c (non-Hispanic race 1-4).
    NB: selection.data gives code 6 (NH multi-race) its own model group (race_idx 6);
    only NULL/other races fall to the Unknown bucket (idx 5). De Graaf has no multi-race
    anchor, so idx 6 carries the same weak s(race, year) fallback as Unknown."""

    DOWN_IND = "down_ind"
    """Recorded Down syndrome: 1 confirmed or pending, 0 not reported, NULL unknown
    or absent. Taken from CA_DOWN_C, then DOWNS, then UCA_DOWNS."""

    P_DS_LB_WT = "p_ds_lb_wt"
    """
    Probability of Down syndrome live birth with terminations. Estimated from surveillance-based
    prevalence for the given year with no additional adjustments (for maternal age or ethnicity).
    """

    P_DS_LB_NT = "p_ds_lb_nt"
    """
    Probability of Down syndrome live birth absent terminations. Estimated from maternal age
    using Morris formula.
    """

    P_DS_LB_WT_MAGE = "p_ds_lb_wt_mage"
    """
    Probability of Down syndrome live birth with terminations. Estimated from surveillance-based
    prevalence for the given year and maternal age.
    """

    P_DS_LB_NT_MAGE = "p_ds_lb_nt_mage"
    """
    Placeholder - declared but NOT yet populated by the pipeline (remains NULL).
    Intended: probability of Down syndrome live birth absent terminations, estimated
    from surveillance-based prevalence for the given year and maternal age.
    """

    P_DS_LB_WT_ETHN = "p_ds_lb_wt_ethn"
    """
    Placeholder - declared but NOT yet populated by the pipeline (remains NULL). The
    ethnicity prevalence table (us-births-estimated-prevalence-ethnicity-2000-2018.csv)
    is loaded but never joined. Intended: probability of Down syndrome live birth with
    terminations, estimated from surveillance-based prevalence for the given year and ethnicity.
    """

    P_DS_LB_NT_ETHN = "p_ds_lb_nt_ethn"
    """
    Placeholder - declared but NOT yet populated by the pipeline (remains NULL).
    Intended: probability of Down syndrome live birth absent terminations, estimated
    from surveillance-based prevalence for the given year and ethnicity.
    """

    P_DS_LB_NT_REDUC = "p_ds_lb_nt_reduc"
    """
    Probability of Down syndrome live birth with terminations, estimated as the maternal-age
    Morris no-terminations risk reduced by the surveillance-based reduction rate for the year:
    P_DS_LB_NT * (1 - reduction[year]).
    """

    DS_CASE_WEIGHT = "ds_case_weight"
    """
    Per-record recording-rate weight for Down-syndrome cases, used to up-weight recorded cases
    toward estimated true counts. For down_ind=1 it is selected by mracehisp_c (1 nhw, 2 nhb,
    3 ai_an, 4 as_pi, 5 his) from us-births-ds-rec-weights.csv, falling back to the year's pooled
    `total` weight when mracehisp_c is NULL/other; 0 for non-cases. Materialised in
    preparation.py.
    """


IMPORTED_VARS: list[str] = [
    str(Variables.DATAYEAR),
    str(Variables.BIRYR),
    str(Variables.DOB_YY),
    str(Variables.DOB_MM),
    str(Variables.DOB_WK),
    str(Variables.DOB_TT),
    str(Variables.BFACIL3),
    str(Variables.MAGER),
    str(Variables.DMAGE),
    str(Variables.DMAGERPT),
    str(Variables.MAGER14),
    str(Variables.MAGER9),
    str(Variables.MAGE36),
    str(Variables.MAGER12),
    str(Variables.MAGER41),
    str(Variables.MBSTATE_REC),
    str(Variables.RESTATUS),
    str(Variables.MBRACE),
    str(Variables.MRACE),
    str(Variables.MRACEREC),
    str(Variables.MRACE31),
    str(Variables.MRACE6),
    str(Variables.MRACE15),
    str(Variables.MRACEIMP),
    str(Variables.ORMOTH),
    str(Variables.ORRACEM),
    str(Variables.UMHISP),
    str(Variables.MHISPX),
    str(Variables.MHISP_R),
    str(Variables.MRACEHISP),
    str(Variables.MAR),
    str(Variables.MAR_P),
    str(Variables.DMAR),
    str(Variables.DMEDUC),
    str(Variables.MEDUC),
    str(Variables.UMEDUC),
    str(Variables.MEDUC6),
    str(Variables.MEDUC_REC),
    str(Variables.MPLBIR),
    str(Variables.DFAGE),
    str(Variables.DFAGERPT),
    str(Variables.FAGE11),
    str(Variables.FAGERPT),
    str(Variables.UFAGECOMB),
    str(Variables.FAGECOMB),
    str(Variables.FAGEREC11),
    str(Variables.FBRACE),
    str(Variables.ORFATH),
    str(Variables.ORRACEF),
    str(Variables.FRACEIMP),
    str(Variables.FRACEREC),
    str(Variables.UFHISP),
    str(Variables.FRACEHISP),
    str(Variables.FRACE31),
    str(Variables.FRACE6),
    str(Variables.FRACE15),
    str(Variables.FHISPX),
    str(Variables.FHISP_R),
    str(Variables.FRACE),
    str(Variables.FEDUC),
    str(Variables.PRIORLIVE),
    str(Variables.PRIORDEAD),
    str(Variables.PRIORTERM),
    str(Variables.LBO_REC),
    str(Variables.TBO_REC),
    str(Variables.ILLB_R11),
    str(Variables.ILOP_R11),
    str(Variables.ILP_R11),
    str(Variables.PRECARE),
    str(Variables.PAY),
    str(Variables.PAY_REC),
    str(Variables.APGAR5),
    str(Variables.APGAR5R),
    str(Variables.APGAR10),
    str(Variables.APGAR10R),
    str(Variables.DPLURAL),
    str(Variables.IMP_PLURAL),
    str(Variables.SETORDER_R),
    str(Variables.PREVIS),
    str(Variables.PREVIS_REC),
    str(Variables.WIC),
    str(Variables.SEX),
    str(Variables.GESTREC10),
    str(Variables.DBWT),
    str(Variables.DWGT_R),
    str(Variables.AB_AVEN1),
    str(Variables.AB_AVEN6),
    str(Variables.AB_NICU),
    str(Variables.AB_SURF),
    str(Variables.AB_ANTI),
    str(Variables.AB_SEIZ),
    str(Variables.NO_ABNORM),
    str(Variables.CA_ANEN),
    str(Variables.CA_MNSB),
    str(Variables.CA_CCHD),
    str(Variables.CA_CDH),
    str(Variables.CA_OMPH),
    str(Variables.CA_GAST),
    str(Variables.CA_LIMB),
    str(Variables.CA_CLEFT),
    str(Variables.CA_CLPAL),
    str(Variables.DOWNS),
    str(Variables.UCA_DOWNS),
    str(Variables.CA_DOWN),
    str(Variables.CA_DOWNS),
    str(Variables.CA_DISOR),
    str(Variables.CA_HYPO),
    str(Variables.NO_CONGEN),
    str(Variables.BFED),
    str(Variables.M_HT_IN),
    str(Variables.BMI),
    str(Variables.BMI_R),
    str(Variables.PWGT_R),
    str(Variables.WTGAIN),
    str(Variables.RF_PDIAB),
    str(Variables.RF_GDIAB),
    str(Variables.RF_PHYPE),
    str(Variables.RF_GHYPE),
    str(Variables.RF_EHYPE),
    str(Variables.RF_PPTERM),
    str(Variables.RF_INFTR),
    str(Variables.RF_FEDRG),
    str(Variables.RF_ARTEC),
    str(Variables.RF_CESAR),
    str(Variables.RF_CESARN),
    str(Variables.NO_RISKS),
    str(Variables.LD_INDL),
    str(Variables.LD_AUGM),
    str(Variables.LD_ANES),
    str(Variables.ME_PRES),
    str(Variables.RDMETH_REC),
    str(Variables.DMETH_REC),
    str(Variables.ATTEND),
]
"""Ordered source columns used by the annual layouts, validation and exports.

Each reviewed CDC layout defines its own storage types and source-code domains.
"""
