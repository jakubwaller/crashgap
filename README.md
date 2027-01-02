# CrashGap

Do women die more often than men in the same car crash? I checked it with public US crash data
(NHTSA). The result is at [crashgap.jakubwaller.eu](https://crashgap.jakubwaller.eu).

The idea came from reading [*Invisible Women*](https://en.wikipedia.org/wiki/Invisible_Women:_Exposing_Data_Bias_in_a_World_Designed_for_Men) by Caroline Criado Perez.

## The result

I took frontal crashes in the US from 2015 to 2024 where a man and a woman sat in the front of the
same car, both with a seat belt on, and exactly one of them died. If both were the same age and the
seat made no difference, the woman would be the one who died in **54 out of 100** of these crashes.
As an odds ratio this is 1.18. It is based on 6,311 deaths.

| corrected for | women out of 100 | odds ratio | 95% CI |
|---|---:|---:|---|
| nothing | 52 | 1.09 | 1.04 to 1.15 |
| seat | 51 | 1.04 | 0.98 to 1.10 |
| seat and age | **54** | **1.18** | 1.11 to 1.26 |

Age makes the biggest difference. The woman was the younger one in 60% of these cars, and younger
people survive crashes more often, so the simple count hides a part of the gap. If I only take
people at most 10 years apart in age, I get 53 (odds ratio 1.14, 1.06 to 1.22).

This only compares who died when exactly one of the two died. It does not say how likely anyone is
to die in a crash.

### Is it better in newer cars?

Partly. In crashes from 2000 to 2024, corrected for age and seat, it is 56 out of 100 in cars built
before 2000 and 52 in cars from the 2000s. After that I don't see any further improvement.
[NHTSA's own study](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813358.pdf) of
frontal crashes (Table C) also has a drop into the 2000s and no clear change after it.

### Is the passenger seat worse for women?

Maybe a little. Here I looked at cars with two men or two women in the front, where exactly one of
them died (2000 to 2024, corrected for age). With two men it was a bit more often the driver (52 out
of 100). With two women it was a bit more often the passenger (53 out of 100). But if I only compare
people of a similar age, at most 10 years apart, the difference gets smaller and could be just
chance. This is the weakest result here, because the men and the women were in different crashes.

### What about injuries?

FARS, the dataset used above, only says who died. Two others, NASS-CDS (2000–2015) and CISS
(2017–2025), also say how badly people were hurt and how hard the crash was. In an equally hard
crash, a woman's odds of a serious injury are 1.5 times a man's in NASS-CDS (95% CI 1.1 to 2.0) and
1.6 times in CISS (0.7 to 3.3, and 1 means no difference). Bose 2011 got 1.47 with
NASS-CDS data from 1998 to 2008. The site has more on this under Details, also for moderate injuries and on how much the
numbers depend on single cases.

## How it is calculated

The main number uses cars with exactly one eligible man and one eligible woman (both belted, in the
two front seats, age 16 to 96, light vehicle), so the crash and the car are the same for both. It
comes from a within-car conditional logit with crash-clustered standard errors. The injury numbers
compare belted people in the front seats across all frontal crashes in the sample, with a
design-weighted logistic regression.

Evans' double-pair method and NHTSA's published percentages also count cars where both died. That
pulls a ratio towards 1, so don't compare them with these numbers one to one.

Everything else is in [docs/v1-design.md](docs/v1-design.md) and
[docs/v2-design.md](docs/v2-design.md). That women fare worse is not a new finding (Evans 1988;
Bose 2011; Forman 2019; Atwood, Noh & Craig 2023). This repo recalculates it when new data comes
out.

## The results table

Every estimate is a row in the SQLite table `results`, with its run time, git commit, data years and
the exact definition of who was counted.

| estimand prefix | what it holds |
|---|---|
| `fars_doublepair_*` | the seat-split estimates, age ignored; the pooled row is named `_seatconfounded` because it mixes in the seat |
| `fars_condlogit_*` | age-adjusted female and seat effects; `_pooled` is the headline and `_pooled_agecomparable` its close-age check; the `_band_*` rows and the trend slope are the trend section, with `_separatenuisance`, `_agepiecewise` and `_vehage12` as sensitivity refits |
| `fars_samesex_*` | passenger-vs-driver odds inside two-men and two-women cars and their log-ratio; quote the `_ageadj` rows together with `_agecomparable` |
| `{ciss,nass}_svylogit_*` | female injury odds ratios for MAIS 2+ and 3+ in the `base`, `dv` and `dvanthro` tiers, plus `_wtrim95` and the AIS coding pair |

Don't quote a row with fewer than 30 discordant pairs (cars where exactly one died), or fewer than
30 outcome events for the injury rows. The counts are in `cohort_def`, as `n_discordant_pairs` for
the `fars_condlogit_*` and `fars_samesex_*` rows and as `n_events` for the injury rows. `n_pairs`
counts all eligible cars, so it looks like more data than there is.

## Usage

```bash
pip install -e .                       # pandas, statsmodels, streamlit, altair
crashgap ingest --years 2000-2024      # ~470 MB of zips from static.nhtsa.gov, cached in data/raw
crashgap analyze --years 2015-2024     # modern window, the dashboard headline
crashgap analyze --years 2000-2024     # full window, the trend sections
crashgap analyze-v1 --years 2015-2024  # age-adjusted rows, modern window
crashgap analyze-v1 --years 2000-2024  # age-adjusted rows, full window
crashgap ingest-severity               # CISS + NASS-CDS
crashgap analyze-v2                    # injury odds ratios
crashgap dashboard                     # Streamlit on :8501
```

Everything lands in `data/crashgap.db` and every step is idempotent. The dashboard reads the
latest run per estimand family and window, so both windows need both `analyze` and `analyze-v1`.

## Refresh

FARS and CISS each publish one new year a year, and NHTSA also revises old ones. After each FARS
release I run `deploy/refresh.sh` by hand on the server. It downloads all FARS and CISS years again
(NASS-CDS ended in 2015) and re-runs everything on a copy of the DB, which goes live only if every
step worked. The page reads the new numbers by itself. The ones in this README have to be
changed by hand, and so does the picture of a shared link: edit `deploy/preview.html` and save a new
1200x630 screenshot of it as `deploy/preview.png`. From the repo root:

```bash
docker compose run --rm --build -e CRASHGAP_GIT_COMMIT=$(git rev-parse --short HEAD) --entrypoint bash crashgap deploy/refresh.sh
```

## Data

FARS 2000–2024, CISS 2017–2025 and NASS-CDS 2000–2015 from NHTSA, all US public domain. The newest
FARS year is preliminary and gets revised. FARS changed the code for unknown age in 2009 and the
impact-point codes in 2010, see `crashgap/codebook.py`.

## License

MIT. The data is US-federal public domain.
