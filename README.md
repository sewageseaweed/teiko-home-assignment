# Cell count analysis

A pipeline that loads `cell-count.csv` into SQLite, and a Streamlit dashboard that analyzes immune cell populations across samples:

- **Part 1:** the database schema and loader (`load_data.py`)
- **Part 2:** the relative frequency of each cell population in each sample
- **Part 3:** responders vs non-responders (statistics and box plots)
- **Part 4:** counts of samples and subjects for a chosen subset

## Running it in GitHub Codespaces

1. On the repository page, click **Code → Codespaces → Create codespace on main**. A VS Code editor opens in the browser, with a terminal at the bottom.

2. Wait for the setup to finish. The repository's `.devcontainer/devcontainer.json` builds the codespace with Python 3.9, then runs `make setup` (`pip install -r requirements.txt`) automatically. This takes a few minutes the first time.

   Python 3.9 is pinned because it's the version the project was developed and tested on, and the packages in `requirements.txt` (for example `scipy==1.13.1`) support Python 3.9 to 3.12. Codespaces' default image now ships a newer Python, which they don't support. The image's SQLite is 3.40; the database's `STRICT` tables need 3.37 or newer.

3. Check the versions, and install the dependencies if the setup didn't:

   ```bash
   python --version                                         # 3.9
   python -c "import sqlite3; print(sqlite3.sqlite_version)" # 3.37 or newer
   make setup           # runs: pip install -r requirements.txt
   ```

4. Build the database:

   ```bash
   make pipeline        # runs: python load_data.py
   ```

   This rebuilds `cell-count.db` from `cell-count.csv` and prints the number of subjects, samples and populations it loaded.

5. Start the dashboard:

   ```bash
   make dashboard       # runs: streamlit run app.py
   ```

   If Streamlit asks for an email address the first time it runs, press Enter to skip.

6. Open the dashboard. Codespaces forwards port 8501 and shows a pop-up with an **Open in Browser** button. You can also open the **Ports** tab, find port 8501 and click the globe icon. The URL looks like this:

   ```
   https://<codespace-name>-8501.app.github.dev
   ```

   To print the exact URL from the terminal:

   ```bash
   echo "https://$CODESPACE_NAME-8501.$GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN"
   ```

   The port is private by default, so only you can open it while signed in to GitHub. To share it, right-click port 8501 in the **Ports** tab and choose **Port Visibility → Public**.

   Stop the dashboard with `Ctrl+C`.

### Optional: results from the command line

The Part 3 and Part 4 numbers can also be printed without the dashboard. Both scripts default to the assignment's cohort.

```bash
python subset.py            # Part 4: melanoma, miraclib, PBMC, day 0
python analysis.py          # Part 3: melanoma, miraclib, PBMC

python subset.py --condition carcinoma --time 0 --time 7
python analysis.py --condition carcinoma --treatment phauximab
```

Running locally works the same way: `make setup`, `make pipeline` and `make dashboard`, then open http://localhost:8501.

## Code layout

| File | What it does |
|---|---|
| `config.py` | The CSV and database paths, in one place. Override with `CELL_COUNT_CSV` / `CELL_COUNT_DB`. |
| `domain.py` | The data's coded values (`yes`/`no`, `F`/`M`, `none`), their display labels, the baseline day and the assignment's cohort. Code refers to these names, not the literals. |
| `db.py` | Read-only access to the database: the one place that opens it, used by the command-line tools and the dashboard. |
| `load_data.py` | Part 1: builds `cell-count.db` from the CSV. Standard library only. |
| `frequencies.py` | The single definition of relative frequency, shared by Parts 2 and 3. |
| `analysis.py` | Part 3 statistics. No Streamlit dependency; has a command line. |
| `subset.py` | Part 4 queries. No Streamlit dependency; has a command line. |
| `app.py` | The dashboard. It only displays results; the logic lives in the modules above. |

The dashboard and the command-line scripts call the same functions, so they always give the same numbers. They also read the same database: `config.DB_PATH`, `cell-count.db` next to the code by default. To use another file, set `CELL_COUNT_DB` (and `CELL_COUNT_CSV` for the source), for example `CELL_COUNT_DB=/tmp/test.db make pipeline dashboard`. The app opens the database read-only, and caches query results keyed on the database file's modification time, so rebuilding the database shows up on the next page refresh without restarting the app.

## Part 1: database schema and loader

**Assumptions** (checked against the full CSV before the schema was settled):

- Each subject belongs to one project and has one condition, age, sex, treatment and response across all of their rows.
- Subject IDs are unique across projects, and sample IDs are unique.
- `response` is blank exactly when `treatment = 'none'` (the healthy controls).
- Values in the CSV are all correct: meaning no typos.

**Design:** three tables.

![database_schema](database_schema.png)

Each arrow runs from a foreign key to the primary key it references: `samples.subject_id` → `subjects.subject_id`, and `cell_counts.sample_id` → `samples.sample_id`. One subject has many samples (three in this data: days 0, 7 and 14), and one sample has one count per population (five in this data). The primary key of `cell_counts` is the pair `(sample_id, population)`, so `sample_id` is marked both PK and FK.

**Reasoning:**

- **Normalized to 3NF.** Treatment, response and project describe the subject, not the sample. Storing them on every sample would let copies disagree (one sample says `yes`, another `no`).
- **Cell counts in long format.** Populations are rows, not columns, and the loader treats every non-metadata CSV column as a population. A new population needs no schema or code change.
- **The database enforces the rules.** `STRICT` tables make declared types binding. CHECK constraints cover age, count, sex and response, and keep subject IDs, sample IDs and population names from being blank. The named constraint `response_iff_treated` requires untreated subjects to have no response and treated subjects to have one.
- **Rebuilt from the CSV on every run, then swapped in atomically.** The CSV is the source of truth. A failed load leaves the existing database untouched. Upserts were tried and rejected: they silently overwrote duplicate samples and never removed rows deleted from the CSV.
- **Clear errors.** Bad input stops the load with the file, line and column (for example `line 3: duplicate sample 's1' (first seen on line 2)`).

**Tradeoffs:**

- **Categories are free text.** `condition`, `treatment`, `sample_type` and `population` accept any value, so new ones need no schema change, but a typo such as `miraclb` loads as a new treatment instead of failing. If these values need to be controlled, each would get a lookup table (`conditions`, `treatments`, `sample_types`, `populations`), and the columns would become foreign keys to it. The loader would then reject unknown values with the CSV line, and adding a treatment, condition or population would be a deliberate step: insert one row in its lookup table. A lookup table can also hold metadata, such as a treatment's mechanism or a population's parent lineage. The `response_iff_treated` rule, which currently checks for the text `'none'`, would read a flag such as `treatments.is_control` instead.
- Long format also gives up schema-enforced completeness: nothing guarantees every sample has every population. The loader still ensures it, because every CSV row must have a value in every population column.
- `cell_counts` uses its natural key with `WITHOUT ROWID`, which took the database from 4.4 MB to 2.7 MB. Revisit if something needs a single-column id for each row.
- One treatment per subject. Crossover designs or later lines of therapy would need a `subject_treatments` table keyed by `(subject_id, treatment)`, with response recorded per treatment, and each sample would reference the treatment it follows.
- Rebuilding destroys anything not in the CSV. If the database ever stores annotations or results, loading has to become incremental, with migrations.

**Scaling:** with hundreds of projects and many more samples, the same schema holds. The loader would move to batched inserts or bulk loading, and the database to PostgreSQL, keeping the same tables and indexes. Analyses filter by subject and sample attributes and join through `sample_id`, which the keys and the `samples (subject_id)` index already support.

## Part 2: relative frequency per sample

**Assumption:** a population's relative frequency is its count as a percentage of the sample's total count, summed over every population the sample has.

**Design:** one table with one row per sample and population: `sample`, `subject`, `total_count`, `population`, `count`, `percentage` (52,500 rows). It is computed in SQL with a window function (`SUM(count) OVER (PARTITION BY sample_id)`) in `frequencies.py`.

Three filters narrow the table: **sample**, **subject** and **population**. Each is a multiselect, a blank filter means all values (as in Part 4), and the filters combine, so a row must match all of them. Subject IDs are sorted by their number (`sbj2` before `sbj10`). Filtering happens in pandas on the cached table, so it doesn't re-query the database.

**Reasoning:**

- The definition lives in one SQL CTE, `FREQUENCIES_CTE`, which Part 3 also builds on, so the two tabs can't disagree.
- The total is computed before any filtering, so a filter can never shrink a sample's denominator.
- Populations are read from the data, not hardcoded.
- `NULLIF` avoids dividing by zero for a sample whose counts are all zero.

**Tradeoffs:**

- **Filters hide rows; they never recompute percentages.** Showing only `b_cell` still shows each B-cell count as a share of all five populations, not 100%. This keeps the table consistent with Parts 3 and 4, and the caption above the table says so.
- **A `subject` column was added** so the subject filter's results can be read. The five columns the question asks for are unchanged and in the same order.
- No charts or download. The table answers the question as asked.

## Part 3: responders vs non-responders

> [!NOTE]
> This tab is interactive, but it opens with the settings that answer the assignment's question: melanoma, miraclib, PBMC samples, with the per-subject mean as the observation unit. You can switch to any other condition, treatment and sample type that has both responders and non-responders, or to another observation unit (pooled samples, or a single day: one option per timepoint in the data, today day 0, 7 or 14), and the box plots, results table and findings update to match. Reload the page to return to the defaults. `python analysis.py` prints the default results from the command line.

**Question:** for melanoma patients on miraclib (PBMC samples), which populations' relative frequencies differ between responders and non-responders?

**Assumptions:**

- Each subject has three samples (days 0, 7 and 14), and samples from the same person are not independent.
- Response is a property of the subject, not the sample.

**Design:**

- A two-sided Mann–Whitney U test for each population.
- The primary analysis uses one value per subject: the mean over their three samples. The dashboard also shows pooled samples and each day separately, and the box plots and results table always match the chosen view.
- Reported per population: medians, median difference, effect size (rank-biserial correlation), raw p-value, and Benjamini–Hochberg q-value.

**Reasoning:**

- **Per-subject means.** Pooling all samples counts each patient three times and makes p-values too small (pseudoreplication). Pooled results are still shown next to them, so the effect of this choice is visible.
- **Mann–Whitney.** Relative frequencies are bounded and may be skewed. A rank-based test needs no normality assumption and pairs naturally with box plots.
- **Raw p and FDR side by side.** "Significant" follows the assignment (p < 0.05), and a second column shows which results survive correction for testing five populations.
- **Box plots with independent y-axes.** Populations range from about 9% to 30%, so a shared axis would flatten the smaller ones.
- **Findings are written from the results.** The text and its caveats (repeated measures, multiple testing, effect size, timing) are generated from the chosen cohort's numbers, not hardcoded.

**Result for melanoma, miraclib:** `cd4_t_cell` is the only population with p < 0.05 (per-subject p = 0.012, slightly higher in responders: median 30.2% vs 29.8%). It does not survive FDR correction (q = 0.062), the effect is small (rank-biserial 0.11), and there is no difference at day 0. This is a difference between the groups during treatment, not evidence of a baseline predictor of response.

**Tradeoffs:**

- A mixed-effects model would use all samples without pseudoreplication, but it is harder to explain on a dashboard and needs `statsmodels`. It is the natural next step, along with change from baseline and adjusting for age, sex and project.
- Relative frequencies are compositional (they sum to 100% per sample), so the five tests are not fully independent.
- The tab opens on PBMC samples, as the assignment asks, and whole-blood (WB) samples can be chosen instead.

## Part 4: data subset analysis

> [!NOTE]
> This tab is interactive, but its filters open preselected with the assignment's subset: melanoma, miraclib, PBMC, day 0, all projects. You can change any filter (project, condition, treatment, sample type, time from treatment start), and the counts, summaries and sample table update to match. Reload the page to return to the defaults. `python subset.py` prints the default results from the command line.

**Question:** for melanoma, miraclib, PBMC samples at baseline (day 0), how many samples come from each project, and how many subjects are responders, non-responders, males and females?

**Answer:**

| Summary | Result | Total |
|---|---|---|
| Samples per project | prj1: 384, prj3: 272 | 656 |
| Subjects by response | responders: 331, non-responders: 325 | 656 |
| Subjects by sex | males: 344, females: 312 | 656 |

**Design:**

- One `subset` CTE applies the filters, and every summary is a `GROUP BY` over it, so the summaries always describe the same samples.
- The dashboard has filters for project, condition, treatment, sample type and time from treatment start, preselected with the assignment's subset. It shows the sample and subject counts, the response rate, the male-to-female ratio, the three summaries and the full sample table (with a CSV download).

**Reasoning:**

- **Samples and subjects are counted separately.** Projects are counted in samples, because the question asks for samples. Response and sex are counted in distinct subjects, because they describe a person. With one timepoint the two counts are equal. With several, a subject has up to three samples, so both counts are shown to make the difference visible.
- **Untreated subjects are kept.** Healthy subjects have no response, so they appear as "Untreated (no response)" instead of being dropped. The response counts then always add up to the subject total.
- **Safe SQL.** The filter columns are a fixed list in the code. Only the number of `?` placeholders depends on the selection, and the selected values are always passed as parameters.
- **Filter options come from the data**, so a new project or timepoint appears with no code change.

**Tradeoffs:**

- **A blank filter means all values.** This is the usual convention, but a cleared box could widen the subset without anyone noticing. Each placeholder says what blank means ("All timepoints"), and the sample and subject counts sit above the tables, so a jump in size is visible.
- **The filters are independent.** A combination that matches nothing, such as healthy + miraclib, shows a message instead of empty tables. Linked filters would prevent this but add complexity.
- **Tables only, no charts.**
- On the command line, giving any filter turns off the defaults for the filters not given, so `python subset.py --condition carcinoma` covers all treatments, sample types and timepoints.

## How I would expand
- If this was a real project, I would setup a meeting with the stakeholders to define what their requirments and build the dashboard around that. Some of the features on this assessment are a little over-engineery, but that's simply because of the ambiguity around some of the problems.
- As stated earlier, if we expect more populations and treatments, I would add a lookup table, especially if the inputs are free text to ensure type safety.
- If the project was larger I would be more meticulous in organizing the folder structures in a more maintainable format; the reason why most files sit in the root level is because of how small this project is.
- For a full project, I would like to expand the tool to give the researchers power to query whatever they need. Meaning that the frontend can have easily configured queries to fit their needs.
- Make the UI nicer and more intuitive.
