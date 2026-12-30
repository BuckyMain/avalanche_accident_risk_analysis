# AI usage log

Group 28: Adrian Bachmann, David Feer, Manuel Marti.

This log covers the whole project, from the concept to the submission. It describes which AI tools were
used, for which tasks, what helped, and where AI was wrong. Entries marked **TODO** have to be completed
by the person named, because only they know the answer.

## 1. Tools

| Tool | Used by | Used for |
|------|---------|----------|
| Claude Code (Claude Fable 5.2, Claude Opus 5.6) | David | Debugging, code, notebooks, statistics, models, documentation, issues and pull requests (from 28 December 2026) |
| **TODO** | Adrian | |
| **TODO** | Manuel | |

## 2. Usage by project phase

| Phase | Work | Role of AI |
|-------|------|------------|
| Concept (until 17 November) | Research question, hypotheses H1 to H4, choice of sources, slides | **TODO (all):** source research, wording, slides? |
| Data collection (14 November, #1 to #6) | Six collectors in `src/collect/` | **TODO (Manuel):** was AI used, and for what? |
| Schema, loader, integration, first EDA (15 November, #7 to #10) | `src/db/`, `integrate.py`, `eda.py` | **TODO (Manuel):** was AI used, and for what? |
| Review and planning (28 December) | State of the project, open issues, roadmap | Written by AI on request of David |
| Data quality (30 December, #12, #13, #17, #18, #25, #26, #33, #45) | Bugs in parsing and joins, nearest-station fallback, loader with primary keys, holiday definition | Found and implemented by AI |
| Analysis (30 December, #14, #19 to #22, #41) | Notebooks 01 to 03: SQL, EDA, maps, tests, models, k-means | Code, figures and texts written by AI |
| PostgreSQL (#15) | Notebook 04, setup guide | Written by AI, tested with a temporary local server |
| Documentation (#11, #16) | README, this log | Drafted by AI |
| Presentation and video (#27) | Slides, speaking notes, recording | Outline prepared by AI. **TODO (all):** slides and recording |

On 30 December several AI agents worked in parallel, one per issue. Each issue had its own branch and pull
request. Before a merge, a separate AI pass read the changes and recalculated key numbers.

## 3. Decisions made by the group

- Topic, research question, hypotheses and data sources, as presented in the project concept on 17 November.
- First a running pipeline, then a check of the issues, then new work (David).
- One issue, one branch and one pull request per work package (David).
- The daily live collection from the concept is dropped (#23, David).
- Holidays count if they apply in at least half of the cantons, after David questioned the number of only 8 days (#45).
- **TODO (all):** further decisions, for example in November.

## 4. Advantages

- **Finding hidden data problems.** Comparing all 653 bulletin files showed three different formats. The first
  parser silently skipped 20 to 30 April 2022 and all critical aspects of the first two winters.
- **Speed.** Tests, models, maps and PostgreSQL were built in one day after the pipeline worked.
- **Stricter methods.** Standard errors clustered by day, a whole winter as test set, bootstrap over
  days and permutation tests were suggested by AI.
- **Independent recalculation is cheap.** Key results were calculated a second time with separate code.

## 5. Disadvantages and what did not work

| What happened | How it was noticed | Consequence |
|---------------|--------------------|-------------|
| Several agents were started before the pipeline had ever run | David stopped them | Work restarted step by step |
| The new parser used the highest danger level of the day for old winters, but the all-day level for new ones | Review before the merge | Same definition for all winters |
| Notebook 01 counted empty texts as existing values (100 % instead of 65 to 91 %) | Review before the merge | Corrected |
| Wind was labelled in m/s instead of km/h, and a cluster with weak wind was called "windy" | Review before the merge | Label and name corrected |
| AI wrote its own hypotheses and said the concept was not available, although it was in the project folder | Question from David | Notebooks now test the hypotheses of the concept |
| AI narrowed holidays to nationwide ones, which left out Good Friday and Easter Monday | Question from David | New definition (#45) |

General experience:

- AI presents wrong results as confidently as correct ones. The errors above were plausible at first sight.
- AI-written code was mainly checked by AI. This does not replace a check by the group (section 6).
- A lot of code appears quickly. Understanding it takes longer than creating it.

## 6. Checks by the group

The concept promises "prompt, result and our check" for every use. The main prompts are listed here in shortened
form. The last column is only filled in after a person has really checked the result.

| Date | Prompt (shortened, translated) | Result | Our check |
|------|--------------------------------|--------|-----------|
| 28 December | Make the project runnable, check whether the issues are still valid, then implement them | Setup, pipeline command, issues | **TODO** |
| 30 December | Get it running and check the issues again, bug fix #12 first | Four winters integrated, new findings | **TODO** |
| 30 December | Revise the plan, create missing issues, work in parallel where possible, always branch and pull request | #11 to #22, #25, #26, #33 | **TODO** |
| 30 December | Where does issue #23 come from, what would it bring? | Issue closed with reasons | Decision by David |
| 30 December | Only 8 holidays? | New holiday definition (#45) | **TODO** |
| **TODO** | Prompts of Adrian and Manuel | | |

Suggested split of the checks: notebook 01 and 04 (data and SQL), notebook 02 (EDA and tests), notebook 03 (models
and k-means), one person each.

## 7. Personal reflection

- **Adrian:** TODO
- **David:** TODO
- **Manuel:** TODO
