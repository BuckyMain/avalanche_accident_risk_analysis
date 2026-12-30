# AI usage log

Group 28: Adrian Bachmann, David Feer, Manuel Marti

This log documents the use of AI tools throughout the project: the tools, the tasks they were used for,
their benefits and their limitations.

## 1. Tools

| Tool | Used by | Used for |
|------|---------|----------|
| Claude Code (Claude Fable 5.2, Claude Opus 5.6) | David | Debugging, code, notebooks, statistics, models, documentation |
| **TODO** | Adrian | |
| **TODO** | Manuel | |

## 2. Usage by project phase

| Phase | Work | Role of AI |
|-------|------|------------|
| Concept | Research question, hypotheses H1 to H4, choice of sources | Checking the validity and feasibility of ideas |
| Data collection (#1 to #6) | Six collectors in `src/collect/` | **TODO (Manuel)** |
| Schema, loader, integration, first EDA (#7 to #10) | `src/db/`, `integrate.py`, `eda.py` | **TODO (Manuel)** |
| Data quality (#12, #13, #17, #18, #25, #26, #33, #45) | Parsing and join errors, nearest-station fallback, loader, holiday definition | Error analysis and implementation with the help of AI |
| Analysis (#14, #19 to #22, #41) | Notebooks 01 to 03: SQL, EDA, maps, tests, models, k-means | Code, figures and texts created with the help of AI |
| PostgreSQL (#15) | Notebook 04, setup guide | Created with the help of AI |
| Presentation and video (#27) | Slides, speaking notes, recording | Outline created with the help of AI |

## 3. Decisions made by the group

- The topic, research question, hypotheses and data sources were defined in the project concept.
- Data quality took priority: the analysis started only after the complete pipeline had run and its results
  had been checked for plausibility.
- The daily live collection planned in the concept was omitted, because no accident data are available for the
  current winter (#23).
- A date counts as a public holiday if it is observed in at least half of the cantons (#45).

## 4. Benefits

- **Data quality:** A systematic comparison of all 653 bulletin files revealed three different formats. Without
  this step, critical aspects would have been missing for two of the four winters.
- **Efficiency:** Routine work such as parsing, plotting and documentation took less time, which left more room
  for methodological questions.
- **Methodology:** AI suggested approaches suited to dependent observations, such as standard errors clustered by
  day, a complete winter as test set and a bootstrap over days.
- **Verification:** Key results were recalculated with separate code.

## 5. Limitations and errors

| Issue | Resolution |
|-------|------------|
| The danger level was defined differently for older and newer bulletin formats, so the winters were not comparable. | One definition for all winters: the highest level of the day |
| Empty text fields were counted as available data, which overstated the coverage of critical aspects (100 % instead of 65 to 91 %). | Corrected in notebook 01 |
| Wind speed was labelled in m/s instead of km/h, which led to a misleading cluster name. | Unit and name corrected |
| The first version of the statistical tests used hypotheses that differed from the project concept. | Tests aligned with H1 to H4 of the concept |
| Restricting holidays to nationwide ones excluded Good Friday and Easter Monday. | Definition extended (#45) |

**Lessons learned**

- Incorrect results were presented as convincingly as correct ones. Plausibility alone is not a sufficient check.
- AI needs the full project context. Missing context led to results that were formally correct but did not answer
  our question.
- AI was also used to review AI-generated code. This does not replace a review by the group.

## 6. Prompts, results and checks

| Task given to AI | Result | Our check |
|------------------|--------|-----------|
| Make the pipeline executable and reassess the open issues | Four winters integrated, data problems identified | **TODO** |
| Revise the project plan and work on the open issues | Notebooks 01 to 04, tests, models | **TODO** |
| Assess the benefit of a daily live collection | Recommendation to omit it | Discussed and accepted |
| Review the definition of public holidays | Extended definition, analysis repeated | **TODO** |

## 7. Reflection

**TODO:** joint reflection of the group (three to five sentences)
