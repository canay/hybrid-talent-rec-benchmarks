# Plan of the test with goals that people stated in advance

This plan and its change (section 10) were fixed on 26 December 2026, before a list, a hit rate or an arrival after a list had been computed on the survey. The results on the two collections were known at that time. The present file is a copy edited for readers. Rules, claims, grids and numbers are those of the fixed texts, whose SHA-256 values are `d813cbc4706211ee89bda1ece37698ade04d3634361292a0a9c7c1909f4a7684` for the plan and `322dbea5d5c0746bac12747320a1d5db398091f663351f7c9cfa6e792c700078` for the change. Left out are names of internal files.

## 1. Question

In the test on the two collections a goal is read from the later career. This test takes goals that people named themselves, years before most of the steps that are predicted, and uses every person who named one, whether the goal was reached or not.

## 2. Data

National Longitudinal Survey of Youth 1979, public file 1979 to 2022 (U.S. Bureau of Labor Statistics), 12,686 people born 1957 to 1964. Nobody is identified, and only totals are published. No sampling weights are used.

- Goal. "What kind of work would you like to be doing when you are 35 years old?" Occupation of the 1970 census with three digits. The first valid code of R01701, R01703 and R01705 is the goal of 1979, the first valid code of R08083, R08085 and R08087 the goal of 1982. Valid codes are those of the twelve groups of section 3.
- Careers. Employer roster, rounds 1979 to 2000, occupation of every job in the same coding. Later rounds use other codes and are not read.

## 3. Units

- The first valid code of a job is a record of the round that reports it. Another code of the same job becomes a record only when two rounds in a row that have a code for this job report it and the job has not had it as a record before. 43 percent of the pairs of rounds of one job differ in the code, so that single changes are mostly errors of coding. The record belongs to the first of the two rounds.
- Records are ordered by round, then by the first week of the job, then by the number of the job in the roster. Equal neighbors stay in the career and are no step.
- An instance is a move (two different neighbors) whose record belongs to a round after the one in which the goal was named, while the goal has not been held, and whose step is not the goal. The history is every record before the step. The goal is reached when a later record holds it.
- Totals with these rules. 12,686 people with 104,966 records, 444 candidates, 8,770 households, 11,858 careers with at least two records. Goals of 1979, 10,849 people named one, 9,289 of them have 57,600 instances, 1,687 held the goal later, 1,203 of them after at least one instance, which gives 4,500 instances of people who arrived. Goals of 1982, 9,707 people, 7,707 with 40,879 instances, 1,057 people with 3,455 instances arrived.
- Candidates are all codes that occur as a record or as a stated goal. All lists leave out the occupation held and the goal.
- Groups for the smoothing are the twelve major groups of the codebook (1 to 196, 201 to 246, 260 to 296, 301 to 396, 401 to 579, 580 to 590, 601 to 726, 740 to 796, 801 to 806, 821 to 846, 901 to 976, 980 to 986) and the whole file.
- People of one household (R00001.49) stay together in folds and in the bootstrap.

## 4. Model

The count-based model with its own functions (`src/hcf_counts.py`, `goal_prep.py`, `goal_lists.py`). The skill criterion is left out, since ESCO is not linked to census codes, so that the decision layer has two criteria. Counts use the careers of all people of the training folds with at least two records, and never a stated goal.

Ten folds of households. Each fold is the test once. Inside the nine others every setting is chosen by cross-validation. Each of the nine folds is scored with counts from the eight remaining ones, the hits of the nine are added, and the best value wins, the first one of a grid when values are equal. The order is

1. m of the smoothing in (3, 10, 30, 100, 300), HR@5 of the first-order chain,
2. d of the return rate in (1, 3, 10, 30, 100), HR@5 of the branch without evidence,
3. kappa, beta, delta in (3, 10, 30) x (0.5, 0.75, 1) x (0.5, 0.7, 1), HR@5 of the CF branch,
4. s in (1, 3, 10, 30, 100), log score of z after all moves of the careers,
5. the power gamma in (0, 0.1, 0.25, 0.35, 0.5, 0.75, 1), HR@5 of the model, by the share 1 / (1 + gamma) of the first criterion. Zero means that the goal is not used.

HR@5 is taken over the instances of the goals of 1979 of the validation people, which are the kind of instance that the test has. The settings then go to counts from all nine folds.

## 5. Lists

- chain, the first-order chain
- CF, the CF branch, which knows no goal
- MODEL, closeness of the chance of the step and of the arrival value z for the stated goal, with the power gamma of section 4
- PAPER, the same with the power 0.75 that validation had chosen on the two collections, so that no stated goal enters its choice
- LOOK, PAPER with the one-step lookahead c(j) P(g | j) in the place of z

## 6. Claims

Decided once, on the goals of 1979, over all instances of all people with a stated goal. Intervals are 95 percent percentile intervals of 5,000 draws over households.

- **N1, primary.** The goal was reached later after a larger share of the steps on the list of PAPER than of the steps on the list of CF, interval of the difference above zero.
- **N2, primary.** The gain of PAPER over CF in HR@5 over all instances is larger with the own goals than in 97.5 percent of the rounds with exchanged goals. Given with it are the gain with its interval over households and the mean and the range of the rounds.
- **N3.** HR@5 of PAPER exceeds HR@5 of CF over the instances of the people who reached the goal later. This is H1 with goals known in advance.
- **N4.** HR@5 of MODEL exceeds HR@5 of CF. The power is chosen here, since most wishes are not reached, and zero is one of the choices.
- **N5.** The ratio of observed to expected arrivals after the steps taken is larger with the own goals than in 97.5 percent of the rounds with exchanged goals. Its p value is the share of rounds that reach it, one added above and below.

Exchange of goals. The goals are exchanged among people who are alike, and the whole test is done again with the exchanged goals, 200 times. People are alike when they share the sex, the half of the birth years (1957 to 1960 or 1961 to 1964) and the major group of the last job known in the round in which the goal was named, or had no job up to then. People who named no goal take no part. Counts, settings and lists stay as they are, only the goals change places. If a goal tells nothing about the person beyond sex, age and kind of job, the own goals are one more round of this exchange.

Holm over N3 to N5, two-sided p values of a normal distribution with the bootstrap error. Given beside them without a claim, the difference of N1 in the rounds with exchanged goals, the mean over people, LOOK, steps that stood on one of two lists only, and the same table for the goals of 1982 with the settings of 1979 and moves after the round of 1982, which gets no decision.

## 7. When the result is used

That is decided by the precision of the test and never by its direction. The test is used when the checks of section 8 pass and the interval of the gain of N2 is at most one point wide. It is then reported in full also when N1 or N2 fails. If the interval is wider, one sentence of the paper names the attempt.

There is one run. After it, only an error of the program can lead to a second one, with a record of the error. No further data set, model or variant is added for this question.

## 8. Checks

1. Careers and instances of hand-made people come out as written here, and the totals of section 3 come out from the program.
2. The lists of the new program equal those of the engine of the two collections (`goal_lists.Engine`) on simulated people.
3. Simulated people who all follow their goal give N1, N2, N3 and N5. Simulated people whose goals mean nothing give neither N2 nor N5, also when women and men hold and name different occupations and the goal tells the sex and nothing else.
4. No household of the test fold is part of its counts or of its choices.
5. A second reading checks the program against this text before the run.

After the run the engine of the two collections computes the lists of all test folds again from the saved settings, for the own goals of both years and for one round of exchanged goals, and both must agree.

## 9. What it can show

Whether the step of a person can be foreseen better when the occupation that this person named years before is known to the model, and whether steps on its list were followed by this occupation more often. N2 can show that a stated goal tells something about the next steps which sex, age and kind of job do not tell. It cannot separate the wish from schooling or other traits that go with it. Nobody received a list, so that nothing here shows that a list would help. The file covers the United States from 1979 to 2000 and people from the age of 14 to 43.

## 10. The change before the run

The second reading of the first program used made-up people and found two faults and a stop. The claims of section 6 are written as they stand after the change.

- N5 had compared the ratio of observed to expected arrivals with one. In a made-up file with two sexes, whose goals mean nothing, the ratio is 1.3 and not 1, because people name occupations that are common among people like them and the arrival value is an average over everybody.
- N2 had drawn the goal of another person for every step. A drawn goal may not be the own one, and people with many steps are drawn more often, so that drawn goals are less common than own ones. In four made-up files this gave 0.06 to 0.66 point in favor of the own goal without any meaning.
- People without a record in the roster stopped the counting functions. Careers with fewer than two records now leave the counts, as section 4 says.

The changed program passed the tests of section 8 but was not read a second time before the run. After the run the engine of the two collections gave the same hits in all ten folds.
