# Plan of the test on the two collections

This plan was fixed on 25 December 2026, before a test career was prepared or scored. The present file is a copy edited for readers. Rules, hypotheses, margins, grids and numbers are those of the fixed text. Left out are the review of earlier work, names of internal files and notes on earlier drafts. The fixed text has the SHA-256 `00a76e21e0987576d2dca741f2c03df0fb5f6cb7587008b106025c5a28cfd78b`, which `results/tables.json` holds as `protocol_sha256`, so that the hash of this copy is another one.

The comparisons S1 to S9 of this plan are C1 to C9 in the paper. What was added later stands in section 11.

## 1. Task and claims

A person has a career behind them and names an occupation as a goal. The system recommends the next step. The lists hold steps on the way, the goal itself and the occupation held are left out.

The model has three parts, and all of their numbers are counts of logged careers or ratios of such counts. CF says how likely a step is after this career. RL says how likely the goal is reached later once the step is taken. TOPSIS ranks the steps by their closeness to an ideal step over both chances and over the skills of the goal that the step brings.

- Claim of the method (H1). Among people who reached a goal, its lists hold the step they took more often than the lists of its own CF branch, on both sources.
- Claim of the RL branch (H2). The method gives better lists with the value of the step for the goal than with a look one move ahead in its place, on both sources. The value is also a better forecast of later arrivals than plain frequencies, for all careers and not only for those that arrived (S1).
- Claim of the decision layer (S4, S5). TOPSIS lets a user trade chance against the skills of the goal at a known price. It is not claimed to raise the hit rate.
- Stated whatever the outcome. The size of the gap between the counted model and the best list that uses a network. What the longer look adds in the network form. What the recursion adds to the hits of a value that is counted directly.

## 2. Data

The official files of JobHop v2 (revision 766921f12b66) and Karrierewege, prepared by `src/hcf_data.py`. Training 232,780 and 455,129 careers, validation 29,093 and 56,909, test 29,221 and 56,850. Clean validation careers have no twin in training, clean test careers none in training or validation. Candidates are the 3,007 occupations of ESCO 1.1.2 and 3,026 on Karrierewege. Essential skills come from ESCO 1.1.2, 1 candidate on JobHop v2 and 12 on Karrierewege have none. Dates are used by STEP on JobHop v2 only.

No model has been scored on the test careers. The files were read once to prepare arrays, twins and counts. The earlier form of the model worked with 5,395 careers in information technology, taken from all files of both sources. At most 548 and 263 of them can be in the present test files. No result on them led to any choice here, they are marked when the test arrays are made, and H1 and H2 are given without them as well.

## 3. Instances and what the hit rate means

A step is a real move, the occupation x(t+1) differs from x(t). A goal is an occupation that the same career holds for the first time after that step, at any distance. Every pair of a step and such a goal is one instance. The distance is the number of records from the step to the first arrival. Clean validation careers give 182,512 instances (21,853 careers) on JobHop v2 and 88,698 (25,163 careers) on Karrierewege, 32 and 40 percent of them at distance one. The tenth of the careers with the most instances holds 40 and 43 percent of them, so results are given over careers as well.

The goal is a stand-in for a stated wish, read from the later career, and only careers that reached the goal are scored. If h is the career so far, the share of step j among all instances with the same h and g is proportional to p(j | h) P(g is held for the first time later | h, j). The product of the true chances is therefore the best ranking for this test. The model puts z(j, g) in the place of the second chance, which knows the step and not the earlier career. The ranking stays the best one as long as the earlier career changes the chance of the goal by the same factor after every step.

A gain over CF shows that the later record informs the step. It does not show that both chances are right, and it does not show that the step causes the arrival. For a third of the instances the goal is the very next record. All results are given by distance.

## 4. Model

**CF branch**, counted from the careers of others. A counted rule decides between staying, returning to an occupation held before, and moving to a new one, from the person's own record and the counted rates. For a move to a new occupation the row of the occupation held, counted on first moves and smoothed down the ISCO levels, is multiplied by the evidence of the earlier occupations of the person. The evidence of e for j is the log of observed over expected moves to j among careers that held e before, where expected uses the occupation left alone, shrunk with strength k from the ISCO groups of both occupations down to the pair. The latest earlier occupation counts b, the one before b times d, and so on. k in 3, 10, 30, b in 0.5, 0.75, 1, d in 0.5, 0.7, 1, by HR@5 of the branch alone.

**RL branch**, a value learned offline from the logged careers in two steps.

Recursion. State is the occupation held, action the next occupation, reward one at the first arrival at g. After a move into j the record shows another real move with the chance c(j), counted and smoothed down the ISCO levels. 1 - c(j) mixes the end of careers with the day on which the resume was collected, so it is the end of the record and works as a correction for censoring. Moves follow the smoothed move rows, without stays. v solves v(j, g) = c(j) times the sum over m of P(m | j) [1 if m = g, else v(m, g)], by sweeps until no entry changes by more than one in a billion.

Correction by observed returns. v counts moves back to occupations held before and cannot know what a person has held, so it promises too many first arrivals (about 1.5 and 1.4 times the observed number). O(j, g) is the number of real moves into j in the training careers after which g was held for the first time, N(j, g) the number of real moves into j by careers that had not held g up to then. The factor is f(j, g) = (O + s f') / (v N + s), where f' is the same ratio for the ISCO groups of both occupations one level up, one at the top. The value of the method is z = v f, at most one. s from 1, 3, 10, 30, 100 by the mean log score of the forecast of section 8 over all real moves of the clean validation careers, never by the hit rate.

The first term of v alone, c(j) P(g | j), is the look one move ahead. Two and three terms are the looks two and three moves ahead.

**Product.** p(j | h) z(j, g). The power of every value, of this model and of the comparators, is chosen on validation from 0.25, 0.35, 0.5, 0.75 and 1, and a list with another power than one is not called optimal.

**TOPSIS.** Three criteria for a step. x1 = log p(j | h), x2 = log z(j, g), x3 = share of the essential skills of g that belong to j. x1 and x2 are scaled between fixed points, one in a million gives zero and certainty gives one, values below are cut. The ideal step is certain to be taken, certain to lead to the goal and brings all its skills. The anti-ideal has zero on all three. Closeness is d- / (d+ + d-) with Euclidean distances and weights w1, w2, w3 that add up to one.

The share of w1 in w1 + w2 is 1 / (1 + power) for the five powers, by HR@5. w3 is the largest value of its grid for which HR@5 on clean validation careers is at most 0.3 point below the plain product on both sources, one value for both. When no value meets the rule the smallest one is taken and the text says so. The grid is 0.02 to 0.16 in steps of 0.02. Comparators of the layer are the plain product, the weighted sum on the same scales with its own grid (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1) and the same rules, and TOPSIS without skills.

**Network form.** The CF branch is c times the counted branch plus 1 - c times a recurrent network on occupation identities, c by maximum likelihood on the real moves of clean validation careers. The RL branch is the geometric mean of the counted z and a network value. The network value adds the chance of g at the next record, read from the CF network after the step, and the expected number of first arrivals two or more records later from a second recurrent network. That network gives for every occupation the rate of a first arrival one, two, three and four or more records later and is trained on all careers with every later first arrival as a goal (Poisson likelihood). TOPSIS as above with its own weights by the same rules.

The counted model is the method of the paper because every number that it shows to a person is a count of careers or a ratio of such counts. The network form stands beside it in every main table.

## 5. Comparators

Without the goal. Popularity, first-order chain, the counted rule, the counted CF branch, the recurrent network, the mixture, SASRec, STEP with a public text encoder (run without its adapted encoder), and the earlier form of CF-RL-TOPSIS rebuilt on the full lists.

With the goal.

- G1, one move ahead. The counted CF branch times c(j) P(g | j) or times P(g | j), the better one on validation. The same with the chance of g at the next record from the CF network, and from both networks averaged.
- G2, best path on the counted moves, at most five hops.
- G3, best path with the CF network as the sequence model, beam search with ten paths and at most five hops, for the 100 most likely steps, on the mixture.
- G4, the first k steps of the mixture sorted by the distance of their embedding to the goal in the CF network, k in 6, 8, 10, 20.
- G5, cloning network. A recurrent network that reads the goal beside every record and in the output layer, or at the input only, or at both places with the trained CF network as its start.
- G6, influential recommender, written for this study. Causal self-attention with the objective visible to every position and a learned weight for its attention. Every later first arrival serves as objective.
- G7, the counted CF branch plus a times the share of skills, a in 0.25, 0.5, 1, 2.
- G8, a network that reads the goal, trained on top of the fixed CF network, offered on that network and on the mixture.
- G9, counting without a process. The frequency of g times the same correction by observed returns, with expected arrivals from that frequency and s by the same rule.
- G10, two and three moves ahead on the same rows, and v without the correction.

Placebos. (a) Goals taken from other instances of the same tenth of goal frequency. (b) Goals drawn from the training careers that left the same occupation, by how often they went on to them. Goals of both kinds are neither held before nor equal to the step or to a true goal. Where such a group has no free occupation the draw is made from all careers, and the number of these cases is given. (c) Values that know nothing of the goal, c(j) and the sum of z over all goals, as a factor on the counted CF branch.

Other recommenders. z on top of the counted rule, the recurrent network, SASRec and STEP.

## 6. Networks, seeds, selection

- All networks are trained on the training file. Clean validation careers decide settings and number of epochs (patience two, at most 40). Adam, 512 careers or 1,024 pairs of career and goal in a batch, gradients of the arrival network clipped at 5.
- Arrival network, size 128 or 256, dropout 0.1 or 0.3, learning rate 0.001 or 0.0003, by the validation loss. G5, size 256, its three forms, the same dropouts and rates, by HR@5. G6, size 256, one or two blocks, two heads, the same dropouts and rates, by HR@5. G8, size 256, the same dropouts and rates, by HR@5. SASRec, size 128 or 256, one or two blocks, two heads, the same dropouts, learning rate 0.001, by R@10 of the next record.
- Tuning uses seed 42, the chosen setting runs with seeds 42 to 46. For lists with networks a hit is the mean over the five seeds, and their intervals hold for these five trained networks.
- Everything that validation decides is written to `choose.json` before the test files are opened. The marker of the frozen plan holds the hashes of the plan, the code, that file and every network. The test careers are prepared after the marker exists.
- Ties are broken by training popularity and then by the candidate order. The share of ties and HR@5 of the counted CF branch with every tie won and lost are given.

## 7. Measures and hypotheses

HR@5 over all instances is the main measure and decides every hypothesis on hits. HR@5 averaged over careers stands beside it for H1 and H2 with its own interval, and a sentence says so when the two disagree. NDCG@5, HR@10 and HR@1 are given. Results are given by distance (1, 2, 3, 4, 5 and more) and by how usual the goal is (thirds of the frequency with which training careers went on from the occupation held to g). For each main list also the share of the goal's essential skills covered by its five steps. Intervals come from a percentile bootstrap with 5,000 draws over linked test careers, two-sided 95 percent.

Primary, each has to hold on both sources.

- **H1.** HR@5 of the method minus HR@5 of the counted CF branch. Lower end above zero and estimate at least 0.5 point.
- **H2.** HR@5 of the method minus HR@5 of the same TOPSIS list with the look one move ahead in the place of z, at the same w3 and with its own share of w1. Lower end above zero. The same difference of the two products stands beside it.

When H1 fails on a source, the method is not claimed for this source. When H2 fails on a source, the text says for this source that the gain comes from aiming at the goal and not from the value. Only the gain at distance three and more minus the gain at distance one is read as the longer look, and the text takes its words from it.

Secondary, Holm over the list on each source, p values are doubled one-sided ones.

- **S1.** Forecast, all real moves of clean test careers, all occupations not held so far. Log score of z minus that of (a) the frequency with which careers went on to g from the occupation left, (b) the look one move ahead times the constant that fits the training careers, (c) counting without a process (G9). Above zero.
- **S2.** The product with z minus the product with G9. Two-sided.
- **S3.** The product with z minus the best counted path (G2). Above zero.
- **S4.** The method minus the plain product. Above -0.5 point.
- **S5.** TOPSIS minus the weighted sum, each at the w3 of the same rule, (a) share of the goal's skills covered, (b) HR@5. Two-sided.
- **S6.** Placebos. The method with foreign goals minus the counted CF branch, (a) and (b) of section 5. Below zero. (c) The method minus the best list that knows nothing of the goal, chosen on validation. Above zero.
- **S7.** The network form (product) minus the mixture times the best network look one move ahead. Inside -0.3 to +0.3 point.
- **S8.** The network form (product) minus the better of G5 and G6, and minus G3. Above zero.
- **S9.** The method minus the earlier form, and z on top of each other branch minus that branch. Above zero.

Estimates without a test, with intervals. The method and its product minus the best list that reads the goal and uses a network, chosen on validation. The product with z minus two moves, three moves and v without the correction. The counted CF branch minus the counted rule. The network form minus the mixture. TOPSIS without skills. The network form with TOPSIS minus the same with one move.

## 8. The value as a forecast, the second look, subgroup

- Forecast (S1). After every real move of a clean test career each occupation not held so far is held later or not. The log score of a chance is the sum of the Bernoulli log likelihoods over these occupations, averaged over the moves. z is called calibrated when the expected number of arrivals is within 10 percent of the observed one and the ratio in each tenth of the expected arrivals lies between 0.75 and 1.33.
- Second look, describes and decides nothing. For 20,000 real moves of clean test careers on each source, with or without a later new occupation, every occupation not held so far is a goal with the weight q(g | occupation held), the frequency with which training careers went on to g from there, smoothed with 20 pseudo-counts. Five lists, the one without a goal, the products and the TOPSIS lists with one move and with z. The first number is the chance that the step taken is among the five, the second the chance that g is reached later when it was.
- Subgroup. Instances whose goal is one of the 47 or 35 occupations in information technology of the earlier form.
- Worked example. One career of the test file that no rule links to another one, with ages and dates left out.

## 9. Checks

Tests on made-up careers against slow code, among them the control equation against 60,000 simulated careers, the earlier form against its own code, and all stages from the first training to the tables on two made-up sources. One second reading of the code against this text before the marker. A second script computes all table values again from the rank files.

## 10. What validation careers said before the test

HR@5 on all clean validation instances. Powers, weights and strengths were chosen on the same careers, so small differences between lists are a little too friendly. Standard error in brackets.

| Counted model | JobHop v2, 182,512 instances | Karrierewege, 88,698 instances |
|---|---|---|
| counted rule | 19.69 | 43.66 |
| CF branch | 20.04 | 44.22 |
| CF branch with every tie lost and won | 19.05, 20.47 | 43.59, 44.49 |
| best list that knows nothing of the goal | 20.04 | 44.33 |
| product with the look one move ahead | 20.65 | 45.76 |
| product with two and three moves ahead | 21.14, 21.15 | 45.99, 46.08 |
| product with the best path | 20.97 | 46.07 |
| product with v, no correction | 21.08 | 46.07 |
| product with G9 (s 3) | 21.23 | 45.90 |
| product with z (s 10 and 30) | 21.25 | 46.05 |
| TOPSIS with skills, w3 0.12 as the rule picks it | 21.22 | 45.79 |
| weighted sum with skills, w3 0.08 as the rule picks it | 21.12 | 45.76 |
| H2, TOPSIS lists at w3 0.12 | +0.37 (0.05) | +0.33 (0.08) |
| H2 over careers | +0.59 (0.09) | +0.53 (0.11) |
| H2 by distance 1, 2, 3, 4, 5+ | +0.46, +0.24, +0.21, +0.30, +0.52 | +0.35, +0.32, +0.58, +0.07, +0.26 |
| H2, products | +0.60 (0.05) | +0.29 (0.07) |
| z against G9 | +0.02 (0.03) | +0.14 (0.04) |

| Forecast after every real move | JobHop v2, 103,088 moves | Karrierewege, 117,646 moves |
|---|---|---|
| log score of z | -11.655 | -4.310 |
| v without the correction | -12.034 | -4.380 |
| G9 | -11.706 | -4.340 |
| look one move ahead, scaled | -13.033 | -4.591 |
| frequency from the occupation left | -12.906 | -4.516 |
| expected over observed arrivals, z and v | 1.02, 1.55 | 1.06, 1.39 |

The correction was found on part of the validation careers and looked at once on the others, where it gained as much in the log score.

| Networks, one seed, with v in the place of z | JobHop v2, 74,857 instances | Karrierewege, 53,138 instances |
|---|---|---|
| mixture, no goal | 20.97 | 45.00 |
| times counted one move | 21.63 | 46.28 |
| times v | 22.19 | 46.70 |
| times network look one move ahead (both networks) | 22.73 | 47.01 |
| times network value | 22.68 | 46.99 |
| times geometric mean of v and network value | 22.62 | 47.13 |

| Networks that read the goal | JobHop v2, 54,484 instances | Karrierewege, 44,593 instances |
|---|---|---|
| mixture, no goal | 20.99 | 44.74 |
| G5 | 21.28 | 45.53 |
| G8 | 22.31 | 46.45 |
| mixture times network value | 22.84 | 46.74 |

The blocks of networks rest on different shares of the validation careers, so compare inside a block.

## 11. Additions

None of them changes a rule, a hypothesis or a choice of the plan. Those of the last two rows were made after the results were known. The paper marks them with a diamond, gives no p value for them and rests no claim on them.

| | When written | What | Program |
|---|---|---|---|
| A1 | before the marker | goals above the skill level of the occupation held, H1 and H2 for them and for all others, and the rule that draws the worked example | `additions/upward_look.py`, `make_example.py` |
| A2 | before the marker | count of the pair (G11), the training moves from the occupation held into the step after which the goal was reached, shrunk toward the CF branch or the product, k from 3, 10, 30, 100, 300, 1000 by HR@5 on validation careers | `additions/pair_count.py` |
| A3 | during the test run, no result read | how many of the five steps change when the goal is named, validation careers only | `additions/list_change.py` |
| A4 | after the results | the model against the best list without a goal that uses networks and against simpler counted lists, steps back to an occupation held before and steps to a new one | `additions/after_test.py` |
| A5 | after the results | weight of the goal in the second look, evidence behind the steps, order placebo, other values in the place of z, missing skills, direct moves, level of the goal, forecast by evidence, stepping stones, one career with two goals, training without a tenth of the careers, wider grids, careers within reach of the twin rule | `additions/panel_*.py`, `path_look.py` |
