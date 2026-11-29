# Speaker notes: Review 2, Group G7

Speaker 1 (Chandru): slides 1 to 6, about 5 minutes.
Speaker 2 (Karthikeya): slides 7 to 12, about 5 minutes.

## 1. Title (Chandru, 20 s)
- Good afternoon. We are Group G7, guided by Dr. Alapan Kuila.
- Our question: before anyone labels an item, can an LLM tell how much human annotators will disagree on it?
- I will cover the problem, IAA, prior work and the architecture. Karthikeya will cover the maths, the evaluation and the results.

## 2. Problem (Chandru, 60 s)
- Data: ChaosNLI, with 1,275 NLI items. 100 people labelled each one: Entailment, Neutral or Contradiction.
- Example item: 59 E, 18 N, 23 C. A normal dataset keeps only "E" and throws the conflict away.
- The LLM bars: four of the five models put about 95% on one label, and only Qwen is unsure. Their written answers are E, E, N, E, E.
- Right chart: we grouped the items by agreement. 585 are low, 536 medium and 154 high.
- Fleiss' kappa for the whole set is 0.284, only "fair". On 45.9% of items, two random annotators are more likely to disagree than to agree.
- So the question: can an LLM predict this conflict before anyone labels the item?

## 3. IAA (Chandru, 60 s)
- IAA = how consistently annotators label the same item.
- P_i = the fraction of annotator pairs who agree on item i.
  Example: (59x58 + 18x17 + 23x22) / (100x99) = 0.428.
- Kappa = average agreement, corrected for the agreement you would get by chance. For our data it is 0.284.
- The key link: if our model predicts the vote split p-hat, it also predicts the IAA. Â = sum of p-hat squared = the chance that two annotators agree.
- So predicting the split = predicting IAA, per item, before labelling.
- We score the split with JSD (0 = identical) and check how well predicted IAA matches real IAA.

## 4. Prior work (Chandru, 45 s)
- ChaosNLI, Pavlick: disagreement is real information, not noise.
- Zhou, Meissner: predict the split with RoBERTa. These are our baselines.
- Lee 2023: LLMs miss the minority opinions.
- Ni 2025: asked our question with prompts only, and a smaller fine-tuned model often did better.
- Lyu 2026: already reads internal states, so that idea alone is not new.
- Ours: three access levels compared with the same reader, IAA per item, and a router.

## 5. Architecture (Chandru, 60 s)
- Each item goes once through 5 frozen open LLMs: Qwen, Gemma, OLMo, Mistral, Granite.
- From each model we read 3 levels:
  - L1: the written answer, one-hot, 3 numbers.
  - L2: the probabilities of the 3 label words, 3 numbers.
  - L3: the hidden state, 3,584 or 4,096 numbers.
- Standardise each block: mean 0, sd 1, computed on the training items. L3 is also cut to 64 numbers per model by PCA.
- Concatenate the 5 models: z has 15 numbers at L1 and L2, and 320 at L3.
- The reader, softmax regression, turns z into a predicted split p-hat.
- Only the reader is trained: 48 parameters at L1/L2 and 963 at L3. The LLMs never change.
- Same reader, items and folds at every level, so any difference comes from the information alone.

## 6. Inside one LLM (Chandru, 60 s)
- The prompt ends with "LABEL:". At that position the model holds a hidden state h. That vector is L3.
- The output layer gives every vocabulary word a score: U times h.
- L2 scores each whole label word, which is 2 to 5 tokens, and renormalises over the 3 labels. Only the first token comes from h through U; later tokens are scored at later positions.
- So L2 is not simply 3 numbers computed from L3. Whether h at the answer position says more about disagreement is tested, not assumed.
- L1 is the label in a separate greedy reply; if it cannot be parsed we use the top L2 label (76 of 1,275 items, for at least one model).
- "Now Karthikeya will explain the reader."

## 7. The reader (Karthikeya, 70 s)
- Same example item. It is held out: the reader was trained on the other 1,020 items.
- 1 Input: the answers E, E, N, E, E become one-hot, are standardised and joined into 15 numbers. Qwen's E is 1.848 because Qwen rarely says E.
- 2 Scores: s = b + W z. Each model adds its share to each label. For E: 0.174 (bias) + 0.392 Qwen + 0.191 Gemma - 0.052 OLMo + 0.128 Mistral + 0.201 Granite = 1.033. Same for N and C gives s = (1.033, 0.294, -1.328).
- 3 Softmax: e^1.033 = 2.811, e^0.294 = 1.342, e^-1.328 = 0.265, total 4.418. Divide each by the total to get (0.636, 0.304, 0.060). The humans gave (0.59, 0.18, 0.23).
- 4 Loss: CE for this item = 1.128, which measures how wrong this one prediction is. J = the average CE over the 1,020 training items (0.8877) + lambda ||W||^2. The penalty is added once for the whole model, not per item: 0.0001 x 0.316 = 0.00003, tiny at L1.
- Training (the chart): per score, the error is p-hat - y = (+0.046, +0.124, -0.170): E and N too high, C too low. Per weight, the error times that weight's input: Qwen's E weight gets 0.046 x 1.848 = 0.085, positive, so it goes down. Average this over all 1,020 items, add 2 lambda W from the penalty, move W a step downhill, and repeat until J stops falling (20, 32, 216 steps for L1, L2, L3). If asked which optimiser: L-BFGS, a standard gradient method from 1989, used by scikit-learn.
- The same steps apply at every level. Only z changes.

## 8. Evaluation (Karthikeya, 50 s)
- Two measures: JSD (the distance from the human split, lower is better) and how well predicted IAA matches real IAA.
- Baselines without training: share of LLM answers, mean LLM confidence, and mean confidence with temperature.
- RoBERTa-large-MNLI: as is, with MC dropout, with temperature, and fine-tuned on the votes.
- Cross-fitting: 5 folds, train on 4 and predict the 5th, repeated 3 times. Items with the same premise stay in the same fold.
- No item is ever predicted by a model that saw it, and every method gets exactly the same items.

## 9. Result 1: the vote split (Karthikeya, 60 s)
- Mean JSD, lower is better. Grey = untrained, pink = RoBERTa, blue = our 5 LLMs with the reader.
- The ladder: L1 0.0560, then L2 0.0460, then L3 0.0402. Each deeper level is better.
- RoBERTa fine-tuned on the votes reaches 0.0477: slightly worse than L2 (0.0460, not significant) and clearly worse than L3 (0.0402), by 0.0075.
- The untrained baselines are far worse. RoBERTa as is gets 0.1685.
- Message: the hidden state carries extra information about the split.

## 10. Result 2: IAA (Karthikeya, 70 s)
- Left: how well predicted IAA matches real per-item IAA (1 = perfect).
- The same ladder: L1 0.351, L2 0.442, L3 0.484. RoBERTa fine-tuned gets 0.402.
- Just counting the 5 LLMs' votes gives only 0.322.
- Right: the items are split into thirds by how much people disagree. On clear items L3 and RoBERTa are level. On the most contested third, L3 gets 0.037 and RoBERTa 0.054.
- So the hidden state helps most exactly where annotators conflict.
- The LLMs disagree with each other as much as humans do, but on different items, so the link has to be learned from human votes.

## 11. Router and conclusions (Karthikeya, 70 s)
- Same item, L3 reader: p-hat = (0.801, 0.146, 0.053).
- 1 Score = the probability ranked above each label, so E 0, N 0.801, C 0.947.
- 2 Threshold q-hat = 0.558, the 90% point on calibration items.
- 3 The set keeps scores of at most 0.558, so it is {E} and the item is auto-labelled. The humans also chose E.
- 4 Routing: 2 labels go to 3 annotators, 3 labels go to 10.
- Guarantee: the majority label is in the set at least 90% of the time. We measured 90.5%.
- Chart: 57% of items need no human, and 1.29 annotators per item gives the same error as 5 per item.
- Conclusions: answers < confidences < hidden states. With the same 15 inputs the hidden state still beats the label confidences, by a quarter of the full gain. We beat fine-tuned RoBERTa, mainly on contested items.
- Limitations: one dataset and one prompt; hidden states need open models; the reader needs about 1,000 items with many votes; the gains are small.

## 12. Thank you (Karthikeya, 10 s)
- "Thank you. We are happy to take questions."

## Quick answers for questions
- **How is IAA related?** Predicted split p-hat gives predicted IAA = sum of p-hat squared, the chance that two annotators agree.
- **Concatenation?** The five models' vectors written end to end: 15 numbers, or 320 at L3.
- **How is it solved?** Minimise cross-entropy + lambda ||W||^2 by gradient steps, starting from W = 0 (optimiser: L-BFGS, 1989).
- **L2 vs L3?** L2 = renormalised scores of the 3 whole label words (2-5 tokens each); only the first token is a projection of h. L3 is the whole vector h at the answer position.
- **Standardise?** (x - mean) / sd over the training items, so every feature has the same scale.
- **Methods old?** A simple reader on purpose: the reader stays fixed, so any gain comes from the LLM information.
- **Where are the formulas from?** Kappa: Fleiss 1971. JSD: Lin 1991. Reader: textbook logistic regression. Router: Romano et al. 2020. Â: derived from Fleiss's P_i.
