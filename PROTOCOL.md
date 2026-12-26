# What we wrote down before the last runs

Written December 25, 2026, 16:04 UTC. The runs below started at 17:16 UTC the same day.

## What we had already seen when we wrote this

These were not predicted, and we don't present them as if they were.

- The net that read 100 million digits of π: with learning off, its 256 neurons fired 52 times in the next two million digits, and 41 of its answers were not 7.
- The same net on 0.123456789101112…, share guessed right in each million digits: 17.1, 18.2, 19.0, 20.7, 27.6, 32.8, 37.0, 56.5, 68.5, 77.0%. A new net: 93.3, 99.9, … 99.998%.
- The same net with 26 random neurons reset: 83.9, 99.3, … 99.983%.
- Two more nets with other starting weights, after ten million digits of π: no neuron fires on 93.9% and 91.9% of inputs.

## Questions, measure, predictions

The measure for the first two is the share guessed right in the second million digits of the easy number. A new net has finished learning by then, and it is the slice we had used before.

1. **Does more π mean less learning afterwards?** The easy number after 1, 3, 10 and 30 million digits of π.
   Predicted: at least 99% after one million, at least 97% after three, 40 to 95% after ten, under 40% after thirty (18.2% after a hundred, already seen). We expect the order to hold. This is one seed, so 30 and 100 could swap.
   Added at 16:21 UTC, before the runs: the same question for the two other nets, after ten million digits of π. Predicted: both between 40 and 95%, possibly far apart, because it hangs on the few neurons still awake.
2. **Is it about π?** The easy number after 100 million random digits.
   Predicted: under 30%, the same as after π.
3. **Does it get better by itself?** The burnt-out net reads the easy number for 100 million digits.
   Predicted: between 85 and 99% in the last ten million, below the new net's 99.997%.
4. **When do the lights go out?** Neurons firing per digit while it reads π.
   Predicted: 10 to 20 after one million digits, under 0.1 after ten million.

## Rules

- All of it is seed 1. For the other two seeds we only have the state after ten million digits, so we don't say it happens to every net.
- All four predictions are published with the results, including the ones that fail.
- No rerunning until it looks good. A run that breaks off starts again from the same seed.
- Every repeat of an earlier run has to give the same guesses, digit for digit, or we don't use it.

## Added at 17:45 UTC: twenty nets instead of one

What we had seen by then, on top of the list above: after 100 million random digits the net of seed 1 guessed 20.9, 61.0, 86.0, 97.6, 98.4, 90.7 and 68.7% of the first seven million digits of the easy number. So prediction 2 had failed (61.0%, not under 30%). Random digits and π can't differ much to a net this small, so we take the gap between 18.2 and 61.0% as a sign that nets differ, and that one net is too few.

The code is `fast/net.c` and `fast/many.py`. The first has to give the same bits as `net.py` before any of its results count. Twenty new nets, seeds 101 to 120. The measure stays the same: the share guessed right in the second million digits of the easy number.

5. **Does it happen to every net?** Predicted: the twenty new nets all get at least 99.5%. After 100 million digits of π the median is under 50%, and at least 15 of the 20 are under 90%.
6. **Is it about π, with twenty nets?** The same with 100 million random digits, different ones for every net. Predicted: no difference (two-sided Mann-Whitney test, p above 0.05). Under 0.01 we call it a difference.
7. **How much π does it take?** Predicted medians: at least 99% after one million digits, at least 97% after three, 40 to 95% after ten, under 60% after thirty, and they never go up.
8. **Are they really off?** Learning off, digits 100,000,001 to 102,000,000. Predicted: in at least 15 of the 20 nets no neuron fires on 99% of the digits.
9. **Does resetting 26 random neurons help every net?** Predicted: at least 19 of the 20 get 95% or more.
10. **Do they recover if the easy number goes on for 100 million digits?** Predicted: a median between 85 and 99% in the last ten million.
11. **Does a little sense keep a net awake?** 100 million digits in blocks of 1,000, where every 10th, 100th or 1,000th block comes from the easy number and the rest from π. Measured on the easy blocks among the last ten million digits. Predicted medians: at least 99% with every 10th block, at least 90% with every 100th, under 50% with every 1,000th.
12. **Is it our learning rate?** Seeds 101 to 105 with 0.0003, 0.001 and 0.005 instead of 0.002. Predicted: slower rates burn out later. With 0.0003 the median is still at least 90% after 100 million digits of π, with 0.001 it is under 70%, with 0.005 under 40%.
13. **Is it the fresh optimizer?** (Added at 17:52 UTC, still before any of these runs.) In all of the above, Adam forgets its running averages when the easy number starts. Here the burnt-out net just reads on. Predicted: no help, a median under 50% again.

All twenty go into the results, whatever they do. The net in the post stays the one we had: seed 1, `net.py`.

## Added at 20:02 UTC, dropped at 23:15 UTC: 1,024 nets

We had planned to do the main experiment with 1,024 nets on GitHub's machines (questions 14 to 16). We dropped it before any of them ran, because twenty nets answer the same questions.

## Added on December 26 at 03:21 UTC: where the twenty nets run

The twenty nets had started one after another on our own machine, and five of them had finished the π job: 101, 102, 111, 112 and 113. We have seen their scores. All twenty now run on GitHub's machines, with the same code and the same seeds ([twenty.yml](.github/workflows/twenty.yml)). The numbers we report are from there. By the rule above, the five we already have must come out the same, guess for guess, or we don't use the runs.

## Added on December 26 at 03:38 UTC: two more questions

By now we have seen the results of 5 to 13. All twenty nets came back: at some point in the 100 million digits of the easy number each of them was above 99%, after 2.4 to 11.7 million digits, with 7 to 13 neurons at work at the end. Two things are missing: twenty new nets on the same 100 million digits to compare them with, and an answer to whether a net can read so much π that it doesn't come back.

17. **How do new nets do on 100 million digits of the easy number?** Seeds 101 to 120 again. Predicted: when the numbers get their eighth digit, all twenty are back above 99% within one million digits (over a window of 100,000). At the end more than 100 of their neurons are at work, which means firing on more than 1% of the digits.
18. **Is there a point of no return?** The same twenty nets read 1,000 million digits of π. After 300 and after 1,000 million a copy gets the easy number for 100 million digits. It has come back if any 100,000 digits in a row are at least 99% right. Predicted: after 300 million digits all twenty come back, with a median of more than 10 million digits instead of 5. After 1,000 million at least half of them do, with a median of more than 20 million among those. The copy after 100 million has to be the same as before, guess for guess.

## Added on December 26 at 03:57 UTC: how 17 and 18 came out, and four more questions

17 was right. The new nets were back above 99% within 341,000 to 429,000 digits after the eighth digit, and 245 to 252 of their neurons were at work at the end. 18 was wrong twice: after 300 million digits of π 18 of the 20 came back, not all of them, and after 1,000 million it was 5, not at least 10. The medians were in the range we wrote down: 25 and 43 million digits.

19. **What goes wrong while they practice?** The nets of question 11 that got every 10th block from the easy number had it 99.7% right after ten million digits and 88% between thirty and forty million, while the numbers still had six digits. Their curve has teeth. It drops each time the numbers reach the next hundred thousand, and from some point on it doesn't heal. Our guess: they don't forget anything, they can't learn the new first digit. The same nets on the same digits again, now counted for each place in the number. Predicted: from 500,000 to 999,999, which is 28.9 to 58.9 million digits into the run, the median net gets each of the last five digits right at least 97% of the time and the first one less than half of the time.
20. **Is half enough?** The same with every second block from the easy number. Predicted: a median of at least 95% on the easy blocks among the last ten million digits.
21. **Does the reset still work after a billion?** 1,000 million digits of π, then new weights for 26 random neurons, then 100 million digits of the easy number. Predicted: at least 19 of the 20 get 95% or more of the second million, and after the eighth digit the median net is back above 99% within one million digits.
22. **Does a slow learning rate only put it off?** Seeds 101 to 108 with 0.0003, for 1,000 million digits of π. A new net at that rate gets 97.1% of the second million. Predicted medians: at least 90% after 300 million digits of π and under 60% after 1,000 million.

## Added on December 26 at 04:19 UTC: how 19 to 22 came out, and one more look

- 19: wrong, and the wrong way round. From 29 to 58 million digits into the run the median net had the first digit of every number right, 100.0% of the time. It was the last digit that went: 26.7%. The ones in between were at 99.9, 99.9, 99.9 and 97.4%.
- 20: wrong. With every second block from the easy number the median was 89.3% in the last ten million digits, not 95%. Again it was the last digit.
- 21: right about the second million (all twenty between 98.4 and 99.0%), wrong about the eighth digit. The median net needed 1.76 million digits to recover, not under one million. New nets need 0.36 million.
- 22: wrong after 300 million digits of π (84.1%, not at least 90%), right after 1,000 million (19.4%).

23. **What do they say instead of the last digit?** The nets of question 19 once more, now keeping every guess, and the weights every ten million digits. In all the other places of a number the right answer is nearly always the digit that stood there in the number before. Only the last one needs a 1 added. Our guess is that the net repeats that one too. Predicted: between 41 and 58 million digits into the run, more than half of the median net's mistakes on the last digit are the last digit of the number before.

## Added on December 26 at 04:55 UTC: how 23 came out, and what we think happens

Wrong. Only 12.1% of the median net's mistakes on the last digit are the last digit of the number before. They are spread about evenly over all the wrong digits.

So we looked again, this time without a prediction. In every hundred thousand we asked how many of the twenty nets get the last digit back, which is to say at least 990 of 1,000 in a row ([last-digit.csv](results/last-digit.csv)): 20, 20, 19, 8, 2, 0, 1, 0, 2, from the 100,000s to the 900,000s. And with learning off we gave the nets numbers that differ in nothing but the first digit ([first-digit.csv](results/first-digit.csv)). At ten million digits the median net got every last digit right from 140,000 to 140,999 and 13% from 240,000 to 240,999. So the first digit matters after all, only not the way we thought. It tells the net where a number ends. When it changes, the last digit has to be learned again.

Two more things we came across later (06:32 UTC), also without a prediction. From the 700,000s on, the nets get a little better at relearning it: the averages over the last 2,500 numbers of each hundred thousand are 100, 100, 97, 77, 63, 39, 43, 52 and 61%, and 17 of the 20 nets do better in the 900,000s than in the 600,000s. We can't explain it. And from 30 million digits on, more than 99% of the digits of π go by without a single neuron firing in the median net, while the counting still wakes 42 of them at 30 million digits and 28 at 60 million ([asleep.csv](results/asleep.csv)).

## How all twenty predictions came out

Medians, and the second million digits of the easy number, where nothing else is said. 14 to 16 belong to the experiment we dropped.

| | we expected | it was | |
|---|---|---|---|
| 1 | after 1, 3, 10, 30 million digits of π at least 99%, at least 97%, 40 to 95%, under 40% | 99.96, 99.96, 99.93, 99.8% | wrong |
| 2 | under 30% after 100 million random digits | 61.0% | wrong |
| 3 | 85 to 99% in the last ten million of 100 million easy digits | 99.996% | wrong |
| 4 | 10 to 20 neurons per digit after one million digits of π, under 0.1 after ten million | 10.6 and 0.08 | right |
| 5 | new nets all at least 99.5%; after 100 million digits of π a median under 50%, at least 15 of 20 under 90% | at least 99.89%; 45.8%, all 20 | right |
| 6 | no difference between π and random digits | 45.8 and 48.7%, p = 0.80 | right |
| 7 | after 1, 3, 10, 30 million at least 99%, at least 97%, 40 to 95%, under 60% | 99.96, 99.97, 99.96, 99.79% | wrong |
| 8 | at least 15 nets where no neuron fires on 99% of the digits | all 20 | right |
| 9 | at least 19 nets with 95% or more after the reset | all 20 | right |
| 10 | 85 to 99% in the last ten million of 100 million easy digits | 99.997% | wrong |
| 11 | easy blocks at least 99%, at least 90%, under 50% right with every 10th, 100th, 1,000th block | 58.3, 43.8, 9.0% | wrong twice |
| 12 | at least 90%, under 70%, under 40% with learning rate 0.0003, 0.001, 0.005 | 97.1, 97.5, 34.0% | wrong once |
| 13 | under 50% if the optimizer isn't reset | 62.8% | wrong |
| 17 | new nets back above 99% within one million digits after the eighth digit, more than 100 neurons at work | 0.43 million at most, 245 or more | right |
| 18 | after 300 million digits of π all 20 learn to count again, after 1,000 million at least 10 | 18 and 5 | wrong twice |
| 19 | while they practice, the first digit is right less than half of the time, the others at least 97% | 100%; the last digit 26.7% | wrong |
| 20 | at least 95% in the last ten million digits with every second block | 89.3% | wrong |
| 21 | after 1,000 million digits of π and a reset at least 19 nets with 95% or more; back within one million digits after the eighth | all 20; 1.76 million | half right |
| 22 | with learning rate 0.0003 at least 90% after 300 million digits of π, under 60% after 1,000 million | 84.1 and 19.4% | half right |
| 23 | more than half of the mistakes on the last digit repeat the number before | 12.1% | wrong |

Six right, fourteen wrong at least in part.
