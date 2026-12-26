# A burnt-out neural net

We had a small neural net guess the digits of π, one by one, 100 million times. It never beat chance. By the end it had switched itself off: in the next two million digits its 256 neurons fired 52 times in all, and all but 41 of its answers were 7.

Then we gave it something easy, 0.123456789101112…, every whole number in a row.

| guessed right in the | a new net | after 100 million digits of π | the same, with 26 neurons reset |
|---|---:|---:|---:|
| 1st million digits | 93.3% | 17.1% | 83.9% |
| 2nd million | 99.9% | 18.2% | 99.3% |
| 5th million | 99.997% | 27.6% | 99.99% |
| 10th million | 99.998% | 77.0% | 99.98% |
| 100th million | 99.9997% | 99.999% | not run |

18.2% is nothing: in that million, always saying 2 gets 18.6%.

[Watch one go quiet.](https://channelminusone.github.io/burnout/) The page trains the same net in your browser, and has the burnt-out one to wake up.

## It came back, with six neurons

We let it go on counting. In the first 3.7 million digits its 256 neurons fired 13 times in all. Then, right after 642,952, one of them fired and kept firing.

| neurons at work | since digit | right, just before the next one joined |
|---:|---:|---:|
| 0 | 0 | 18.0% |
| 1 | 3.7 million | 42.4% |
| 2 | 7.1 million | 74.2% |
| 4 | 13.5 million | 99.1% |
| 5 | 16.2 million | 99.999% |
| 6 | 29 million | 99.999%, at the end |

At work means firing on more than 1% of digits, and each share is over 500,000 digits. In the last ten million digits these six fired 56.8 million times and the other 250 fired 42 times.

It can count again, but it doesn't learn the way it did. At 10,000,000 the numbers get an eighth digit, and both nets stumble. The new one was back above 99% after 350,000 digits, ours after 9.2 million.

We had expected 85 to 99% in its last ten million digits. It got 99.996%, and the new net 99.997%. [Wrong again.](PROTOCOL.md)

## Is there a point of no return?

We did it to twenty more nets, each with its own random weights, and let them read on.

![One dot for each net](back.svg)

| digits of π before | learned to count again | after this many digits (median) | neurons at work at the end (median) |
|---|---:|---:|---:|
| none | 20 of 20 | 0.48 million | 248 |
| 100 million | 20 of 20 | 5.0 million | 9 |
| 300 million | 18 of 20 | 25 million | 5 |
| 1 billion | 5 of 20 | 43 million | 2 |
| 1 billion, then 26 neurons reset | 20 of 20 | 1.7 million | 26 |

Every net got 100 million digits of the easy number. It has learned to count when it gets 99% of 100,000 digits in a row. One of the fifteen that didn't had read its billion digits of π and then sat through all 100 million digits of counting without a single neuron firing.

It doesn't have to be π. 100 million random digits did the same to all twenty: 48.7% right in the second million (median), against 45.8% after π.

## Practice doesn't save them

Twenty nets got 1,000 digits of the easy number after every 9,000 digits of π. By ten million digits they had 99.7% of the counting right. Then the numbers reached 200,000.

![The first five digits of a number stay at 100%, the last one doesn't](practice.svg)

In a six-digit number the first five digits are nearly always the same as in the number before. The last one needs a 1 added, so the net has to know which digit is the last one. These nets tell by the first digit. We stopped them at ten million digits, turned learning off and changed nothing but the first digit: from 140,000 to 140,999 they got every last digit right, from 240,000 to 240,999 it was 13% (medians).

So each time the first digit changes, they have to learn again when to add 1.

| numbers | nets that did, of 20 | after this many numbers (median) |
|---|---:|---:|
| 100,000 to 199,999 | 20 | 9,000 |
| 200,000 to 299,999 | 20 | 15,000 |
| 300,000 to 399,999 | 19 | 34,000 |
| 400,000 to 499,999 | 8 | 83,000 |
| 500,000 to 599,999 | 2 | |
| 600,000 to 699,999 | 0 | |
| 700,000 to 799,999 | 1 | |
| 800,000 to 899,999 | 0 | |
| 900,000 to 999,999 | 2 | |

A net has done it when it gets at least 990 of 1,000 last digits in a row right.

Something we didn't expect and can't explain: after the 600,000s they get a little better at it again. At the end of each hundred thousand they had the last digit right in 100, 100, 97, 77, 63, 39, 43, 52 and 61% of the numbers (averages over the last 2,500), and 17 of the 20 nets came further in the 900,000s than in the 600,000s.

They did learn one thing from π: to sleep through it. We looked at the nets with learning off, every ten million digits. From 30 million on, there isn't a neuron left that fires on nearly every digit of π (more than 99% of them). When the counting comes back, some of them do: 42 neurons are at work at 30 million digits, 28 at 60 million, 4 at 100 million (medians, neurons that fire on more than 1% of the digits, [asleep.csv](results/asleep.csv)). We hadn't planned to look at this.

Practice kept what they knew, but not how well they learn. Even 1,000 digits of counting for every 1,000 of π only put it off: in the last ten million digits the nets got 89.3% of the counting right. With 1,000 in 100,000 they ended at 43.8%, and with 1,000 in a million they never learned to count at all.

## The cure is small

Give 26 of the 256 neurons new random weights and leave the other 230 alone. We picked them at random.

After 100 million digits of π all twenty nets then got at least 98.6% of the second million right, after a billion at least 98.3%. The new neurons do the work. Of the 4,600 old ones in the twenty nets, five were at work at the end.

They don't get everything back. When the numbers get their eighth digit, a new net needs 0.36 million digits to be above 99% again, and these need 1.8 million.

## How much π does it take?

We also stopped nets earlier and gave a copy the easy number. This is the share they got right in its second million digits.

| digits of π before | our net | twenty more, median | lowest to highest |
|---|---:|---:|---:|
| none | 99.9% | 99.91% | 99.89 to 99.93% |
| 1 million | 99.96% | 99.96% | 99.94 to 99.97% |
| 3 million | 99.96% | 99.97% | 99.96 to 99.98% |
| 10 million | 99.93% | 99.96% | 99.95 to 99.97% |
| 30 million | 99.8% | 99.79% | 99.49 to 99.88% |
| 100 million | 18.2% | 45.8% | 18.2 to 89.4% |
| 300 million | | 18.2% | 18.2 to 35.8% |
| 1 billion | | 18.2% | 18.2 to 18.4% |

Going quiet is not the end. After 30 million digits of π no neuron of our net fires on 99.6% of the easy digits, but 32 of them can still be reached, and that is enough to learn to count. After 100 million none of the 256 reacts to the first 100,000 digits.

## What we got wrong

Before the runs we wrote down what we expected. That makes 20 predictions, and 14 of them were wrong, at least in part. We thought ten million digits of π would already do damage, that a burnt-out net would never quite come back, that a little counting would keep a net awake, and that the nets that practiced would trip over the first digit of a number. [All of them, with the results.](PROTOCOL.md)

## The net

The last 24 digits, one-hot, into 256 ReLU neurons, into 10 outputs. 64,266 weights. It guesses every digit first and learns from it second, so its score only ever comes from digits it has not seen. Adam, learning rate 0.002, one step per 1,000 digits. These were the first settings we tried and we never tuned them.

A slower learning rate puts it off. With 0.0003 nothing was lost after 100 million digits of π: 97.1% in the second million of the easy number, the same as a new net at that rate. After 300 million it was 84.1%, after a billion 19.4% (medians of eight nets).

Why it goes quiet: nothing about the next digit of π can be learned by a net this size. A neuron that speaks up makes the guess more confident and no better, so training turns it down. Once it stops firing it gets no more corrections, and it stays silent until an input very different from the ones it knows wakes it.

## Run it

```
python digits.py pi 102000000 pi.npy
python digits.py counting 100000000 counting.npy
python net.py pi.npy burnt-out.npz --n 100000000 --keep 1 3 10 30
python frozen.py burnt-out.npz pi.npy 100000000 2000000
python net.py counting.npy ours.npz --n 100000000 --start burnt-out.npz
python net.py counting.npy new.npz --n 10000000
python net.py counting.npy cured.npz --n 10000000 --start burnt-out.npz --reset 26
```

Only numpy is needed. 100 million digits take a few hours on one core. [`fast`](fast) has the same net in C. It gives the same guesses, digit for digit, and all the runs with twenty nets were made with it. The [workflows](.github/workflows) run them on GitHub, where public repositories get the machines for free.

- [results](results): the tables behind this page. `twenty-nets.csv` is made by `fast/table.py`, the others by `fast/after.py`, the charts by `fast/chart.py`
- [Raw files](https://github.com/ChannelMinusOne/burnout/releases/tag/raw) of all the runs on GitHub: how many of each 1,000 digits were right, and how often each neuron fired
- [Our net once more](https://github.com/ChannelMinusOne/burnout/actions/runs/51900622079), on one of GitHub's machines. The log has the 52, the 41 and every percentage in the first table. It takes a minute and a half there
- [data](data): the burnt-out net's weights and the first ten million digits of π, as the page reads them
- [PROTOCOL.md](PROTOCOL.md): what we expected before the runs, and how it came out
- `net.js` is the same net in JavaScript, `net.wat` the same loops in WebAssembly. On the first 200,000 digits of the easy number both got exactly as many right in every block of 1,000 as the numpy version. On π the rounding makes a difference: in 77 and 79 of 200 blocks the score was off, by at most 4 in 1,000.

## What this doesn't show

- That large models burn out like this. This is one layer of the simplest neurons there are, fed one thing for 100 million digits. We haven't tested anything bigger.
- That π is random. A small net couldn't predict it, and that's all.
- That the numbers carry over to other nets. They depend on the size, the learning rate and what the net gets to read. We tried one size and four rates.

## Before us

- The effect is called loss of plasticity. Dohare et al., [Loss of plasticity in deep continual learning](https://www.nature.com/articles/s41586-024-07711-7), Nature 2024, showed it in much larger networks and kept them learning by resetting a few little-used neurons all the time.
- Lyle et al., [Disentangling the causes of plasticity loss in neural networks](https://arxiv.org/abs/2402.18762), 2024, described how noisy targets push ReLU neurons into silence.
- Nakatsuka and Kubo, [How multilayer perceptrons lose plasticity](https://arxiv.org/abs/2611.40882), November 2026, followed single neurons as they sank under random labels, also with Adam.
- [Pi-Predictability-Lab](https://github.com/w0rsty/Pi-Predictability-Lab) by w0rsty fed π and the counting number to the same small net.

The digits of π are from [Google's 100 trillion digit run](https://pi.delivery/), computed with y-cruncher. The first ten million match our own calculation, and the count of each digit in the first 100 million matches [Fabrice Bellard's table](https://bellard.org/pi/pi2700e9/pidigits.html).

Channel −1 · [@ChannelMinusOne](https://x.com/ChannelMinusOne) · code under the MIT license
