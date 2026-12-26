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

## How much π does it take?

We stopped the same net earlier and gave a copy of it the easy number.

| digits of π before | neurons that react at all to the first 100,000 easy digits | right in the 2nd million |
|---|---:|---:|
| none | 256 of 256 | 99.9% |
| 1 million | 256 | 99.96% |
| 3 million | 256 | 99.96% |
| 10 million | 163 | 99.93% |
| 30 million | 32 | 99.8% |
| 100 million | 0 | 18.2% |

So going quiet is not the end. After 30 million digits of π no neuron fires on 99.6% of the easy digits, but 32 of them can still be reached, and that is enough to learn to count. After 100 million none of the 256 reacts to the first 100,000.

We had expected a slow decline, 40 to 95% after ten million digits and under 40% after thirty. [Both were wrong.](PROTOCOL.md) Two more nets with other starting weights got 99.9% after ten million as well.

<!-- twenty nets -->

## The net

The last 24 digits, one-hot, into 256 ReLU neurons, into 10 outputs. 64,266 weights. It guesses every digit first and learns from it second, so its score only ever comes from digits it has not seen. Adam, learning rate 0.002, one step per 1,000 digits. These were the first settings we tried and we never tuned them.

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

Only numpy is needed. 100 million digits take a few hours on one core. [`fast`](fast) has the same net in C. It gives the same guesses, digit for digit, and the longest runs were made with it.

- [results](results): share guessed right and neurons firing per digit, for every run
- [data](data): the burnt-out net's weights and the first ten million digits of π, as the page reads them
- [PROTOCOL.md](PROTOCOL.md): what we expected before the last runs
- `net.js` is the same net in JavaScript, `net.wat` the same loops in WebAssembly. On the first 200,000 digits of the easy number both got exactly as many right in every block of 1,000 as the numpy version. On π the rounding makes a difference: in 77 and 79 of 200 blocks the score was off, by at most 4 in 1,000.

## What this doesn't show

- That large models burn out like this. This is one layer of the simplest neurons there are, fed one thing for 100 million digits. We haven't tested anything bigger.
- That π is random. A small net couldn't predict it, and that's all.
- That it always goes this far. The 100 million digits were done once. Two more nets with other starting weights read ten million: one had no neuron firing on 94% of inputs by then, the other on 92%.

## Before us

- The effect is called loss of plasticity. Dohare et al., [Loss of plasticity in deep continual learning](https://www.nature.com/articles/s41586-024-07711-7), Nature 2024, showed it in much larger networks and kept them learning by resetting a few little-used neurons all the time.
- Lyle et al., [Disentangling the causes of plasticity loss in neural networks](https://arxiv.org/abs/2402.18762), 2024, described how noisy targets push ReLU neurons into silence.
- Nakatsuka and Kubo, [How multilayer perceptrons lose plasticity](https://arxiv.org/abs/2611.40882), November 2026, followed single neurons as they sank under random labels, also with Adam.
- [Pi-Predictability-Lab](https://github.com/w0rsty/Pi-Predictability-Lab) by w0rsty fed π and the counting number to the same small net.

The digits of π are from [Google's 100 trillion digit run](https://pi.delivery/), computed with y-cruncher. The first ten million match our own calculation, and the count of each digit in the first 100 million matches [Fabrice Bellard's table](https://bellard.org/pi/pi2700e9/pidigits.html).

Channel −1 · [@ChannelMinusOne](https://x.com/ChannelMinusOne) · code under the MIT license
