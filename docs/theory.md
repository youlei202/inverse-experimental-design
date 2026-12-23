# From required power to stored labels

A conventional power calculation starts with what the instrument records and asks how many observations the test needs. Here the run lengths and power targets are given. The design variable is what the instrument records about *each* observation.

## What does one label buy?

Plan $j$ compares a background law $P_0$ with a signal law $P_j$ over $n_j$ independent readings. Assume a finite alphabet and positive background mass on every reading. The recorder knows the list of plans. It maps each reading to one label with the same stochastic matrix $T$, using fresh private randomness each time. The plan is selected independently of the data after recording. Its test may use all labels and may itself randomize.

At false alarm limit $\alpha_j$, let $\beta_j^F$ be the greatest detection probability with raw readings and $\beta_j(T)$ the greatest with the labels. If each plan permits absolute loss $\varepsilon_j$, the minimum alphabet is

$$
M^\star = \min_T \left\{ |\mathcal{Z}_T| \;\middle|\;
\beta_j^F-\beta_j(T)\leq\varepsilon_j\ \text{for all }j \right\}.
$$

A fixed-width recorder needs $\lceil\log_2 M^\star\rceil$ bits per reading. Average code length can be much smaller when the extra labels are rare.

## Why the middle reading matters

In [Fig. 1](../experiments/01_shared_readout/), low, middle and high have background probabilities $(0.80,0.16,0.04)$ and signal probabilities $(0.10,0.40,0.50)$. An individual flag can isolate high, or it can combine middle with high. A common flag has to choose one rule before the run length is known.

Let $r$ be the probability of flagging a middle reading, with high always flagged and low never flagged. The flag probabilities are $x=0.04+0.16r$ under background and $y=0.50+0.40r$ under signal. At size 0.04 the optimal powers on the bit are

$$
\beta_1 = 0.04\, y/x,\qquad
\beta_2 = y^2 + (0.04-x^2)\frac{y(1-y)}{x(1-x)}.
$$

The second expression includes randomized rejection on exactly one flag. The losses relative to 0.50 and 0.81 meet at $r\approx0.5043$. The [interval calculation](../experiments/01_shared_readout/verify.py) also checks the other segments of the one-reading ROC. After relabeling, any binary output can be simulated by further randomization of a point on the upper ROC boundary. Thus the bound covers randomized common bits.

## What signal rank controls

Stack the vectors $P_j-P_0$ as rows of a matrix. Its rank $d$ counts independent directions of change. Division by positive $P_0(x)$ leaves this rank unchanged. Every centered likelihood ratio is therefore determined by $d$ coordinates.

When each plan has an adequate dedicated bit, a likelihood-ratio threshold can supply it. These thresholds cut the coordinate space into regions. Within each region every threshold gives the same answer. Coupling the random choices at ties with a common uniform draw per reading gives the region bound from section S3,

$$
M^\star \leq \sum_{i=0}^{d}\binom{K}{i}.
$$

The bound alone does not determine the minimum. In [Fig. S1](../experiments/05_signal_rank/), two instruments of rank three have identical individual power curves but different joint patterns. One needs four labels and the other seven.

## What changes at positive loss

Fix $d\geq1$ and $a>0$. Take $K\geq d$ plans with $n_j\leq N$ and $\alpha_j\geq a$. Allow a common loss $0<\varepsilon<1-a$. For some fixed $0<\eta<\varepsilon$, require that each plan has a dedicated bit losing at most $\varepsilon-\eta$. Section S4 gives

$$
\sup M^\star=\Theta\!\left(1+\min\{K,\log N\}\right).
$$

The supremum covers finite instruments of potentially increasing alphabet size and eligible plan lists. The constants depend only on $d,a,\varepsilon,\eta$.

Two ways to organize the tail give the upper bound. Halving the remaining background mass reaches probabilities of order $1/N$ in order $\log N$ stages. Alternatively, the power margin permits each dedicated bit to use a single probability scale, so at most $K$ stages matter. In fixed dimension, only a bounded number of labels per stage is needed.

For the lower bound a single signal shape already suffices. In the mixture $(1-t)P_0+tQ$, pair longer runs with smaller $t$. A tail of background probability $a/n$ can then carry decisive evidence. If it is merged with much more common readings, background fluctuations hide the excess counts. Widely separated lengths can force distinct cuts. [Fig. 2](../experiments/02_growth_law/) computes finite bounds and [Fig. 3](../experiments/03_gpu_timing/) tests this mechanism at five physical operating points.

## Interpreting a numerical result

The [finite engine](../src/ied/) uses exact probabilities for categorical tests. A feasible construction is an upper bound on the number of labels. A lower bound must apply to the entire allowed readout class. A minimum is established only when they meet.

The empirical mode takes supplied frequencies as the laws. In the independent sampling mode, the calibration bounds assume fixed bins, independent and identically distributed draws within each class and known mixture weights. Validation keeps the mapping and test fixed. A recalibrated test answers a separate question about how much information the labels still contain.
