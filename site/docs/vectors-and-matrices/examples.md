# Array Examples

Some basic examples with doubles.

```scala mdoc
import vecxt.all.{*, given}
val v1 = Array[Double](1, 2, 3)
val v2 = Array[Double](4, 5, 6)

v1.dot(v2)

v1.sumSIMD // .sum std is slow. We can't squat on `sum` so we need a new name

v1.mean

v1.variance

v1.productSIMD

v1.norm

v1.clampMin(1.5).printArr

v2.clampMax(1.5).printArr

v1.clamp(1.5, 2.5 ).printArr

v1.maxSIMD

v1.minSIMD

v1.corr(v2)

v1.spearmansRankCorrelation(v2)

cosineSimilarity(v1, v2)

v1.productExceptSelf.printArr

v1.increments.printArr

v1.logSumExp

v1.cumsum.printArr

(v1 + 1.0).printArr

(v1 + v2).printArr

(v1 - 1.0).printArr

(v1 - v2).printArr

(v1 * 2.0).printArr

(v1 * v2).printArr

(v1 / 2.0).printArr

(v1 / v2).printArr

(v1.exp).printArr
(v1.log).printArr

(v1 > 2).printArr
(v1 >= 2).printArr

(v1 < 2).printArr
(v1 <= 2).printArr

(v1.mask(v1 <= 2)).printArr

(v1.outer(v2)).printMat

v1.exp.printArr

v1.log.printArr

v1.sin.printArr

(-v1).printArr

// Many of the urnary ops also have in place version, which would prevent an extra allocation. They have a `!` in their name by convention, and return `Unit`
// Most trig operations are available but not listed here.

v1.`exp!`
v1.printArr

v1.`log!`
v1.printArr

v1.`sin!`
v1.printArr

v1.`cos!`
v1.printArr

v1.sin.printArr
v1.cos.printArr

```
And Ints. Note that the API here is more limited at the moment.

```scala mdoc:reset
import vecxt.all.{*, given}


val v1 = Array(1, 2, 3)
val v2 = Array(4, 5, 6)


v1.dot(v2)

(v1 + v2).printArr

(v1 - v2).printArr

(v1 > 2).printArr
(v1 >= 2).printArr

(v1 < 2).printArr
(v1 <= 2).printArr

(v1.mask(v1 <= 2)).printArr

```

## Risk Measures (TVaR/VaR)

The library includes methods for calculating Tail Value at Risk (TVaR) and Value at Risk (VaR), which are commonly used in reinsurance and risk management.

`VaR`, `tVar`, `tVarWithVaR`, `tVarWithVaRBatch` and `tVarIdx` use the **smallest** values as the tail. Those are the worst outcomes of a *profit*. For *losses*, where the largest values are the worst, negate the losses first, and negate the VaR or TVaR after.

```scala mdoc:reset
import vecxt.all.{*, given}

import vecxt.reinsurance.*

// The profit in 10 equally likely scenarios: negative is a loss
val profit = Array[Double](10.0, -25.0, 15.0, -50.0, 5.0, 30.0, 20.0, -8.0, 45.0, 12.0)

// Value at Risk (VaR) at the 80% confidence level
// The best of the worst 20% of scenarios: 80% of scenarios have a higher profit
profit.VaR(0.80)

// Tail Value at Risk (TVaR) at the 80% confidence level
// The average profit in the worst 20% of scenarios
profit.tVar(0.80)

// Calculate both TVaR and VaR together (more efficient)
val result = profit.tVarWithVaR(0.80)
result.cl // the size of the tail, 1 - 0.80
result.VaR
result.TVaR

// Calculate multiple confidence levels at once (most efficient for batch analysis)
val alphas = Array[Double](0.50, 0.80, 0.90)
val results = profit.tVarWithVaRBatch(alphas)
results.map(_.VaR).printArr
results.map(_.TVaR).printArr

// A boolean mask of the scenarios in the tail, here the worst 20%
val tailMask = profit.tVarIdx(0.80)
profit(tailMask).printArr
```

The same for losses:

```scala mdoc
val losses = Array[Double](10.0, 25.0, 15.0, 50.0, 5.0, 30.0, 20.0, 8.0, 45.0, 12.0)
val negated = -losses

// 80% of losses are below this value
-negated.VaR(0.80)

// The average of the worst 20% of losses
-negated.tVar(0.80)

// The worst 20% of losses
losses(negated.tVarIdx(0.80)).printArr
```

### Tail dependence

`qdep` measures how often extreme values occur together: the proportion of the tail, from 0 to 1, that two sets of results share. Unlike the methods above, it uses the **largest** values, so do not negate losses. Element `i` of both arrays must belong to the same scenario.

```scala mdoc
val losses1 = Array[Double](5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)
val losses2 = Array[Double](8.0, 12.0, 18.0, 52.0, 28.0, 32.0, 38.0, 42.0, 22.0, 48.0)

// The two largest are scenarios 8 and 9 in losses1, but 3 and 9 in losses2: one of two is shared
losses1.qdep(0.80, losses2)
```
