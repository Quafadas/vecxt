package vecxt

/** Which comparison to make, as an argument of `zeroWhere` and `zeroWhere!`.
  *
  * `LT` is less than, `LE` less than or equal, `GT` greater than, `GE` greater than or equal, `EQ` equal and `NE` not
  * equal. The element is on the left and the threshold on the right.
  *
  * {{{
  * val x = Array(1.0, 2.0, 3.0, 4.0)
  * x.zeroWhere(x, 3.0, ComparisonOp.LT) // => [0.0, 0.0, 3.0, 4.0]
  * x.zeroWhere(x, 3.0, ComparisonOp.LE) // => [0.0, 0.0, 0.0, 4.0]
  * x.zeroWhere(x, 3.0, ComparisonOp.NE) // => [0.0, 0.0, 3.0, 0.0]
  * }}}
  *
  * A NaN is different from every threshold, so `NE` is true for it, and the other comparisons are false.
  *
  * {{{
  * val x = Array(1.0, Double.NaN)
  * Array(5.0, 6.0).zeroWhere(x, 3.0, ComparisonOp.NE) // => [0.0, 0.0]
  * Array(5.0, 6.0).zeroWhere(x, 3.0, ComparisonOp.LE) // => [0.0, 6.0]
  * }}}
  *
  * Caveat: `zeroWhere` picks the comparison when it is compiled, so name a case directly in the call. A value that is
  * only known when the program runs does not compile.
  */
enum ComparisonOp:
  case LT, LE, GT, GE, EQ, NE
end ComparisonOp
