package vecxt

import vecxt.annotations.HotPath

/** Operations on two arrays of `Double` or `Float`, element by element, and the sigmoid. They are the same on every
  * platform.
  *
  * `import vecxt.all.*` brings them into scope, beside the operations that each platform implements for itself, such as
  * `+` and the comparisons with a number.
  *
  * {{{
  * val a = Array(1.0, 5.0, 3.0)
  * val b = Array(2.0, 4.0, 3.0)
  * a < b // => [true, false, false]
  * a.mask(a > b) // => [5.0]
  * a.maximum(b) // => [2.0, 5.0, 3.0]
  * }}}
  *
  * The two arrays must have the same length and element type: there is no broadcasting, and an `Array[Float]` is not
  * compared with an `Array[Double]`. Only `/=` and `sigmoid!` change an array; the others return a new one.
  *
  * Most of the loops are in [[ElementwiseRuns]], which uses SIMD on the JVM.
  */
object ArrayElementwise:

  extension (vec: Array[Double])

    /** Whether each pair of elements is equal, as a mask.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * val b = Array(1.0, 9.0, 3.0)
      * a =:= b // => [true, false, true]
      * (a =:= b).allTrue // => false
      * }}}
      *
      * The comparison is exact. NaN does not equal NaN, and 0.0 equals -0.0. `a == b` is different: it asks whether the
      * two are the same object.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def =:=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.equal(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end =:=

    /** Whether each pair of elements differs, as a mask. NaN differs from everything, including NaN.
      *
      * {{{
      * val a = Array(1.0, 2.0, Double.NaN)
      * a !:= a // => [false, false, true]
      * }}}
      *
      * Caveat: Scala treats an operator that ends in `=` as an assignment, with the lowest precedence of all. Use
      * parentheses when combining masks: `(a !:= b) && m`.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def !:=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.notEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end !:=

    /** Whether each element is greater than the matching element of `other`, as a mask. It is false where either is
      * NaN.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) > Array(3.0, 2.0, 1.0) // => [false, false, true]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def >(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >

    /** Whether each element is greater than or equal to the matching element of `other`, as a mask. It is false where
      * either is NaN.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) >= Array(3.0, 2.0, 1.0) // => [false, true, true]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def >=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >=

    /** Whether each element is less than the matching element of `other`, as a mask. It is false where either is NaN.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) < Array(3.0, 2.0, 1.0) // => [true, false, false]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def <(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <

    /** Whether each element is less than or equal to the matching element of `other`, as a mask. It is false where
      * either is NaN.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) <= Array(3.0, 2.0, 1.0) // => [true, true, false]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def <=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <=

    /** The larger of each pair of elements, or NaN if either is NaN.
      *
      * {{{
      * Array(1.0, 5.0, 3.0).maximum(Array(3.0, 2.0, Double.NaN)) // => [3.0, 5.0, NaN]
      * }}}
      *
      * This compares two arrays. `a.max` is the largest element of one, and `clampMin` compares each element with a
      * number.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @HotPath
    def maximum(other: Array[Double]): Array[Double] =
      dimCheck(vec, other)
      val out = new Array[Double](vec.length)
      var i = 0
      while i < out.length do
        out(i) = Math.max(vec(i), other(i))
        i += 1
      end while
      out
    end maximum

    /** The smaller of each pair of elements, or NaN if either is NaN.
      *
      * {{{
      * Array(1.0, 5.0, 3.0).minimum(Array(3.0, 2.0, Double.NaN)) // => [1.0, 2.0, NaN]
      * }}}
      *
      * This compares two arrays. `a.min` is the smallest element of one, and `clampMax` compares each element with a
      * number.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @HotPath
    def minimum(other: Array[Double]): Array[Double] =
      dimCheck(vec, other)
      val out = new Array[Double](vec.length)
      var i = 0
      while i < out.length do
        out(i) = Math.min(vec(i), other(i))
        i += 1
      end while
      out
    end minimum

    /** Divides this array by another, element by element, in place.
      *
      * {{{
      * val a = Array(3.0, 1.0, 3.0)
      * a /= Array(2.0, 0.0, 4.0)
      * a // => [1.5, Infinity, 0.75]
      * }}}
      *
      * `a / other` returns a new array instead. Dividing by zero follows IEEE, giving an infinity or NaN. The
      * `Array[Float]` version is in `floatarrays`.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def /=(other: Array[Double]): Unit =
      dimCheck(vec, other)
      ElementwiseRuns.divide(vec, 0, 1, other, 0, 1, vec, 0, vec.length)
    end /=

    /** The logistic sigmoid of each element, `1 / (1 + exp(-x))`, which maps any number to between 0 and 1.
      *
      * {{{
      * Array(0.0, Double.PositiveInfinity, Double.NegativeInfinity).sigmoid // => [0.5, 1.0, 0.0]
      * }}}
      *
      * NaN stays NaN. Caveat: the result rounds to exactly 1 for elements above about 37, so `1 - a.sigmoid` loses all
      * its precision there. Use the sigmoid of `-a` instead, which is the same number.
      *
      * {{{
      * val a = Array(40.0)
      * 1.0 - a.sigmoid // => [0.0]
      * (-a).sigmoid.sum > 0 // => true
      * }}}
      */
    def sigmoid: Array[Double] = NDArrayDoubleOps.sigmoidFlat(vec)

    /** Replaces each element with its [[sigmoid]].
      *
      * {{{
      * val a = Array(0.0)
      * a.`sigmoid!`
      * a // => [0.5]
      * }}}
      *
      * It computes the result in a new array and copies it back, so it saves no memory while it runs.
      */
    def `sigmoid!`: Unit = System.arraycopy(NDArrayDoubleOps.sigmoidFlat(vec), 0, vec, 0, vec.length)
  end extension

  extension (vec: Array[Float])

    /** Whether each pair of elements is equal, as a mask.
      *
      * {{{
      * val a = Array[Float](1, 2, 3)
      * val b = Array[Float](1, 9, 3)
      * a =:= b // => [true, false, true]
      * (a =:= b).allTrue // => false
      * }}}
      *
      * The comparison is exact. NaN does not equal NaN, and 0.0 equals -0.0. `a == b` is different: it asks whether the
      * two are the same object.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def =:=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.equal(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end =:=

    /** Whether each pair of elements differs, as a mask. NaN differs from everything, including NaN.
      *
      * {{{
      * val a = Array[Float](1, 2, Float.NaN)
      * a !:= a // => [false, false, true]
      * }}}
      *
      * Caveat: Scala treats an operator that ends in `=` as an assignment, with the lowest precedence of all. Use
      * parentheses when combining masks: `(a !:= b) && m`.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def !:=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.notEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end !:=

    /** Whether each element is greater than the matching element of `other`, as a mask. It is false where either is
      * NaN.
      *
      * {{{
      * Array[Float](1, 2, 3) > Array[Float](3, 2, 1) // => [false, false, true]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def >(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >

    /** Whether each element is greater than or equal to the matching element of `other`, as a mask. It is false where
      * either is NaN.
      *
      * {{{
      * Array[Float](1, 2, 3) >= Array[Float](3, 2, 1) // => [false, true, true]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def >=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >=

    /** Whether each element is less than the matching element of `other`, as a mask. It is false where either is NaN.
      *
      * {{{
      * Array[Float](1, 2, 3) < Array[Float](3, 2, 1) // => [true, false, false]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def <(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <

    /** Whether each element is less than or equal to the matching element of `other`, as a mask. It is false where
      * either is NaN.
      *
      * {{{
      * Array[Float](1, 2, 3) <= Array[Float](3, 2, 1) // => [true, true, false]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def <=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <=

    /** The larger of each pair of elements, or NaN if either is NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).maximum(Array[Float](3, 2, Float.NaN)) // => [3.0, 5.0, NaN]
      * }}}
      *
      * This compares two arrays. `a.max` is the largest element of one, and `clampMin` compares each element with a
      * number.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @HotPath
    def maximum(other: Array[Float]): Array[Float] =
      dimCheck(vec, other)
      val out = new Array[Float](vec.length)
      var i = 0
      while i < out.length do
        out(i) = Math.max(vec(i), other(i))
        i += 1
      end while
      out
    end maximum

    /** The smaller of each pair of elements, or NaN if either is NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).minimum(Array[Float](3, 2, Float.NaN)) // => [1.0, 2.0, NaN]
      * }}}
      *
      * This compares two arrays. `a.min` is the smallest element of one, and `clampMax` compares each element with a
      * number.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @HotPath
    def minimum(other: Array[Float]): Array[Float] =
      dimCheck(vec, other)
      val out = new Array[Float](vec.length)
      var i = 0
      while i < out.length do
        out(i) = Math.min(vec(i), other(i))
        i += 1
      end while
      out
    end minimum

    /** The logistic sigmoid of each element, `1 / (1 + exp(-x))`, which maps any number to between 0 and 1.
      *
      * {{{
      * Array[Float](0, Float.PositiveInfinity, Float.NegativeInfinity).sigmoid // => [0.5, 1.0, 0.0]
      * }}}
      *
      * NaN stays NaN. Caveat: the result rounds to exactly 1 for elements above about 17, so `1 - a.sigmoid` loses all
      * its precision there. Use the sigmoid of `-a` instead, which is the same number.
      *
      * {{{
      * val a = Array[Float](20)
      * 1f - a.sigmoid // => [0.0]
      * (-a).sigmoid.sum > 0 // => true
      * }}}
      */
    def sigmoid: Array[Float] = NDArrayFloatOps.sigmoidFlat(vec)

    /** Replaces each element with its [[sigmoid]].
      *
      * {{{
      * val a = Array[Float](0)
      * a.`sigmoid!`
      * a // => [0.5]
      * }}}
      *
      * It computes the result in a new array and copies it back, so it saves no memory while it runs.
      */
    def `sigmoid!`: Unit = System.arraycopy(NDArrayFloatOps.sigmoidFlat(vec), 0, vec, 0, vec.length)
  end extension
end ArrayElementwise
