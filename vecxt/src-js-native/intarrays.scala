package vecxt

/** Arithmetic, comparisons and statistics for `Array[Int]`, as extension methods. Import `vecxt.all.*` to use them.
  *
  * An operator which changes an array in place has a name ending in `=`, such as `-=`. The others return a new array.
  *
  * Comparisons return an `Array[Boolean]` with one answer for each element, which can be combined with `&&`, `||` and
  * `not`, or passed to `mask`. On arrays, `==` compares references, so use `=:=` instead.
  *
  * Caveat: `Int` results wrap on overflow, without an error. That applies to the sums, differences and dot product
  * here, but not to the mean, variance and standard deviation, which are computed in `Double`.
  *
  * {{{
  * val a = Array(4, 7, 1, 9)
  * a.mask(a > 3 && a < 9) // => [4, 7]
  * }}}
  */
object intarrays:

  extension (vec: Array[Int])

    /** The difference between each element and the one before it. The first element is kept as it is.
      *
      * The result has the same length as the array, and its running total is the original array. Differences wrap on
      * overflow. An empty array gives an empty array.
      *
      * {{{
      * Array(3, 5, 4, 9).increments // => [3, 2, -1, 5]
      * }}}
      */
    def increments: Array[Int] =
      val n = vec.length
      val idx = Array.ofDim[Int](vec.length)

      var i = 1
      while i < n do
        idx(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      if n > 0 then idx(0) = vec(0)
      end if
      idx
    end increments

    /** Subtracts matching elements, into a new array. Differences wrap on overflow.
      *
      * {{{
      * Array(5, 7, 9) - Array(1, 2, 3) // => [4, 5, 6]
      * Array(5, 7, 9) - Array(1, 2) // throws VectorDimensionMismatch
      * }}}
      */
    def -(other: Array[Int]): Array[Int] =
      dimCheck(vec, other)
      val n = vec.length
      val res = new Array[Int](n)

      var i = 0
      while i < n do
        res(i) = vec(i) - other(i)
        i = i + 1
      end while
      res
    end -

    /** Adds matching elements, into a new array. Sums wrap on overflow.
      *
      * {{{
      * Array(1, 2, 3) + Array(10, 20, 30) // => [11, 22, 33]
      * Array(Int.MaxValue, 1) + Array(1, 1) // => [-2147483648, 2]
      * Array(1, 2, 3) + Array(10, 20) // throws VectorDimensionMismatch
      * }}}
      */
    def +(other: Array[Int]): Array[Int] =
      dimCheck(vec, other)

      val n = vec.length
      val res = new Array[Int](n)

      var i = 0
      while i < n do
        res(i) = vec(i) + other(i)
        i = i + 1
      end while
      res
    end +

    /** The dot product: the sum of the products of matching elements, as an `Int`.
      *
      * Caveat: products and sums too large for an `Int` wrap, without an error.
      *
      * {{{
      * Array(1, 2, 3).dot(Array(4, 5, 6)) // => 32
      * Array(65536, 1).dot(Array(65536, 7)) // => 7
      * Array(1, 2, 3).dot(Array(4, 5)) // throws VectorDimensionMismatch
      * }}}
      */
    def dot(other: Array[Int]): Int =
      dimCheck(vec, other)
      JsNativeReductions.dotI(vec, other)
    end dot

    /** Whether each pair of matching elements are equal.
      *
      * {{{
      * Array(1, 5, 9) =:= Array(4, 5, 6) // => [false, true, false]
      * Array(1, 5) =:= Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def =:=(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a == b)

    /** Whether each element differs from the matching element of `nums`.
      *
      * {{{
      * Array(1, 5, 9) !:= Array(4, 5, 6) // => [true, false, true]
      * Array(1, 5) !:= Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def !:=(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a != b)

    /** Whether each element is less than the matching element of `nums`.
      *
      * {{{
      * Array(1, 5, 9) < Array(4, 5, 6) // => [true, false, false]
      * Array(1, 5) < Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def <(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a < b)

    /** Whether each element is at most the matching element of `nums`.
      *
      * {{{
      * Array(1, 5, 9) <= Array(4, 5, 6) // => [true, true, false]
      * Array(1, 5) <= Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def <=(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a <= b)

    /** Whether each element is greater than the matching element of `nums`.
      *
      * {{{
      * Array(1, 5, 9) > Array(4, 5, 6) // => [false, false, true]
      * Array(1, 5) > Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def >(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a > b)

    /** Whether each element is at least the matching element of `nums`.
      *
      * {{{
      * Array(1, 5, 9) >= Array(4, 5, 6) // => [false, true, true]
      * Array(1, 5) >= Array(1, 5, 6) // throws VectorDimensionMismatch
      * }}}
      */
    def >=(nums: Array[Int]): Array[Boolean] =
      logicalIdxArr(nums, (a, b) => a >= b)

    /** Whether each element equals `num`.
      *
      * {{{
      * Array(1, 5, 9) =:= 5 // => [false, true, false]
      * }}}
      */
    def =:=(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a == b, num)

    /** Whether each element differs from `num`.
      *
      * {{{
      * Array(1, 5, 9) !:= 5 // => [true, false, true]
      * }}}
      */
    def !:=(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a != b, num)

    /** Whether each element is less than `num`.
      *
      * {{{
      * Array(1, 5, 9) < 5 // => [true, false, false]
      * }}}
      */
    def <(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a < b, num)

    /** Whether each element is at most `num`.
      *
      * {{{
      * Array(1, 5, 9) <= 5 // => [true, true, false]
      * }}}
      */
    def <=(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a <= b, num)

    /** Whether each element is greater than `num`.
      *
      * {{{
      * Array(1, 5, 9) > 5 // => [false, false, true]
      * }}}
      */
    def >(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a > b, num)

    /** Whether each element is at least `num`.
      *
      * {{{
      * Array(1, 5, 9) >= 5 // => [false, true, true]
      * }}}
      */
    def >=(num: Int): Array[Boolean] =
      logicalIdx((a, b) => a >= b, num)

    /** The same as `<` with an array. */
    def lt(num: Array[Int]): Array[Boolean] = <(num)

    /** The same as `<` with a number. */
    def lt(num: Int): Array[Boolean] = <(num)

    /** The same as `<=` with an array. */
    def lte(num: Array[Int]): Array[Boolean] = <=(num)

    /** The same as `<=` with a number. */
    def lte(num: Int): Array[Boolean] = <=(num)

    /** The same as `>` with an array. */
    def gt(num: Array[Int]): Array[Boolean] = >(num)

    /** The same as `>` with a number. */
    def gt(num: Int): Array[Boolean] = >(num)

    /** The same as `>=` with an array. */
    def gte(num: Array[Int]): Array[Boolean] = >=(num)

    /** The same as `>=` with a number. */
    def gte(num: Int): Array[Boolean] = >=(num)

    /** Whether `op(element, num)` is true, for each element. The loop behind the comparisons with a number.
      *
      * `op` is expanded into the loop, so there is no function call for each element. On the JVM, the method of this
      * name takes a `VectorOperators.Comparison` instead.
      *
      * Caveat: `num` is also expanded into the loop, so an expression is evaluated again for every element. Pass a
      * value.
      *
      * {{{
      * Array(1, 4, 6, 9).logicalIdx((a, b) => a % b == 0, 2) // => [false, true, true, false]
      * }}}
      */
    inline def logicalIdx(
        inline op: (Int, Int) => Boolean,
        inline num: Int
    ): Array[Boolean] =
      val n = vec.length
      val idx = new Array[Boolean](n)

      var i = 0
      while i < n do
        if op(vec(i), num) then idx(i) = true
        end if
        i = i + 1
      end while
      idx
    end logicalIdx

    /** Whether `op` is true of each pair of matching elements. The loop behind the comparisons with an array.
      *
      * `op` is expanded into the loop, so there is no function call for each element. Throws a
      * `VectorDimensionMismatch` if the lengths differ. This method does not exist on the JVM.
      *
      * {{{
      * Array(1, 5, 9).logicalIdxArr(Array(4, 5, 6), _ < _) // => [true, false, false]
      * }}}
      *
      * @param compare
      *   the second argument of `op`, for each element
      */
    inline def logicalIdxArr(
        compare: Array[Int],
        inline op: (Int, Int) => Boolean
    ): Array[Boolean] =
      dimCheck(vec, compare)
      val n = vec.length
      val idx = new Array[Boolean](n)

      var i = 0
      while i < n do
        if op(vec(i), compare(i)) then idx(i) = true
        end if
        i = i + 1
      end while
      idx
    end logicalIdxArr

    /** Repeats each position, counted from one, as many times as the count found there.
      *
      * A count of zero leaves its position out. Positions start at 1, so subtract 1 before using them as array indices.
      *
      * {{{
      * Array(2, 0, 3).countsToIdx // => [1, 1, 3, 3, 3]
      * Array(2, 0, 3).countsToIdx - 1 // => [0, 0, 2, 2, 2]
      * Array(2, -1).countsToIdx // throws IllegalArgumentException
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if a count is negative, or the counts add up to more than `Int.MaxValue`
      */
    def countsToIdx: Array[Int] =
      val out = new Array[Int](IntCounts.total(vec))
      var i = 0
      var j = 0
      while i < vec.length do
        val count = vec(i)
        val idx = i + 1
        var k = 0
        while k < count do
          out(j) = idx
          j += 1
          k += 1
        end while
        i += 1
      end while
      out
    end countsToIdx

    /** The sum of the elements, as an `Int`. Zero for an empty array.
      *
      * Caveat: a total too large for an `Int` wraps, without an error. [[mean]] adds up in `Double`, so it does not.
      *
      * There is no SIMD on JS or Native, so this is a plain loop. The name matches the JVM.
      *
      * {{{
      * Array(1, 2, 3).sumSIMD // => 6
      * Array(Int.MaxValue, 1).sumSIMD == Int.MinValue // => true
      * }}}
      */
    def sumSIMD: Int =
      var acc = 0
      var i = 0
      while i < vec.length do
        acc += vec(i)
        i += 1
      end while
      acc
    end sumSIMD

    /** The arithmetic mean, as a `Double`. NaN for an empty array.
      *
      * The sum is accumulated in `Double`, so it cannot overflow, and it is exact while it is below 2^53.
      *
      * {{{
      * Array(1, 2, 4, 7).mean // => 3.5
      * Array(Int.MaxValue, Int.MaxValue).mean == Int.MaxValue.toDouble // => true
      * }}}
      */
    def mean: Double = JsNativeReductions.sumI(vec) / vec.length

    /** The population variance: the mean squared deviation from the mean. NaN for an empty array.
      *
      * Pass `VarianceMode.Sample` to divide by `n - 1` instead of `n`.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).variance // => 4.0
      * }}}
      */
    def variance: Double = variance(VarianceMode.Population)

    /** The variance, with a choice of divisor.
      *
      * {{{
      * val a = Array(1, 3, 5)
      * a.variance(VarianceMode.Sample) // => 4.0
      * a.variance(VarianceMode.Population) == 8.0 / 3.0 // => true
      * Array(5).variance(VarianceMode.Sample).isNaN // => true
      * Array.empty[Int].variance(VarianceMode.Sample).isNaN // => true
      * }}}
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`, so it gives NaN for a single
      *   element
      */
    def variance(mode: VarianceMode): Double =
      vec.meanAndVariance(mode).variance
    end variance

    /** The mean and the population variance together, which is cheaper than asking for each in turn.
      *
      * {{{
      * val s = Array(2, 4, 4, 4, 5, 5, 7, 9).meanAndVariance
      * s.mean // => 5.0
      * s.variance // => 4.0
      * }}}
      */
    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    /** The mean and the variance together, with a choice of divisor for the variance.
      *
      * {{{
      * val s = Array(1, 3, 5).meanAndVariance(VarianceMode.Sample)
      * s.mean // => 3.0
      * s.variance // => 4.0
      * }}}
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`
      */
    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      JsNativeReductions.meanAndVarianceI(vec, mode)

    /** The population standard deviation: the square root of `variance`.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).std // => 2.0
      * }}}
      */
    def std: Double = std(VarianceMode.Population)

    /** The standard deviation, with a choice of divisor for the variance.
      *
      * {{{
      * Array(1, 3, 5).std(VarianceMode.Sample) // => 2.0
      * }}}
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`
      */
    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    /** The same as `std`, the population standard deviation.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).stdDev // => 2.0
      * }}}
      */
    def stdDev: Double = stdDev(VarianceMode.Population)

    /** The same as `std(mode)`.
      *
      * {{{
      * Array(1, 3, 5).stdDev(VarianceMode.Sample) // => 2.0
      * }}}
      */
    def stdDev(mode: VarianceMode): Double = std(mode)

    /** The smallest element.
      *
      * Caveat: an empty array gives `Int.MaxValue`, not an exception.
      *
      * {{{
      * Array(3, -1, 2).minSIMD // => -1
      * Array.empty[Int].minSIMD == Int.MaxValue // => true
      * }}}
      */
    def minSIMD: Int =
      var i = 0
      var acc = Int.MaxValue
      while i < vec.length do
        val v = vec(i)
        if v < acc then acc = v
        end if
        i += 1
      end while
      acc
    end minSIMD

    /** The largest element.
      *
      * Caveat: an empty array gives `Int.MinValue`, not an exception.
      *
      * {{{
      * Array(3, -1, 2).maxSIMD // => 3
      * Array.empty[Int].maxSIMD == Int.MinValue // => true
      * }}}
      */
    def maxSIMD: Int =
      var i = 0
      var acc = Int.MinValue
      while i < vec.length do
        val v = vec(i)
        if v > acc then acc = v
        end if
        i += 1
      end while
      acc
    end maxSIMD

    /** Subtracts `scalar` from every element, in place.
      *
      * {{{
      * val a = Array(5, 7, 9)
      * a -= 2
      * a // => [3, 5, 7]
      * }}}
      */
    def -=(scalar: Int): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - scalar
        i += 1
      end while
    end -=

    /** Divides every element by `scalar`, into a new `Array[Double]`.
      *
      * This is floating point division: it does not truncate, and dividing by zero gives an infinity or NaN, not an
      * exception.
      *
      * {{{
      * Array(3, 4) / 2.0 // => [1.5, 2.0]
      * Array(1, 0, -1) / 0.0 // => [Infinity, NaN, -Infinity]
      * }}}
      */
    def /(scalar: Double): Array[Double] =
      val result = new Array[Double](vec.length)
      var i = 0
      while i < vec.length do
        result(i) = vec(i) / scalar
        i += 1
      end while
      result
    end /

    /** Divides every element by `scalar`, into a new `Array[Float]`. Dividing by zero gives an infinity or NaN.
      *
      * Caveat: dividing by an `Int` chooses this overload, so it gives `Float` values, and does not truncate as `Int`
      * division would. Each element is first rounded to the nearest `Float`, so one beyond 2^24 may change. Divide by a
      * `Double` to avoid that.
      *
      * {{{
      * Array(3, 4) / 2f // => [1.5, 2.0]
      * Array(3, 4) / 2 // => [1.5, 2.0]
      * (Array(16777217) / 1f)(0).toInt // => 16777216
      * (Array(16777217) / 1.0)(0).toInt // => 16777217
      * }}}
      */
    def /(scalar: Float): Array[Float] =
      val result = new Array[Float](vec.length)
      var i = 0
      while i < vec.length do
        result(i) = vec(i) / scalar
        i += 1
      end while
      result
    end /

    /** Multiplies every element by `scalar`, into a new `Array[Float]`.
      *
      * Caveat: this is the only product of an `Array[Int]` and a number, so multiplying by an `Int` gives `Float`
      * values too, and there is no version for a `Double` variable. Each element is first rounded to the nearest
      * `Float`, so one beyond 2^24 may change.
      *
      * {{{
      * Array(1, 2, 3) * 1.5f // => [1.5, 3.0, 4.5]
      * val doubled: Array[Float] = Array(1, 2, 3) * 2 // => [2.0, 4.0, 6.0]
      * (Array(16777217) * 1f)(0).toInt // => 16777216
      * }}}
      */
    def *(scalar: Float): Array[Float] =
      val result = new Array[Float](vec.length)
      var i = 0
      while i < vec.length do
        result(i) = vec(i) * scalar
        i += 1
      end while
      result
    end *

    /** Subtracts `scalar` from every element, into a new array.
      *
      * There is no `+` for a number: subtract its negative instead.
      *
      * {{{
      * Array(5, 7, 9) - 2 // => [3, 5, 7]
      * }}}
      */
    def -(scalar: Int): Array[Int] =
      val out = vec.clone()
      out -= scalar
      out
    end -

    /** Subtracts matching elements of `vec2`, in place. `vec2` is not changed.
      *
      * {{{
      * val a = Array(5, 7, 9)
      * a -= Array(1, 2, 3)
      * a // => [4, 5, 6]
      * a -= Array(1, 2) // throws VectorDimensionMismatch
      * }}}
      */
    def -=(vec2: Array[Int]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - vec2(i)
        i += 1
      end while
    end -=

    /** Adds matching elements of `vec2`, in place. `vec2` is not changed.
      *
      * {{{
      * val a = Array(1, 2, 3)
      * a += Array(10, 20, 30)
      * a // => [11, 22, 33]
      * a += Array(10, 20) // throws VectorDimensionMismatch
      * }}}
      */
    def +=(vec2: Array[Int]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + vec2(i)
        i += 1
      end while
    end +=
  end extension

end intarrays
