package vecxt

import vecxt.annotations.HotPath

/** Scalar max / min for `Array[Float]`, the kernels of `max` and `min` on JS and Native. The JVM has its own vector
  * kernels in `floatarrays`, and does not use these. Any NaN makes the result NaN, as `Math.max` does, and the start
  * value is ±Infinity.
  *
  * With one accumulator, clang and C2 both compile `if v > acc then acc = v` into a conditional select, so every
  * iteration waits on the last. Four independent accumulators measured ~4x faster on Native and the JVM.
  *
  * Nothing rounds, so splitting the chain cannot change the result, except which of +0.0 / -0.0 is returned when both
  * are the extreme value.
  */
private[vecxt] object FloatExtrema:

  /** The largest element, negative infinity if `vec` is empty, or NaN if any element is NaN. It returns as soon as it
    * reads a NaN.
    *
    * `!(v <= acc)` is true both for a better value and for NaN, so an ordinary element costs one comparison.
    */
  @HotPath
  def max(vec: Array[Float]): Float =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = Float.NegativeInfinity
    var a1 = Float.NegativeInfinity
    var a2 = Float.NegativeInfinity
    var a3 = Float.NegativeInfinity
    var i = 0
    while i < bound4 do
      val v0 = vec(i)
      val v1 = vec(i + 1)
      val v2 = vec(i + 2)
      val v3 = vec(i + 3)
      if !(v0 <= a0) then
        if v0 != v0 then return Float.NaN
        end if
        a0 = v0
      end if
      if !(v1 <= a1) then
        if v1 != v1 then return Float.NaN
        end if
        a1 = v1
      end if
      if !(v2 <= a2) then
        if v2 != v2 then return Float.NaN
        end if
        a2 = v2
      end if
      if !(v3 <= a3) then
        if v3 != v3 then return Float.NaN
        end if
        a3 = v3
      end if
      i += 4
    end while
    if a1 > a0 then a0 = a1
    end if
    if a3 > a2 then a2 = a3
    end if
    if a2 > a0 then a0 = a2
    end if
    while i < n do
      val v = vec(i)
      if !(v <= a0) then
        if v != v then return Float.NaN
        end if
        a0 = v
      end if
      i += 1
    end while
    a0
  end max

  /** The smallest element, positive infinity if `vec` is empty, or NaN if any element is NaN. It returns as soon as it
    * reads a NaN.
    *
    * `!(v >= acc)` is true both for a better value and for NaN, so an ordinary element costs one comparison.
    */
  @HotPath
  def min(vec: Array[Float]): Float =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = Float.PositiveInfinity
    var a1 = Float.PositiveInfinity
    var a2 = Float.PositiveInfinity
    var a3 = Float.PositiveInfinity
    var i = 0
    while i < bound4 do
      val v0 = vec(i)
      val v1 = vec(i + 1)
      val v2 = vec(i + 2)
      val v3 = vec(i + 3)
      if !(v0 >= a0) then
        if v0 != v0 then return Float.NaN
        end if
        a0 = v0
      end if
      if !(v1 >= a1) then
        if v1 != v1 then return Float.NaN
        end if
        a1 = v1
      end if
      if !(v2 >= a2) then
        if v2 != v2 then return Float.NaN
        end if
        a2 = v2
      end if
      if !(v3 >= a3) then
        if v3 != v3 then return Float.NaN
        end if
        a3 = v3
      end if
      i += 4
    end while
    if a1 < a0 then a0 = a1
    end if
    if a3 < a2 then a2 = a3
    end if
    if a2 < a0 then a0 = a2
    end if
    while i < n do
      val v = vec(i)
      if !(v >= a0) then
        if v != v then return Float.NaN
        end if
        a0 = v
      end if
      i += 1
    end while
    a0
  end min

end FloatExtrema
