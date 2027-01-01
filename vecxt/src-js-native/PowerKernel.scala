package vecxt

/** `Array ** power` for JS and Native. Exponents 0 to 3 are far cheaper by multiplication than through `Math.pow`.
  *
  * 0.5 is not `sqrt`: they differ at -∞ and at -0.0.
  */
private[vecxt] object PowerKernel:

  /** Writes `src(i) ** power` to `out(i)`. `out` may be `src`, and must not be shorter.
    *
    * A power of 0 gives 1 for every element, NaN included, and fills all of `out`, even beyond the length of `src`.
    */
  def apply(src: Array[Double], power: Double, out: Array[Double]): Unit =
    if power == 2.0 then map(src, out)(x => x * x)
    else if power == 3.0 then map(src, out)(x => x * x * x)
    else if power == 1.0 then map(src, out)(x => x)
    else if power == 0.0 then java.util.Arrays.fill(out, 1.0) // NaN too, as in `Math.pow`
    else map(src, out)(x => Math.pow(x, power))
  end apply

  /** The same for `Float`. Powers other than 0 to 3 are computed in `Double` and rounded once. */
  def apply(src: Array[Float], power: Float, out: Array[Float]): Unit =
    if power == 2.0f then mapF(src, out)(x => x * x)
    else if power == 3.0f then mapF(src, out)(x => x * x * x)
    else if power == 1.0f then mapF(src, out)(x => x)
    else if power == 0.0f then java.util.Arrays.fill(out, 1.0f)
    else mapF(src, out)(x => Math.pow(x.toDouble, power.toDouble).toFloat)
  end apply

  /** Writes `f(src(i))` to `out(i)`. `inline`, so that each power gets a loop without a function call. */
  private inline def map(src: Array[Double], out: Array[Double])(inline f: Double => Double): Unit =
    var i = 0
    while i < src.length do
      val x = src(i)
      out(i) = f(x)
      i += 1
    end while
  end map

  /** [[map]] for `Float`. */
  private inline def mapF(src: Array[Float], out: Array[Float])(inline f: Float => Float): Unit =
    var i = 0
    while i < src.length do
      val x = src(i)
      out(i) = f(x)
      i += 1
    end while
  end mapF

end PowerKernel
