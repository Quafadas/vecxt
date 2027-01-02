package vecxt

import vecxt.annotations.HotPath
import vecxt.doublearrays.dot
import vecxt.doublearrays.norm

/** Compute the cosine similarity between two vectors: the cosine of the angle between them, from -1 (opposite) through
  * 0 (orthogonal) to 1 (the same direction). The lengths of the vectors do not matter.
  *
  * {{{
  * cosineSimilarity(Array(3.0, 4.0), Array(4.0, 3.0)) // => 0.96
  * cosineSimilarity(Array(3.0, 4.0), Array(-4.0, 3.0)) // => 0.0
  * cosineSimilarity(Array(3.0, 4.0), Array(-30.0, -40.0)) // => -1.0
  * }}}
  *
  * This is the similarity, not the distance, which is `1 - cosineSimilarity(a, b)`. It does not centre the vectors:
  * that would be the correlation.
  */
object cosineSimilarity:

  /** The dot product of `v1` and `v2`, divided by the product of their Euclidean norms.
    *
    * {{{
    * cosineSimilarity(Array(1.0, 0.0), Array(5.0, 0.0)) // => 1.0
    * cosineSimilarity(Array(0.0, 0.0), Array(1.0, 2.0)).isNaN // => true
    * cosineSimilarity(Array(1.0, 2.0), Array(1.0, 2.0, 3.0)) // throws VectorDimensionMismatch
    *
    * // Very large and very small vectors are rescaled, so they do not overflow or underflow.
    * cosineSimilarity(Array(1e200, 0.0), Array(1e200, 0.0)) // => 1.0
    * }}}
    *
    * Caveats:
    *   - The result is NaN if the vectors are empty, if either is all zeros, or if any element is NaN or infinite.
    *   - Rounding can take the result just outside the range from -1 to 1. Clamp it before passing it to `math.acos`.
    *
    * @param v1
    *   the first vector
    * @param v2
    *   the second vector
    * @throws vecxt.VectorDimensionMismatch
    *   if the vectors differ in length
    */
  def apply(v1: Array[Double], v2: Array[Double]): Double =
    dimCheck(v1, v2)
    val n1 = v1.norm
    val n2 = v2.norm
    if inSafeRange(n1) && inSafeRange(n2) then v1.dot(v2) / (n1 * n2)
    else
      // Not scaled by the norm, which can itself overflow or underflow on the JVM and JS.
      val s1 = scaledByMaxAbs(v1)
      val s2 = scaledByMaxAbs(v2)
      s1.dot(s2) / (s1.norm * s2.norm)
    end if
  end apply

  /** Whether a norm is far enough from the limits of a `Double` that neither its square, nor its product with another
    * such norm, overflows or loses precision to underflow. False for zero, NaN and infinity.
    */
  private def inSafeRange(norm: Double): Boolean = norm > 1e-140 && norm < 1e140

  /** A copy of `v`, divided by its largest absolute value. All NaN if `v` is all zeros. */
  @HotPath
  private def scaledByMaxAbs(v: Array[Double]): Array[Double] =
    var max = 0.0
    var i = 0
    while i < v.length do
      val a = Math.abs(v(i))
      if a > max then max = a
      end if
      i += 1
    end while

    val out = new Array[Double](v.length)
    i = 0
    while i < v.length do
      // Not multiplied by 1 / max, which is infinite for the smallest subnormals.
      out(i) = v(i) / max
      i += 1
    end while
    out
  end scaledByMaxAbs
end cosineSimilarity
