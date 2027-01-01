package vecxt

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
    * // The two calls give the same direction, but the norms of the second are too large to multiply.
    * cosineSimilarity(Array(1e200, 0.0), Array(1e200, 0.0)).isNaN // => true
    * }}}
    *
    * Caveats:
    *   - The result is NaN if either vector is all zeros, or if any element is NaN.
    *   - Rounding can take the result just outside the range from -1 to 1. Clamp it before passing it to `math.acos`.
    *   - The dot product and the product of the norms can overflow or underflow, for elements around 1e154 and above or
    *     1e-162 and below. The result is then wrong, and usually NaN. Scale such vectors first.
    *   - For empty arrays the result is NaN on the JVM and JS. On Native it currently throws
    *     `ArrayIndexOutOfBoundsException`.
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
    v1.dot(v2) / (v1.norm * v2.norm)
  end apply

end cosineSimilarity
