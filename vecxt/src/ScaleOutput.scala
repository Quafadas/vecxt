package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

/** `out = beta * out` for the first `n` elements: all that is left of a BLAS-style product, `out = alpha * A * B + beta
  * * out`, if `alpha` is zero or an operand has no elements.
  *
  * The JVM and Native products call it instead of BLAS in those cases, because an empty matrix has no valid leading
  * dimension, and on Native no address either. And although BLAS should not read the operands if `alpha` is zero, not
  * every implementation keeps to that.
  *
  * As in BLAS, `beta == 0` overwrites `out` without reading it, so it may hold NaN. Nothing is allocated.
  */
private[vecxt] object ScaleOutput:

  @AllocFree
  @HotPath
  def apply(out: Array[Double], n: Int, beta: Double): Unit =
    var i = 0
    if beta == 0.0 then
      while i < n do
        out(i) = 0.0
        i += 1
      end while
    else if beta != 1.0 then
      while i < n do
        out(i) = beta * out(i)
        i += 1
      end while
    end if
  end apply

  /** `Float` twin of the `Double` version. */
  @AllocFree
  @HotPath
  def apply(out: Array[Float], n: Int, beta: Float): Unit =
    var i = 0
    if beta == 0.0f then
      while i < n do
        out(i) = 0.0f
        i += 1
      end while
    else if beta != 1.0f then
      while i < n do
        out(i) = beta * out(i)
        i += 1
      end while
    end if
  end apply
end ScaleOutput
