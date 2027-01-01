package vecxt

/** Elementwise operations on two arrays which are the same on every platform. The loops are in [[ElementwiseRuns]],
  * which uses SIMD on the JVM.
  */
object ArrayElementwise:

  extension (vec: Array[Double])

    def =:=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.equal(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end =:=

    def !:=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.notEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end !:=

    def >(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >

    def >=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >=

    def <(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <

    def <=(other: Array[Double]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <=

    /** The larger of each pair of elements, or NaN if either is NaN. */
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

    /** The smaller of each pair of elements, or NaN if either is NaN. */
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

    def /=(other: Array[Double]): Unit =
      dimCheck(vec, other)
      ElementwiseRuns.divide(vec, 0, 1, other, 0, 1, vec, 0, vec.length)
    end /=

    /** Element-wise sigmoid: `1 / (1 + exp(-x))`. */
    def sigmoid: Array[Double] = NDArrayDoubleOps.sigmoidFlat(vec)

    /** As `sigmoid`, overwriting this array. */
    def `sigmoid!`: Unit = System.arraycopy(NDArrayDoubleOps.sigmoidFlat(vec), 0, vec, 0, vec.length)
  end extension

  extension (vec: Array[Float])

    def =:=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.equal(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end =:=

    def !:=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.notEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end !:=

    def >(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >

    def >=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(vec, 0, 1, other, 0, 1, out, 0, vec.length)
      out
    end >=

    def <(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greater(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <

    def <=(other: Array[Float]): Array[Boolean] =
      dimCheck(vec, other)
      val out = new Array[Boolean](vec.length)
      ElementwiseRuns.greaterOrEqual(other, 0, 1, vec, 0, 1, out, 0, vec.length)
      out
    end <=

    /** The larger of each pair of elements, or NaN if either is NaN. */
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

    /** The smaller of each pair of elements, or NaN if either is NaN. */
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

    /** Element-wise sigmoid: `1 / (1 + exp(-x))`. */
    def sigmoid: Array[Float] = NDArrayFloatOps.sigmoidFlat(vec)

    /** As `sigmoid`, overwriting this array. */
    def `sigmoid!`: Unit = System.arraycopy(NDArrayFloatOps.sigmoidFlat(vec), 0, vec, 0, vec.length)
  end extension
end ArrayElementwise
