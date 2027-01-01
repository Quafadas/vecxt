package vecxt

import scala.annotation.targetName

import vecxt.MatrixInstance.*
import vecxt.MatrixNDArrayBridge.*
import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.matrix.*
import vecxt.ndarray.*

/** Operations which `Matrix` shares with `NDArray`.
  *
  * Each one views the matrix as an `NDArray`, which copies nothing, and uses the operation defined there. That handles
  * every memory layout, and uses SIMD where there is any.
  *
  * A reduction over a number removes that axis, as on `NDArray` and in numpy. `Dimension.Rows` and `Dimension.Cols`
  * name what there is a result for.
  */
private[vecxt] object MatrixForwarding:

  /** The axis which a reduction over `dim` removes. */
  def reducedAxis(dim: DimensionExtender): Int = dim.asInt match
    case axis @ (0 | 1) => axis
    case other          => throw InvalidDimensionException(other)

  /** The result of reducing `m` over `dim`, as a column (for rows) or a row (for columns). */
  def reduced[A, B](m: Matrix[A], dim: DimensionExtender, result: NDArray[B]): Matrix[B] =
    if dim.asInt == 1 then Matrix.mkMatrix(result.data, Layout(m.rows, 1, 1, m.rows, 0, m.rows))
    else Matrix.mkMatrix(result.data, Layout(1, m.cols, 1, 1, 0, m.cols))

  inline def assign[A](m: Matrix[A], result: Matrix[A]): Unit =
    m.layout.foreach2D { (i, j) =>
      m.raw(m.layout.linearIndex(i, j)) = result.raw(result.layout.linearIndex(i, j))
    }
end MatrixForwarding

object DoubleMatrixElementwise:
  import MatrixForwarding.*

  // In place on a view: work out the result first, as the operands may overlap, then write it back.
  private def assignAll(m: Matrix[Double], result: Matrix[Double]): Unit = assign(m, result)

  extension (m: Matrix[Double])

    def abs: Matrix[Double] = NDArrayDoubleOps.abs(m.toNDArray).toMatrix

    def `abs!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`abs!`(a) else assignAll(m, m.abs)
      end if
    end `abs!`

    def expm1: Matrix[Double] = NDArrayDoubleMath.expm1(m.toNDArray).toMatrix

    def `expm1!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`expm1!`(a) else assignAll(m, m.expm1)
      end if
    end `expm1!`

    def log10: Matrix[Double] = NDArrayDoubleMath.log10(m.toNDArray).toMatrix

    def `log10!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`log10!`(a) else assignAll(m, m.log10)
      end if
    end `log10!`

    def log1p: Matrix[Double] = NDArrayDoubleMath.log1p(m.toNDArray).toMatrix

    def `log1p!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`log1p!`(a) else assignAll(m, m.log1p)
      end if
    end `log1p!`

    def cbrt: Matrix[Double] = NDArrayDoubleMath.cbrt(m.toNDArray).toMatrix

    def `cbrt!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`cbrt!`(a) else assignAll(m, m.cbrt)
      end if
    end `cbrt!`

    def asin: Matrix[Double] = NDArrayDoubleMath.asin(m.toNDArray).toMatrix

    def `asin!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`asin!`(a) else assignAll(m, m.asin)
      end if
    end `asin!`

    def acos: Matrix[Double] = NDArrayDoubleMath.acos(m.toNDArray).toMatrix

    def `acos!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`acos!`(a) else assignAll(m, m.acos)
      end if
    end `acos!`

    def atan: Matrix[Double] = NDArrayDoubleMath.atan(m.toNDArray).toMatrix

    def `atan!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`atan!`(a) else assignAll(m, m.atan)
      end if
    end `atan!`

    def sinh: Matrix[Double] = NDArrayDoubleMath.sinh(m.toNDArray).toMatrix

    def `sinh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`sinh!`(a) else assignAll(m, m.sinh)
      end if
    end `sinh!`

    def cosh: Matrix[Double] = NDArrayDoubleMath.cosh(m.toNDArray).toMatrix

    def `cosh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`cosh!`(a) else assignAll(m, m.cosh)
      end if
    end `cosh!`

    def tanh: Matrix[Double] = NDArrayDoubleOps.tanh(m.toNDArray).toMatrix

    def `tanh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`tanh!`(a) else assignAll(m, m.tanh)
      end if
    end `tanh!`

    def sigmoid: Matrix[Double] = NDArrayDoubleOps.sigmoid(m.toNDArray).toMatrix

    def `sigmoid!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`sigmoid!`(a) else assignAll(m, m.sigmoid)
      end if
    end `sigmoid!`

    /** Limits every element to the range `floor` to `ceil`. */
    def clamp(floor: Double, ceil: Double): Matrix[Double] = NDArrayDoubleMath.clamp(m.toNDArray)(floor, ceil).toMatrix

    def `clamp!`(floor: Double, ceil: Double): Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`clamp!`(a)(floor, ceil) else assignAll(m, m.clamp(floor, ceil))
      end if
    end `clamp!`

    /** The smaller of each pair of elements, or NaN if either is NaN. */
    def minimum(other: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, other)
      NDArrayDoubleMath.minimum(m.toNDArray)(other.toNDArray).toMatrix
    end minimum

    /** Elementwise divide, as `/:/`. */
    def /(other: Matrix[Double]): Matrix[Double] = DoubleMatrix./:/(m)(other)

    /** Elementwise, in place. */
    def +=(other: Matrix[Double]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.+=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.+:+(m)(other))
      end if
    end +=

    /** Elementwise, in place. */
    def -=(other: Matrix[Double]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.-=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.-:-(m)(other))
      end if
    end -=

    /** Elementwise, in place. */
    def *=(other: Matrix[Double]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.*=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.hadamard(m)(other))
      end if
    end *=

    /** Elementwise, in place. */
    def /=(other: Matrix[Double]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then ArrayElementwise./=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix./:/(m)(other))
      end if
    end /=

    def =:=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.=:=(m.toNDArray)(other.toNDArray).toMatrix
    end =:=

    def =:=(value: Double): Matrix[Boolean] = NDArrayDoubleOps.=:=(m.toNDArray)(value).toMatrix

    def !:=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.!:=(m.toNDArray)(other.toNDArray).toMatrix
    end !:=

    def !:=(value: Double): Matrix[Boolean] = NDArrayDoubleOps.!:=(m.toNDArray)(value).toMatrix

    def <(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.<(m.toNDArray)(other.toNDArray).toMatrix
    end <

    def <=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.<=(m.toNDArray)(other.toNDArray).toMatrix
    end <=

    def >(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.>(m.toNDArray)(other.toNDArray).toMatrix
    end >

    def >=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.>=(m.toNDArray)(other.toNDArray).toMatrix
    end >=

    // ── Reductions ─────────────────────────────────────────────────────────

    /** Largest element, or NaN if any element is NaN. */
    def max: Double = NDArrayReductions.max(m.toNDArray)

    /** Smallest element, or NaN if any element is NaN. */
    def min: Double = NDArrayReductions.min(m.toNDArray)

    /** Product of all elements. */
    def product: Double = NDArrayReductions.product(m.toNDArray)

    /** Population variance of all elements. */
    def variance: Double = NDArrayReductions.variance(m.toNDArray)

    /** Population standard deviation of all elements. */
    def std: Double = NDArrayReductions.std(m.toNDArray)

    /** Index of the largest element, counting in column-major order. */
    def argmax: Int = NDArrayReductions.argmax(m.toNDArray)

    /** Index of the smallest element, counting in column-major order. */
    def argmin: Int = NDArrayReductions.argmin(m.toNDArray)

    /** Population variance of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    def variance(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.variance(m.toNDArray)(reducedAxis(dim)))

    /** Population standard deviation of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    def std(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.std(m.toNDArray)(reducedAxis(dim)))

    /** L2 norm of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    def norm(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.norm(m.toNDArray)(reducedAxis(dim)))

    /** Index of the largest element of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    def argmax(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayReductions.argmax(m.toNDArray)(reducedAxis(dim)))

    /** Index of the smallest element of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    def argmin(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayReductions.argmin(m.toNDArray)(reducedAxis(dim)))
  end extension
  // ── In-place ops on a selection ─────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `Matrix[Double]`, so `m(rows, cols) += x` is
  // ambiguous, and the compiler rewrites it to `m(rows, cols) = m(rows, cols) + x` (see `SelectedMatrix`). Without them
  // it could change a copy and leave `m` alone, silently. Every in-place operator needs one.

  extension (m: SelectedMatrix[Double])
    @targetName("selectedDoubleMatrixAddMatrix")
    inline def +=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixAddNumber")
    inline def +=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixSubtractMatrix")
    inline def -=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixSubtractNumber")
    inline def -=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyMatrix")
    inline def *=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyNumber")
    inline def *=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideMatrix")
    inline def /=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideNumber")
    inline def /=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixAddArray")
    inline def +=(other: Array[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMask")
    inline def *:*=(other: Matrix[Boolean]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMaskNowhere")
    inline def *:*=(other: SelectionCopy.Nowhere): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

  // `2.0 *= m` changes `m`, and here nothing is rewritten: these are compile errors.
  extension (d: Double)
    @targetName("numberAddSelectedDoubleMatrix")
    inline def +=(m: SelectedMatrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberSubtractSelectedDoubleMatrix")
    inline def -=(m: SelectedMatrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberMultiplySelectedDoubleMatrix")
    inline def *=(m: SelectedMatrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberDivideSelectedDoubleMatrix")
    inline def /=(m: SelectedMatrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

end DoubleMatrixElementwise

object FloatMatrixElementwise:
  import MatrixForwarding.*

  // In place on a view: work out the result first, as the operands may overlap, then write it back.
  private def assignAll(m: Matrix[Float], result: Matrix[Float]): Unit = assign(m, result)

  extension (m: Matrix[Float])

    @targetName("floatMatrixAbs")
    def abs: Matrix[Float] = NDArrayFloatOps.abs(m.toNDArray).toMatrix

    @targetName("floatMatrixAbsInPlace")
    def `abs!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`abs!`(a) else assignAll(m, m.abs)
      end if
    end `abs!`

    @targetName("floatMatrixExpm1")
    def expm1: Matrix[Float] = NDArrayFloatMath.expm1(m.toNDArray).toMatrix

    @targetName("floatMatrixExpm1InPlace")
    def `expm1!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`expm1!`(a) else assignAll(m, m.expm1)
      end if
    end `expm1!`

    @targetName("floatMatrixLog10")
    def log10: Matrix[Float] = NDArrayFloatMath.log10(m.toNDArray).toMatrix

    @targetName("floatMatrixLog10InPlace")
    def `log10!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`log10!`(a) else assignAll(m, m.log10)
      end if
    end `log10!`

    @targetName("floatMatrixLog1p")
    def log1p: Matrix[Float] = NDArrayFloatMath.log1p(m.toNDArray).toMatrix

    @targetName("floatMatrixLog1pInPlace")
    def `log1p!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`log1p!`(a) else assignAll(m, m.log1p)
      end if
    end `log1p!`

    @targetName("floatMatrixCbrt")
    def cbrt: Matrix[Float] = NDArrayFloatMath.cbrt(m.toNDArray).toMatrix

    @targetName("floatMatrixCbrtInPlace")
    def `cbrt!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`cbrt!`(a) else assignAll(m, m.cbrt)
      end if
    end `cbrt!`

    @targetName("floatMatrixAsin")
    def asin: Matrix[Float] = NDArrayFloatMath.asin(m.toNDArray).toMatrix

    @targetName("floatMatrixAsinInPlace")
    def `asin!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`asin!`(a) else assignAll(m, m.asin)
      end if
    end `asin!`

    @targetName("floatMatrixAcos")
    def acos: Matrix[Float] = NDArrayFloatMath.acos(m.toNDArray).toMatrix

    @targetName("floatMatrixAcosInPlace")
    def `acos!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`acos!`(a) else assignAll(m, m.acos)
      end if
    end `acos!`

    @targetName("floatMatrixAtan")
    def atan: Matrix[Float] = NDArrayFloatOps.atan(m.toNDArray).toMatrix

    @targetName("floatMatrixAtanInPlace")
    def `atan!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`atan!`(a) else assignAll(m, m.atan)
      end if
    end `atan!`

    @targetName("floatMatrixSinh")
    def sinh: Matrix[Float] = NDArrayFloatMath.sinh(m.toNDArray).toMatrix

    @targetName("floatMatrixSinhInPlace")
    def `sinh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`sinh!`(a) else assignAll(m, m.sinh)
      end if
    end `sinh!`

    @targetName("floatMatrixCosh")
    def cosh: Matrix[Float] = NDArrayFloatMath.cosh(m.toNDArray).toMatrix

    @targetName("floatMatrixCoshInPlace")
    def `cosh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`cosh!`(a) else assignAll(m, m.cosh)
      end if
    end `cosh!`

    @targetName("floatMatrixTanh")
    def tanh: Matrix[Float] = NDArrayFloatOps.tanh(m.toNDArray).toMatrix

    @targetName("floatMatrixTanhInPlace")
    def `tanh!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`tanh!`(a) else assignAll(m, m.tanh)
      end if
    end `tanh!`

    @targetName("floatMatrixSigmoid")
    def sigmoid: Matrix[Float] = NDArrayFloatOps.sigmoid(m.toNDArray).toMatrix

    @targetName("floatMatrixSigmoidInPlace")
    def `sigmoid!`: Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`sigmoid!`(a) else assignAll(m, m.sigmoid)
      end if
    end `sigmoid!`

    /** Limits every element to the range `floor` to `ceil`. */
    @targetName("floatMatrixClamp")
    def clamp(floor: Float, ceil: Float): Matrix[Float] = NDArrayFloatMath.clamp(m.toNDArray)(floor, ceil).toMatrix

    @targetName("floatMatrixClampInPlace")
    def `clamp!`(floor: Float, ceil: Float): Unit =
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`clamp!`(a)(floor, ceil) else assignAll(m, m.clamp(floor, ceil))
      end if
    end `clamp!`

    /** The smaller of each pair of elements, or NaN if either is NaN. */
    @targetName("floatMatrixMinimum")
    def minimum(other: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, other)
      NDArrayFloatMath.minimum(m.toNDArray)(other.toNDArray).toMatrix
    end minimum

    /** Elementwise divide, as `/:/`. */
    @targetName("floatMatrixDivMatrix")
    def /(other: Matrix[Float]): Matrix[Float] = FloatMatrix./:/(m)(other)

    /** Elementwise, in place. */
    @targetName("floatMatrixAddAssignMatrix")
    def +=(other: Matrix[Float]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.+=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.+:+(m)(other))
      end if
    end +=

    /** Elementwise, in place. */
    @targetName("floatMatrixSubtractAssignMatrix")
    def -=(other: Matrix[Float]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.-=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.-:-(m)(other))
      end if
    end -=

    /** Elementwise, in place. */
    @targetName("floatMatrixMultiplyAssignMatrix")
    def *=(other: Matrix[Float]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.*=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.hadamard(m)(other))
      end if
    end *=

    /** Elementwise, in place. */
    @targetName("floatMatrixDivideAssignMatrix")
    def /=(other: Matrix[Float]): Unit =
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays./=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix./:/(m)(other))
      end if
    end /=

    @targetName("floatMatrixEqualMatrix")
    def =:=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.=:=(m.toNDArray)(other.toNDArray).toMatrix
    end =:=

    @targetName("floatMatrixEqualScalar")
    def =:=(value: Float): Matrix[Boolean] = NDArrayFloatOps.=:=(m.toNDArray)(value).toMatrix

    @targetName("floatMatrixNotEqualMatrix")
    def !:=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.!:=(m.toNDArray)(other.toNDArray).toMatrix
    end !:=

    @targetName("floatMatrixNotEqualScalar")
    def !:=(value: Float): Matrix[Boolean] = NDArrayFloatOps.!:=(m.toNDArray)(value).toMatrix

    @targetName("floatMatrixLessMatrix")
    def <(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.<(m.toNDArray)(other.toNDArray).toMatrix
    end <

    @targetName("floatMatrixLessOrEqualMatrix")
    def <=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.<=(m.toNDArray)(other.toNDArray).toMatrix
    end <=

    @targetName("floatMatrixGreaterMatrix")
    def >(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.>(m.toNDArray)(other.toNDArray).toMatrix
    end >

    @targetName("floatMatrixGreaterOrEqualMatrix")
    def >=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.>=(m.toNDArray)(other.toNDArray).toMatrix
    end >=

    // ── Reductions ─────────────────────────────────────────────────────────

    /** Largest element, or NaN if any element is NaN. */
    @targetName("floatMatrixMaxAll")
    def max: Float = NDArrayFloatReductions.max(m.toNDArray)

    /** Smallest element, or NaN if any element is NaN. */
    @targetName("floatMatrixMinAll")
    def min: Float = NDArrayFloatReductions.min(m.toNDArray)

    /** Product of all elements. */
    @targetName("floatMatrixProductAll")
    def product: Float = NDArrayFloatReductions.product(m.toNDArray)

    /** Population variance of all elements. */
    @targetName("floatMatrixVarianceAll")
    def variance: Float = NDArrayFloatReductions.variance(m.toNDArray)

    /** Population standard deviation of all elements. */
    @targetName("floatMatrixStdAll")
    def std: Float = NDArrayFloatReductions.std(m.toNDArray)

    /** Index of the largest element, counting in column-major order. */
    @targetName("floatMatrixArgmaxAll")
    def argmax: Int = NDArrayFloatReductions.argmax(m.toNDArray)

    /** Index of the smallest element, counting in column-major order. */
    @targetName("floatMatrixArgminAll")
    def argmin: Int = NDArrayFloatReductions.argmin(m.toNDArray)

    /** Mean of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixMeanDim")
    def mean(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.mean(m.toNDArray)(reducedAxis(dim)))

    /** Population variance of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixVarianceDim")
    def variance(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.variance(m.toNDArray)(reducedAxis(dim)))

    /** Population standard deviation of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixStdDim")
    def std(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.std(m.toNDArray)(reducedAxis(dim)))

    /** L2 norm of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixNormDim")
    def norm(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.norm(m.toNDArray)(reducedAxis(dim)))

    /** Index of the largest element of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixArgmaxDim")
    def argmax(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayFloatReductions.argmax(m.toNDArray)(reducedAxis(dim)))

    /** Index of the smallest element of each row (`Dimension.Rows`) or column (`Dimension.Cols`). */
    @targetName("floatMatrixArgminDim")
    def argmin(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayFloatReductions.argmin(m.toNDArray)(reducedAxis(dim)))
  end extension
  // ── In-place ops on a selection ─────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `Matrix[Float]`, so `m(rows, cols) += x` is
  // ambiguous, and the compiler rewrites it to `m(rows, cols) = m(rows, cols) + x` (see `SelectedMatrix`). Without them
  // it could change a copy and leave `m` alone, silently. Every in-place operator needs one.

  extension (m: SelectedMatrix[Float])
    @targetName("selectedFloatMatrixAddMatrix")
    inline def +=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixAddNumber")
    inline def +=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractMatrix")
    inline def -=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractNumber")
    inline def -=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyMatrix")
    inline def *=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyNumber")
    inline def *=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixDivideMatrix")
    inline def /=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixDivideNumber")
    inline def /=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixAddArray")
    inline def +=(other: Array[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractArray")
    inline def -=(other: Array[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMask")
    inline def *:*=(other: Matrix[Boolean]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMaskNowhere")
    inline def *:*=(other: SelectionCopy.Nowhere): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

  // `2.0 *= m` changes `m`, and here nothing is rewritten: these are compile errors.
  extension (d: Float)
    @targetName("numberAddSelectedFloatMatrix")
    inline def +=(m: SelectedMatrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberSubtractSelectedFloatMatrix")
    inline def -=(m: SelectedMatrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberMultiplySelectedFloatMatrix")
    inline def *=(m: SelectedMatrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("numberDivideSelectedFloatMatrix")
    inline def /=(m: SelectedMatrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

end FloatMatrixElementwise
