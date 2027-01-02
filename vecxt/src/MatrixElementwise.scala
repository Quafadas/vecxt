package vecxt

import scala.annotation.targetName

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

  /** Copies `result` into the elements of `m`, which must have the same shape. They must not share storage. */
  inline def assign[A](m: Matrix[A], result: Matrix[A]): Unit =
    m.layout.foreach2D { (i, j) =>
      m.raw(m.layout.linearIndex(i, j)) = result.raw(result.layout.linearIndex(i, j))
    }
end MatrixForwarding

/** Operations on `Matrix[Double]` that `NDArray[Double]` has too: element-wise functions, comparisons and reductions.
  * They exist on every platform, and are available from `vecxt.all`. [[DoubleMatrix]] has the arithmetic and the other
  * functions.
  *
  *   - Every operation accepts a view: transposed, offset or stepped. A result is a new matrix, which shares no memory
  *     with the operands.
  *   - One that ends in `!`, or is an assignment such as `+=`, changes the matrix in place. On a view it writes to the
  *     matrix that the view came from. The operands may overlap, so `m += m.T` is safe.
  *   - In place on a view that repeats elements (a stride of 0), an element is changed once, however often it is
  *     repeated.
  *   - Two matrices must have the same shape. Nothing is broadcast.
  *   - A reduction over `Dimension.Rows` gives one result per row, and over `Dimension.Cols` one per column. A plain
  *     number is instead the axis that is removed, as in NumPy: 0 gives one result per column.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
  * m += m.T
  * m // => [[2.0, 5.0], [5.0, 8.0]]
  * (m > m.T).any // => false
  * m.max(Dimension.Rows) // => [[5.0], [8.0]]
  * }}}
  */
object DoubleMatrixElementwise:
  export vecxt.DoubleMatrixElementwiseGuards.*

  import MatrixForwarding.*

  // In place on a view: work out the result first, as the operands may overlap, then write it back.
  private def assignAll(m: Matrix[Double], result: Matrix[Double]): Unit = assign(m, result)

  extension (m: Matrix[Double])

    /** The absolute value of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(-1.5, 2.0)).abs // => [[1.5, 2.0]]
      * }}}
      */
    def abs: Matrix[Double] = NDArrayDoubleOps.abs(m.toNDArray).toMatrix

    /** Replaces every element with its absolute value, in place. See [[abs]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-1.5, 2.0))
      * m.`abs!`
      * m // => [[1.5, 2.0]]
      * }}}
      */
    def `abs!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`abs!`(a) else assignAll(m, m.abs)
      end if
    end `abs!`

    /** `e^x - 1` for every element `x`, as a new matrix. It keeps its accuracy near 0, where `m.exp - 1.0` loses it.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, Double.NegativeInfinity)).expm1 // => [[0.0, -1.0]]
      * }}}
      */
    def expm1: Matrix[Double] = NDArrayDoubleMath.expm1(m.toNDArray).toMatrix

    /** Replaces every element `x` with `e^x - 1`, in place. See [[expm1]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, Double.NegativeInfinity))
      * m.`expm1!`
      * m // => [[0.0, -1.0]]
      * }}}
      */
    def `expm1!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`expm1!`(a) else assignAll(m, m.expm1)
      end if
    end `expm1!`

    /** The base 10 logarithm of every element, as a new matrix. A negative number gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(100.0, 0.0)).log10 // => [[2.0, -Infinity]]
      * }}}
      */
    def log10: Matrix[Double] = NDArrayDoubleMath.log10(m.toNDArray).toMatrix

    /** Replaces every element with its base 10 logarithm, in place. See [[log10]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(100.0, 0.0))
      * m.`log10!`
      * m // => [[2.0, -Infinity]]
      * }}}
      */
    def `log10!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`log10!`(a) else assignAll(m, m.log10)
      end if
    end `log10!`

    /** `log(1 + x)` for every element `x`, with the natural logarithm, as a new matrix. It keeps its accuracy near 0.
      * Below -1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, -1.0)).log1p // => [[0.0, -Infinity]]
      * }}}
      */
    def log1p: Matrix[Double] = NDArrayDoubleMath.log1p(m.toNDArray).toMatrix

    /** Replaces every element `x` with `log(1 + x)`, in place. See [[log1p]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, -1.0))
      * m.`log1p!`
      * m // => [[0.0, -Infinity]]
      * }}}
      */
    def `log1p!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`log1p!`(a) else assignAll(m, m.log1p)
      end if
    end `log1p!`

    /** The cube root of every element, as a new matrix. Unlike `m ** (1.0 / 3)`, it accepts negative numbers.
      *
      * {{{
      * Matrix.fromRows(Array(-8.0, 27.0)).cbrt // => [[-2.0, 3.0]]
      * }}}
      */
    def cbrt: Matrix[Double] = NDArrayDoubleMath.cbrt(m.toNDArray).toMatrix

    /** Replaces every element with its cube root, in place. See [[cbrt]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-8.0, 27.0))
      * m.`cbrt!`
      * m // => [[-2.0, 3.0]]
      * }}}
      */
    def `cbrt!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`cbrt!`(a) else assignAll(m, m.cbrt)
      end if
    end `cbrt!`

    /** The arc sine, in radians, of every element, as a new matrix. Outside -1 to 1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 2.0)).asin // => [[0.0, NaN]]
      * }}}
      */
    def asin: Matrix[Double] = NDArrayDoubleMath.asin(m.toNDArray).toMatrix

    /** Replaces every element with its arc sine, in radians, in place. See [[asin]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 2.0))
      * m.`asin!`
      * m // => [[0.0, NaN]]
      * }}}
      */
    def `asin!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`asin!`(a) else assignAll(m, m.asin)
      end if
    end `asin!`

    /** The arc cosine, in radians, of every element, as a new matrix. Outside -1 to 1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(1.0, 2.0)).acos // => [[0.0, NaN]]
      * }}}
      */
    def acos: Matrix[Double] = NDArrayDoubleMath.acos(m.toNDArray).toMatrix

    /** Replaces every element with its arc cosine, in radians, in place. See [[acos]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0))
      * m.`acos!`
      * m // => [[0.0, NaN]]
      * }}}
      */
    def `acos!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`acos!`(a) else assignAll(m, m.acos)
      end if
    end `acos!`

    /** The arc tangent, in radians, of every element, as a new matrix. The result is between `-Pi / 2` and `Pi / 2`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(0.0, 1.0)).atan
      * a(0, 0) // => 0.0
      * math.abs(a(0, 1) - math.Pi / 4) < 1e-6 // => true
      * }}}
      */
    def atan: Matrix[Double] = NDArrayDoubleMath.atan(m.toNDArray).toMatrix

    /** Replaces every element with its arc tangent, in radians, in place. See [[atan]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 1.0))
      * m.`atan!`
      * math.abs(m(0, 1) - math.Pi / 4) < 1e-6 // => true
      * }}}
      */
    def `atan!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`atan!`(a) else assignAll(m, m.atan)
      end if
    end `atan!`

    /** The hyperbolic sine of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 1000.0)).sinh // => [[0.0, Infinity]]
      * }}}
      */
    def sinh: Matrix[Double] = NDArrayDoubleMath.sinh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic sine, in place. See [[sinh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 1000.0))
      * m.`sinh!`
      * m // => [[0.0, Infinity]]
      * }}}
      */
    def `sinh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`sinh!`(a) else assignAll(m, m.sinh)
      end if
    end `sinh!`

    /** The hyperbolic cosine of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 1000.0)).cosh // => [[1.0, Infinity]]
      * }}}
      */
    def cosh: Matrix[Double] = NDArrayDoubleMath.cosh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic cosine, in place. See [[cosh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 1000.0))
      * m.`cosh!`
      * m // => [[1.0, Infinity]]
      * }}}
      */
    def `cosh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`cosh!`(a) else assignAll(m, m.cosh)
      end if
    end `cosh!`

    /** The hyperbolic tangent of every element, as a new matrix. The result is between -1 and 1.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 1000.0)).tanh // => [[0.0, 1.0]]
      * }}}
      */
    def tanh: Matrix[Double] = NDArrayDoubleOps.tanh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic tangent, in place. See [[tanh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 1000.0))
      * m.`tanh!`
      * m // => [[0.0, 1.0]]
      * }}}
      */
    def `tanh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`tanh!`(a) else assignAll(m, m.tanh)
      end if
    end `tanh!`

    /** The logistic function `1 / (1 + e^-x)` of every element, as a new matrix. The result is between 0 and 1.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 1000.0)).sigmoid // => [[0.5, 1.0]]
      * }}}
      */
    def sigmoid: Matrix[Double] = NDArrayDoubleOps.sigmoid(m.toNDArray).toMatrix

    /** Replaces every element with its logistic function `1 / (1 + e^-x)`, in place. See [[sigmoid]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, 1000.0))
      * m.`sigmoid!`
      * m // => [[0.5, 1.0]]
      * }}}
      */
    def `sigmoid!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`sigmoid!`(a) else assignAll(m, m.sigmoid)
      end if
    end `sigmoid!`

    /** Limits every element to the range `floor` to `ceil`, as a new matrix. NaN stays NaN.
      *
      * Caveat: It does not check that `ceil` is at least `floor`. If they are the wrong way round, the result differs
      * between platforms.
      *
      * {{{
      * Matrix.fromRows(Array(-2.0, 0.5, 7.0)).clamp(0.0, 1.0) // => [[0.0, 0.5, 1.0]]
      * }}}
      */
    def clamp(floor: Double, ceil: Double): Matrix[Double] = NDArrayDoubleMath.clamp(m.toNDArray)(floor, ceil).toMatrix

    /** Limits every element to the range `floor` to `ceil`, in place. See [[clamp]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-2.0, 0.5, 7.0))
      * m.`clamp!`(0.0, 1.0)
      * m // => [[0.0, 0.5, 1.0]]
      * }}}
      */
    def `clamp!`(floor: Double, ceil: Double): Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayDoubleMath.`clamp!`(a)(floor, ceil) else assignAll(m, m.clamp(floor, ceil))
      end if
    end `clamp!`

    /** The smaller of the two elements at each position, as a new matrix. If either is NaN, so is the result. For the
      * larger one, use `maximum`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a.minimum(b) // => [[1.0, 5.0], [1.0, 4.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def minimum(other: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, other)
      NDArrayDoubleMath.minimum(m.toNDArray)(other.toNDArray).toMatrix
    end minimum

    /** Element-wise quotient, as a new matrix. The same as `/:/`. This is not the matrix inverse.
      *
      * Dividing by zero gives an infinity, or NaN for zero by zero. Caveat: it currently throws [[InvalidMatrix]] if
      * the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a / b // => [[0.5, 1.0], [3.0, 0.5]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def /(other: Matrix[Double]): Matrix[Double] = DoubleMatrix./:/(m)(other)

    /** Adds `other` to this matrix, element by element, in place. Caveat: on Native, this currently throws
      * `ArrayIndexOutOfBoundsException` if the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a += b
      * a // => [[3.0, 10.0], [4.0, 12.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def +=(other: Matrix[Double]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.+=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.+:+(m)(other))
      end if
    end +=

    /** Subtracts `other` from this matrix, element by element, in place. Caveat: on Native, this currently throws
      * `ArrayIndexOutOfBoundsException` if the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a -= b
      * a // => [[-1.0, 0.0], [2.0, -4.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def -=(other: Matrix[Double]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.-=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.-:-(m)(other))
      end if
    end -=

    /** Multiplies this matrix by `other`, element by element, in place. This is not the matrix product: for that, use
      * `matmulInPlace!`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a *= b
      * a // => [[2.0, 25.0], [3.0, 32.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def *=(other: Matrix[Double]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.doublearrays.*=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix.hadamard(m)(other))
      end if
    end *=

    /** Divides this matrix by `other`, element by element, in place.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a /= b
      * a // => [[0.5, 1.0], [3.0, 0.5]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def /=(other: Matrix[Double]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then ArrayElementwise./=(m.raw)(other.raw)
      else assignAll(m, DoubleMatrix./:/(m)(other))
      end if
    end /=

    /** True where the elements of the two matrices are equal, as a new matrix. NaN equals nothing, and `-0.0` equals
      * `0.0`.
      *
      * `=:=` compares elements. `==` compares two matrices by reference, and gives one `Boolean`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a =:= b // => [[false, true], [false, false]]
      * a == a.deepCopy // => false
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def =:=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.=:=(m.toNDArray)(other.toNDArray).toMatrix
    end =:=

    /** True where the element equals `value`, as a new matrix. NaN equals nothing, so test for it with `m !:= m`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0), Array(Double.NaN, 1.0))
      * m =:= 1.0 // => [[true, false], [false, true]]
      * m !:= m // => [[false, false], [true, false]]
      * }}}
      */
    def =:=(value: Double): Matrix[Boolean] = NDArrayDoubleOps.=:=(m.toNDArray)(value).toMatrix

    /** True where the elements of the two matrices differ, as a new matrix. NaN differs from everything, itself
      * included.
      *
      * Caveat: Scala treats `!:=` as an assignment operator, which binds last of all. Put it in brackets to combine it
      * with `&&` or `||`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a !:= b // => [[true, false], [true, true]]
      * (a !:= b) && (a > 3.0) // => [[false, false], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def !:=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.!:=(m.toNDArray)(other.toNDArray).toMatrix
    end !:=

    /** True where the element differs from `value`, as a new matrix. NaN differs from everything.
      *
      * Caveat: Scala treats `!:=` as an assignment operator, which binds last of all. Put it in brackets to combine it
      * with `&&` or `||`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0), Array(Double.NaN, 1.0))
      * m !:= 1.0 // => [[false, true], [true, false]]
      * (m !:= 1.0) && (m =:= m) // => [[false, true], [false, false]]
      * }}}
      */
    def !:=(value: Double): Matrix[Boolean] = NDArrayDoubleOps.!:=(m.toNDArray)(value).toMatrix

    /** True where the element of this matrix is less than the one of `other`, as a new matrix. False if either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a < b // => [[true, false], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def <(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.<(m.toNDArray)(other.toNDArray).toMatrix
    end <

    /** True where the element of this matrix is less than or equal to the one of `other`, as a new matrix. False if
      * either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a <= b // => [[true, true], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def <=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.<=(m.toNDArray)(other.toNDArray).toMatrix
    end <=

    /** True where the element of this matrix is greater than the one of `other`, as a new matrix. False if either is
      * NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a > b // => [[false, false], [true, false]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def >(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.>(m.toNDArray)(other.toNDArray).toMatrix
    end >

    /** True where the element of this matrix is greater than or equal to the one of `other`, as a new matrix. False if
      * either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(2.0, 5.0), Array(1.0, 8.0))
      * a >= b // => [[false, true], [true, false]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def >=(other: Matrix[Double]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayDoubleOps.>=(m.toNDArray)(other.toNDArray).toMatrix
    end >=

    // ── Reductions ─────────────────────────────────────────────────────────

    /** The largest element, or NaN if any element is NaN. `-Infinity` if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.max // => 8.0
      * }}}
      */
    def max: Double = NDArrayReductions.max(m.toNDArray)

    /** The smallest element, or NaN if any element is NaN. `Infinity` if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.min // => 0.0
      * }}}
      */
    def min: Double = NDArrayReductions.min(m.toNDArray)

    /** The product of all elements. 1 if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m(::, 0 to 0).product // => 18.0
      * }}}
      */
    def product: Double = NDArrayReductions.product(m.toNDArray)

    /** The population variance of all elements: the mean squared distance from the mean, divided by `n` and not
      * `n - 1`. NaN if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 5.0), Array(1.0, 5.0))
      * m.variance // => 4.0
      * }}}
      */
    def variance: Double = NDArrayReductions.variance(m.toNDArray)

    /** The population standard deviation of all elements: the square root of [[variance]]. NaN if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 5.0), Array(1.0, 5.0))
      * m.std // => 2.0
      * }}}
      */
    def std: Double = NDArrayReductions.std(m.toNDArray)

    /** The position of the largest element, counting down the columns, whatever the layout. Element `k` is at row
      * `k % m.rows` and column `k / m.rows`.
      *
      * On a tie it is the first. If there is a NaN, it is the position of the first NaN. For a matrix with no elements
      * it is -1.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * val k = m.argmax // => 5
      * (k % m.rows, k / m.rows) // => (1, 2)
      * m.T.argmax // => 5
      * }}}
      */
    def argmax: Int = NDArrayReductions.argmax(m.toNDArray)

    /** The position of the smallest element, counting down the columns, whatever the layout. Element `k` is at row
      * `k % m.rows` and column `k / m.rows`.
      *
      * On a tie it is the first. If there is a NaN, it is the position of the first NaN. For a matrix with no elements
      * it is -1.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.argmin // => 3
      * m.T.argmin // => 2
      * }}}
      */
    def argmin: Int = NDArrayReductions.argmin(m.toNDArray)

    /** The population variance of each row or of each column, which divides by `n` and not `n - 1`. NaN for an empty
      * one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 3.0))
      * m.variance(Dimension.Rows) // => [[4.0], [0.0]]
      * m.variance(Dimension.Cols) // => [[1.0, 1.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def variance(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.variance(m.toNDArray)(reducedAxis(dim)))

    /** The population standard deviation of each row or of each column. NaN for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 3.0))
      * m.std(Dimension.Rows) // => [[2.0], [0.0]]
      * m.std(Dimension.Cols) // => [[1.0, 1.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def std(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.std(m.toNDArray)(reducedAxis(dim)))

    /** The Euclidean (L2) norm of each row or of each column. 0 for an empty one. The squares can overflow, so with
      * elements above about 1e154 in size the result can be `Infinity`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.norm(Dimension.Rows) // => [[5.0], [10.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def norm(dim: DimensionExtender): Matrix[Double] =
      reduced(m, dim, NDArrayReductions.norm(m.toNDArray)(reducedAxis(dim)))

    /** The position of the largest element in each row or in each column.
      *
      * For a row, it is the column number, and for a column the row number. On a tie it is the first. If there is a
      * NaN, it is the position of the first NaN. An empty row or column gives 0, which is not a valid position.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.argmax(Dimension.Rows) // => [[1], [2]]
      * m.argmax(Dimension.Cols) // => [[1, 0, 1]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def argmax(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayReductions.argmax(m.toNDArray)(reducedAxis(dim)))

    /** The position of the smallest element in each row or in each column.
      *
      * For a row, it is the column number, and for a column the row number. On a tie it is the first. If there is a
      * NaN, it is the position of the first NaN. An empty row or column gives 0, which is not a valid position.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0, 4.0, 0.0), Array(6.0, 0.0, 8.0))
      * m.argmin(Dimension.Rows) // => [[2], [1]]
      * m.argmin(Dimension.Cols) // => [[0, 1, 0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def argmin(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayReductions.argmin(m.toNDArray)(reducedAxis(dim)))
  end extension
end DoubleMatrixElementwise

/** Operations on `Matrix[Float]` that `NDArray[Float]` has too: element-wise functions, comparisons and reductions.
  * They exist on every platform, and are available from `vecxt.all`. [[FloatMatrix]] has the arithmetic and the other
  * functions.
  *
  *   - Every operation accepts a view: transposed, offset or stepped. A result is a new matrix, which shares no memory
  *     with the operands.
  *   - One that ends in `!`, or is an assignment such as `+=`, changes the matrix in place. On a view it writes to the
  *     matrix that the view came from. The operands may overlap, so `m += m.T` is safe.
  *   - In place on a view that repeats elements (a stride of 0), an element is changed once, however often it is
  *     repeated.
  *   - Two matrices must have the same shape. Nothing is broadcast.
  *   - A reduction over `Dimension.Rows` gives one result per row, and over `Dimension.Cols` one per column. A plain
  *     number is instead the axis that is removed, as in NumPy: 0 gives one result per column.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
  * m += m.T
  * m // => [[2.0, 5.0], [5.0, 8.0]]
  * (m > m.T).any // => false
  * m.max(Dimension.Rows) // => [[5.0], [8.0]]
  * }}}
  */
object FloatMatrixElementwise:
  export vecxt.FloatMatrixElementwiseGuards.*

  import MatrixForwarding.*

  // In place on a view: work out the result first, as the operands may overlap, then write it back.
  private def assignAll(m: Matrix[Float], result: Matrix[Float]): Unit = assign(m, result)

  extension (m: Matrix[Float])

    /** The absolute value of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(-1.5f, 2.0f)).abs // => [[1.5, 2.0]]
      * }}}
      */
    @targetName("floatMatrixAbs")
    def abs: Matrix[Float] = NDArrayFloatOps.abs(m.toNDArray).toMatrix

    /** Replaces every element with its absolute value, in place. See [[abs]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-1.5f, 2.0f))
      * m.`abs!`
      * m // => [[1.5, 2.0]]
      * }}}
      */
    @targetName("floatMatrixAbsInPlace")
    def `abs!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`abs!`(a) else assignAll(m, m.abs)
      end if
    end `abs!`

    /** `e^x - 1` for every element `x`, as a new matrix. It keeps its accuracy near 0, where `m.exp - 1.0f` loses it.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, Float.NegativeInfinity)).expm1 // => [[0.0, -1.0]]
      * }}}
      */
    @targetName("floatMatrixExpm1")
    def expm1: Matrix[Float] = NDArrayFloatMath.expm1(m.toNDArray).toMatrix

    /** Replaces every element `x` with `e^x - 1`, in place. See [[expm1]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, Float.NegativeInfinity))
      * m.`expm1!`
      * m // => [[0.0, -1.0]]
      * }}}
      */
    @targetName("floatMatrixExpm1InPlace")
    def `expm1!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`expm1!`(a) else assignAll(m, m.expm1)
      end if
    end `expm1!`

    /** The base 10 logarithm of every element, as a new matrix. A negative number gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(100.0f, 0.0f)).log10 // => [[2.0, -Infinity]]
      * }}}
      */
    @targetName("floatMatrixLog10")
    def log10: Matrix[Float] = NDArrayFloatMath.log10(m.toNDArray).toMatrix

    /** Replaces every element with its base 10 logarithm, in place. See [[log10]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(100.0f, 0.0f))
      * m.`log10!`
      * m // => [[2.0, -Infinity]]
      * }}}
      */
    @targetName("floatMatrixLog10InPlace")
    def `log10!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`log10!`(a) else assignAll(m, m.log10)
      end if
    end `log10!`

    /** `log(1 + x)` for every element `x`, with the natural logarithm, as a new matrix. It keeps its accuracy near 0.
      * Below -1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, -1.0f)).log1p // => [[0.0, -Infinity]]
      * }}}
      */
    @targetName("floatMatrixLog1p")
    def log1p: Matrix[Float] = NDArrayFloatMath.log1p(m.toNDArray).toMatrix

    /** Replaces every element `x` with `log(1 + x)`, in place. See [[log1p]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, -1.0f))
      * m.`log1p!`
      * m // => [[0.0, -Infinity]]
      * }}}
      */
    @targetName("floatMatrixLog1pInPlace")
    def `log1p!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`log1p!`(a) else assignAll(m, m.log1p)
      end if
    end `log1p!`

    /** The cube root of every element, as a new matrix. Unlike `m ** (1.0f / 3)`, it accepts negative numbers.
      *
      * {{{
      * Matrix.fromRows(Array(-8.0f, 27.0f)).cbrt // => [[-2.0, 3.0]]
      * }}}
      */
    @targetName("floatMatrixCbrt")
    def cbrt: Matrix[Float] = NDArrayFloatMath.cbrt(m.toNDArray).toMatrix

    /** Replaces every element with its cube root, in place. See [[cbrt]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-8.0f, 27.0f))
      * m.`cbrt!`
      * m // => [[-2.0, 3.0]]
      * }}}
      */
    @targetName("floatMatrixCbrtInPlace")
    def `cbrt!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`cbrt!`(a) else assignAll(m, m.cbrt)
      end if
    end `cbrt!`

    /** The arc sine, in radians, of every element, as a new matrix. Outside -1 to 1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, 2.0f)).asin // => [[0.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixAsin")
    def asin: Matrix[Float] = NDArrayFloatMath.asin(m.toNDArray).toMatrix

    /** Replaces every element with its arc sine, in radians, in place. See [[asin]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 2.0f))
      * m.`asin!`
      * m // => [[0.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixAsinInPlace")
    def `asin!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`asin!`(a) else assignAll(m, m.asin)
      end if
    end `asin!`

    /** The arc cosine, in radians, of every element, as a new matrix. Outside -1 to 1 it gives NaN.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 2.0f)).acos // => [[0.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixAcos")
    def acos: Matrix[Float] = NDArrayFloatMath.acos(m.toNDArray).toMatrix

    /** Replaces every element with its arc cosine, in radians, in place. See [[acos]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f))
      * m.`acos!`
      * m // => [[0.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixAcosInPlace")
    def `acos!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`acos!`(a) else assignAll(m, m.acos)
      end if
    end `acos!`

    /** The arc tangent, in radians, of every element, as a new matrix. The result is between `-Pi / 2` and `Pi / 2`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(0.0f, 1.0f)).atan
      * a(0, 0) // => 0.0
      * math.abs(a(0, 1) - math.Pi / 4) < 1e-6 // => true
      * }}}
      */
    @targetName("floatMatrixAtan")
    def atan: Matrix[Float] = NDArrayFloatOps.atan(m.toNDArray).toMatrix

    /** Replaces every element with its arc tangent, in radians, in place. See [[atan]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 1.0f))
      * m.`atan!`
      * math.abs(m(0, 1) - math.Pi / 4) < 1e-6 // => true
      * }}}
      */
    @targetName("floatMatrixAtanInPlace")
    def `atan!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`atan!`(a) else assignAll(m, m.atan)
      end if
    end `atan!`

    /** The hyperbolic sine of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, 1000.0f)).sinh // => [[0.0, Infinity]]
      * }}}
      */
    @targetName("floatMatrixSinh")
    def sinh: Matrix[Float] = NDArrayFloatMath.sinh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic sine, in place. See [[sinh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 1000.0f))
      * m.`sinh!`
      * m // => [[0.0, Infinity]]
      * }}}
      */
    @targetName("floatMatrixSinhInPlace")
    def `sinh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`sinh!`(a) else assignAll(m, m.sinh)
      end if
    end `sinh!`

    /** The hyperbolic cosine of every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, 1000.0f)).cosh // => [[1.0, Infinity]]
      * }}}
      */
    @targetName("floatMatrixCosh")
    def cosh: Matrix[Float] = NDArrayFloatMath.cosh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic cosine, in place. See [[cosh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 1000.0f))
      * m.`cosh!`
      * m // => [[1.0, Infinity]]
      * }}}
      */
    @targetName("floatMatrixCoshInPlace")
    def `cosh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`cosh!`(a) else assignAll(m, m.cosh)
      end if
    end `cosh!`

    /** The hyperbolic tangent of every element, as a new matrix. The result is between -1 and 1.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, 1000.0f)).tanh // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixTanh")
    def tanh: Matrix[Float] = NDArrayFloatOps.tanh(m.toNDArray).toMatrix

    /** Replaces every element with its hyperbolic tangent, in place. See [[tanh]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 1000.0f))
      * m.`tanh!`
      * m // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixTanhInPlace")
    def `tanh!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`tanh!`(a) else assignAll(m, m.tanh)
      end if
    end `tanh!`

    /** The logistic function `1 / (1 + e^-x)` of every element, as a new matrix. The result is between 0 and 1.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, 1000.0f)).sigmoid // => [[0.5, 1.0]]
      * }}}
      */
    @targetName("floatMatrixSigmoid")
    def sigmoid: Matrix[Float] = NDArrayFloatOps.sigmoid(m.toNDArray).toMatrix

    /** Replaces every element with its logistic function `1 / (1 + e^-x)`, in place. See [[sigmoid]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, 1000.0f))
      * m.`sigmoid!`
      * m // => [[0.5, 1.0]]
      * }}}
      */
    @targetName("floatMatrixSigmoidInPlace")
    def `sigmoid!`: Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`sigmoid!`(a) else assignAll(m, m.sigmoid)
      end if
    end `sigmoid!`

    /** Limits every element to the range `floor` to `ceil`, as a new matrix. NaN stays NaN.
      *
      * Caveat: It does not check that `ceil` is at least `floor`. If they are the wrong way round, the result differs
      * between platforms.
      *
      * {{{
      * Matrix.fromRows(Array(-2.0f, 0.5f, 7.0f)).clamp(0.0f, 1.0f) // => [[0.0, 0.5, 1.0]]
      * }}}
      */
    @targetName("floatMatrixClamp")
    def clamp(floor: Float, ceil: Float): Matrix[Float] = NDArrayFloatMath.clamp(m.toNDArray)(floor, ceil).toMatrix

    /** Limits every element to the range `floor` to `ceil`, in place. See [[clamp]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(-2.0f, 0.5f, 7.0f))
      * m.`clamp!`(0.0f, 1.0f)
      * m // => [[0.0, 0.5, 1.0]]
      * }}}
      */
    @targetName("floatMatrixClampInPlace")
    def `clamp!`(floor: Float, ceil: Float): Unit =
      inPlaceMatCheck(m)
      val a = m.toNDArray
      if a.isContiguous then NDArrayFloatMath.`clamp!`(a)(floor, ceil) else assignAll(m, m.clamp(floor, ceil))
      end if
    end `clamp!`

    /** The smaller of the two elements at each position, as a new matrix. If either is NaN, so is the result. For the
      * larger one, use `maximum`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a.minimum(b) // => [[1.0, 5.0], [1.0, 4.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixMinimum")
    def minimum(other: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, other)
      NDArrayFloatMath.minimum(m.toNDArray)(other.toNDArray).toMatrix
    end minimum

    /** Element-wise quotient, as a new matrix. The same as `/:/`. This is not the matrix inverse.
      *
      * Dividing by zero gives an infinity, or NaN for zero by zero. Caveat: it currently throws [[InvalidMatrix]] if
      * the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a / b // => [[0.5, 1.0], [3.0, 0.5]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixDivMatrix")
    def /(other: Matrix[Float]): Matrix[Float] = FloatMatrix./:/(m)(other)

    /** Adds `other` to this matrix, element by element, in place. Caveat: on Native, this currently throws
      * `ArrayIndexOutOfBoundsException` if the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a += b
      * a // => [[3.0, 10.0], [4.0, 12.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixAddAssignMatrix")
    def +=(other: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.+=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.+:+(m)(other))
      end if
    end +=

    /** Subtracts `other` from this matrix, element by element, in place. Caveat: on Native, this currently throws
      * `ArrayIndexOutOfBoundsException` if the matrices have no elements.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a -= b
      * a // => [[-1.0, 0.0], [2.0, -4.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixSubtractAssignMatrix")
    def -=(other: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.-=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.-:-(m)(other))
      end if
    end -=

    /** Multiplies this matrix by `other`, element by element, in place. This is not the matrix product: for that, use
      * `matmulInPlace!`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a *= b
      * a // => [[2.0, 25.0], [3.0, 32.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixMultiplyAssignMatrix")
    def *=(other: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays.*=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix.hadamard(m)(other))
      end if
    end *=

    /** Divides this matrix by `other`, element by element, in place.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a /= b
      * a // => [[0.5, 1.0], [3.0, 0.5]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixDivideAssignMatrix")
    def /=(other: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then vecxt.floatarrays./=(m.raw)(other.raw)
      else assignAll(m, FloatMatrix./:/(m)(other))
      end if
    end /=

    /** True where the elements of the two matrices are equal, as a new matrix. NaN equals nothing, and `-0.0` equals
      * `0.0`.
      *
      * `=:=` compares elements. `==` compares two matrices by reference, and gives one `Boolean`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a =:= b // => [[false, true], [false, false]]
      * a == a.deepCopy // => false
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixEqualMatrix")
    def =:=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.=:=(m.toNDArray)(other.toNDArray).toMatrix
    end =:=

    /** True where the element equals `value`, as a new matrix. NaN equals nothing, so test for it with `m !:= m`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(Float.NaN, 1.0f))
      * m =:= 1.0f // => [[true, false], [false, true]]
      * m !:= m // => [[false, false], [true, false]]
      * }}}
      */
    @targetName("floatMatrixEqualScalar")
    def =:=(value: Float): Matrix[Boolean] = NDArrayFloatOps.=:=(m.toNDArray)(value).toMatrix

    /** True where the elements of the two matrices differ, as a new matrix. NaN differs from everything, itself
      * included.
      *
      * Caveat: Scala treats `!:=` as an assignment operator, which binds last of all. Put it in brackets to combine it
      * with `&&` or `||`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a !:= b // => [[true, false], [true, true]]
      * (a !:= b) && (a > 3.0f) // => [[false, false], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixNotEqualMatrix")
    def !:=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.!:=(m.toNDArray)(other.toNDArray).toMatrix
    end !:=

    /** True where the element differs from `value`, as a new matrix. NaN differs from everything.
      *
      * Caveat: Scala treats `!:=` as an assignment operator, which binds last of all. Put it in brackets to combine it
      * with `&&` or `||`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(Float.NaN, 1.0f))
      * m !:= 1.0f // => [[false, true], [true, false]]
      * (m !:= 1.0f) && (m =:= m) // => [[false, true], [false, false]]
      * }}}
      */
    @targetName("floatMatrixNotEqualScalar")
    def !:=(value: Float): Matrix[Boolean] = NDArrayFloatOps.!:=(m.toNDArray)(value).toMatrix

    /** True where the element of this matrix is less than the one of `other`, as a new matrix. False if either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a < b // => [[true, false], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixLessMatrix")
    def <(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.<(m.toNDArray)(other.toNDArray).toMatrix
    end <

    /** True where the element of this matrix is less than or equal to the one of `other`, as a new matrix. False if
      * either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a <= b // => [[true, true], [false, true]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixLessOrEqualMatrix")
    def <=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.<=(m.toNDArray)(other.toNDArray).toMatrix
    end <=

    /** True where the element of this matrix is greater than the one of `other`, as a new matrix. False if either is
      * NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a > b // => [[false, false], [true, false]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixGreaterMatrix")
    def >(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.>(m.toNDArray)(other.toNDArray).toMatrix
    end >

    /** True where the element of this matrix is greater than or equal to the one of `other`, as a new matrix. False if
      * either is NaN.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(2.0f, 5.0f), Array(1.0f, 8.0f))
      * a >= b // => [[false, true], [true, false]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("floatMatrixGreaterOrEqualMatrix")
    def >=(other: Matrix[Float]): Matrix[Boolean] =
      sameDimMatCheck(m, other)
      NDArrayFloatOps.>=(m.toNDArray)(other.toNDArray).toMatrix
    end >=

    // ── Reductions ─────────────────────────────────────────────────────────

    /** The largest element, or NaN if any element is NaN. `-Infinity` if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.max // => 8.0
      * }}}
      */
    @targetName("floatMatrixMaxAll")
    def max: Float = NDArrayFloatReductions.max(m.toNDArray)

    /** The smallest element, or NaN if any element is NaN. `Infinity` if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.min // => 0.0
      * }}}
      */
    @targetName("floatMatrixMinAll")
    def min: Float = NDArrayFloatReductions.min(m.toNDArray)

    /** The product of all elements. 1 if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m(::, 0 to 0).product // => 18.0
      * }}}
      */
    @targetName("floatMatrixProductAll")
    def product: Float = NDArrayFloatReductions.product(m.toNDArray)

    /** The population variance of all elements: the mean squared distance from the mean, divided by `n` and not
      * `n - 1`. NaN if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f), Array(1.0f, 5.0f))
      * m.variance // => 4.0
      * }}}
      */
    @targetName("floatMatrixVarianceAll")
    def variance: Float = NDArrayFloatReductions.variance(m.toNDArray)

    /** The population standard deviation of all elements: the square root of [[variance]]. NaN if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f), Array(1.0f, 5.0f))
      * m.std // => 2.0
      * }}}
      */
    @targetName("floatMatrixStdAll")
    def std: Float = NDArrayFloatReductions.std(m.toNDArray)

    /** The position of the largest element, counting down the columns, whatever the layout. Element `k` is at row
      * `k % m.rows` and column `k / m.rows`.
      *
      * On a tie it is the first. If there is a NaN, it is the position of the first NaN. For a matrix with no elements
      * it is -1.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * val k = m.argmax // => 5
      * (k % m.rows, k / m.rows) // => (1, 2)
      * m.T.argmax // => 5
      * }}}
      */
    @targetName("floatMatrixArgmaxAll")
    def argmax: Int = NDArrayFloatReductions.argmax(m.toNDArray)

    /** The position of the smallest element, counting down the columns, whatever the layout. Element `k` is at row
      * `k % m.rows` and column `k / m.rows`.
      *
      * On a tie it is the first. If there is a NaN, it is the position of the first NaN. For a matrix with no elements
      * it is -1.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.argmin // => 3
      * m.T.argmin // => 2
      * }}}
      */
    @targetName("floatMatrixArgminAll")
    def argmin: Int = NDArrayFloatReductions.argmin(m.toNDArray)

    /** The mean of each row or of each column. NaN for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.mean(Dimension.Rows) // => [[2.0], [5.0]]
      * m.mean(Dimension.Cols) // => [[2.5, 3.5, 4.5]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixMeanDim")
    def mean(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.mean(m.toNDArray)(reducedAxis(dim)))

    /** The population variance of each row or of each column, which divides by `n` and not `n - 1`. NaN for an empty
      * one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 3.0f))
      * m.variance(Dimension.Rows) // => [[4.0], [0.0]]
      * m.variance(Dimension.Cols) // => [[1.0, 1.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixVarianceDim")
    def variance(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.variance(m.toNDArray)(reducedAxis(dim)))

    /** The population standard deviation of each row or of each column. NaN for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, 3.0f))
      * m.std(Dimension.Rows) // => [[2.0], [0.0]]
      * m.std(Dimension.Cols) // => [[1.0, 1.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixStdDim")
    def std(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.std(m.toNDArray)(reducedAxis(dim)))

    /** The Euclidean (L2) norm of each row or of each column. 0 for an empty one. The squares can overflow, so with
      * elements above about 1e19 in size the result can be `Infinity`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.norm(Dimension.Rows) // => [[5.0], [10.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixNormDim")
    def norm(dim: DimensionExtender): Matrix[Float] =
      reduced(m, dim, NDArrayFloatReductions.norm(m.toNDArray)(reducedAxis(dim)))

    /** The position of the largest element in each row or in each column.
      *
      * For a row, it is the column number, and for a column the row number. On a tie it is the first. If there is a
      * NaN, it is the position of the first NaN. An empty row or column gives 0, which is not a valid position.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.argmax(Dimension.Rows) // => [[1], [2]]
      * m.argmax(Dimension.Cols) // => [[1, 0, 1]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixArgmaxDim")
    def argmax(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayFloatReductions.argmax(m.toNDArray)(reducedAxis(dim)))

    /** The position of the smallest element in each row or in each column.
      *
      * For a row, it is the column number, and for a column the row number. On a tie it is the first. If there is a
      * NaN, it is the position of the first NaN. An empty row or column gives 0, which is not a valid position.
      *
      * {{{
      * val m = Matrix.fromRows(Array(3.0f, 4.0f, 0.0f), Array(6.0f, 0.0f, 8.0f))
      * m.argmin(Dimension.Rows) // => [[2], [1]]
      * m.argmin(Dimension.Cols) // => [[0, 1, 0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("floatMatrixArgminDim")
    def argmin(dim: DimensionExtender): Matrix[Int] =
      reduced(m, dim, NDArrayFloatReductions.argmin(m.toNDArray)(reducedAxis(dim)))
  end extension
end FloatMatrixElementwise
