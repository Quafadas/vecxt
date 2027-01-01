package vecxt

import scala.annotation.targetName

import vecxt.matrix.*
import vecxt.ndarray.*
import vecxt.rangeExtender.MatrixRange.RangeExtender

// What stops a selection which may be a copy being changed in place: there, whether the original changes would depend on
// whether the selected indices happen to be consecutive.
//
// Each object here is exported by the one with the operations it guards, so that one import brings both. They cannot be
// traits which it extends: the compiler prefers what an object defines to what it inherits, so operators would win
// against their guards. Everything which writes to a `Matrix` or `NDArray` needs a guard. There are two kinds:
//
//   - Methods, such as `exp!`. The guard is chosen over the method, as its receiver is more specific, and is a compile
//     error. It has to name the element type if the method does: a generic guard would not be more specific.
//   - Operators, such as `+=`. The guard is exactly as specific as the operator, so that `m(rows, cols) += x` is
//     ambiguous, and the compiler rewrites it to `m(rows, cols) = m(rows, cols) + x` (see `SelectedMatrix`). For that
//     the object needs at least two guards for the operator (see `SelectionCopy.Nowhere`).
//
// `update`, which is `m(i, j) = x`, has so many overloads that its guards are ambiguous too. That is the error reported.
//
// The guards of the operators of `NDArray` are next to them.

private[vecxt] object DoubleMatrixGuards:
  extension (a: SelectedMatrix[Double])
    @targetName("selectedDoubleMatrixExp")
    inline def `exp!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixLog")
    inline def `log!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixSqrt")
    inline def `sqrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixSin")
    inline def `sin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixCos")
    inline def `cos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixTan")
    inline def `tan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixSubtractNumber")
    inline def -=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixSubtractNowhereNumber")
    inline def -=(other: SelectionCopy.Nowhere["-= Number"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyNumber")
    inline def *=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyNowhereNumber")
    inline def *=(other: SelectionCopy.Nowhere["*= Number"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideNumber")
    inline def /=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideNowhereNumber")
    inline def /=(other: SelectionCopy.Nowhere["/= Number"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

  // `2.0 *= m` changes `m`, and is not rewritten.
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
end DoubleMatrixGuards

private[vecxt] object DoubleMatrixElementwiseGuards:
  extension (a: SelectedMatrix[Double])
    @targetName("selectedDoubleMatrixAbs")
    inline def `abs!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixExpm1")
    inline def `expm1!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixLog10")
    inline def `log10!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixLog1p")
    inline def `log1p!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixCbrt")
    inline def `cbrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixAsin")
    inline def `asin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixAcos")
    inline def `acos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixAtan")
    inline def `atan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixSinh")
    inline def `sinh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixCosh")
    inline def `cosh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixTanh")
    inline def `tanh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixSigmoid")
    inline def `sigmoid!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixClamp")
    inline def `clamp!`(floor: Double, ceil: Double): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleMatrixAddMatrix")
    inline def +=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixAddNowhereMatrix")
    inline def +=(other: SelectionCopy.Nowhere["+= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixSubtractMatrix")
    inline def -=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixSubtractNowhereMatrix")
    inline def -=(other: SelectionCopy.Nowhere["-= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyMatrix")
    inline def *=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMultiplyNowhereMatrix")
    inline def *=(other: SelectionCopy.Nowhere["*= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideMatrix")
    inline def /=(other: Matrix[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixDivideNowhereMatrix")
    inline def /=(other: SelectionCopy.Nowhere["/= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension
end DoubleMatrixElementwiseGuards

private[vecxt] object DoubleMatrixPlatformGuards:
  extension (a: SelectedMatrix[Double])
    @targetName("selectedDoubleMatrixAddNumber")
    inline def +=(other: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixAddArray")
    inline def +=(other: Array[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMask")
    inline def *:*=(other: Matrix[Boolean]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedDoubleMatrixMaskNowhereMask")
    inline def *:*=(other: SelectionCopy.Nowhere["*:*= Mask"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension
end DoubleMatrixPlatformGuards

private[vecxt] object DoubleMatmulGuards:
  extension (m: Matrix[Double])
    @targetName("matmulIntoSelectedDoubleMatrixFull")
    inline def `matmulInPlace!`(b: Matrix[Double], c: SelectedMatrix[Double], alpha: Double, beta: Double): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("matmulIntoSelectedDoubleMatrixAlpha")
    inline def `matmulInPlace!`(b: Matrix[Double], c: SelectedMatrix[Double], alpha: Double): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("matmulIntoSelectedDoubleMatrixPlain")
    inline def `matmulInPlace!`(b: Matrix[Double], c: SelectedMatrix[Double]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
  end extension
end DoubleMatmulGuards

private[vecxt] object FloatMatrixGuards:
  extension (a: SelectedMatrix[Float])
    @targetName("selectedFloatMatrixExp")
    inline def `exp!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixLog")
    inline def `log!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixSqrt")
    inline def `sqrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixSin")
    inline def `sin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixCos")
    inline def `cos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixTan")
    inline def `tan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixDivideNumber")
    inline def /=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixDivideNowhereNumber")
    inline def /=(other: SelectionCopy.Nowhere["/= Number"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension
end FloatMatrixGuards

private[vecxt] object FloatMatrixElementwiseGuards:
  extension (a: SelectedMatrix[Float])
    @targetName("selectedFloatMatrixAbs")
    inline def `abs!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixExpm1")
    inline def `expm1!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixLog10")
    inline def `log10!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixLog1p")
    inline def `log1p!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixCbrt")
    inline def `cbrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixAsin")
    inline def `asin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixAcos")
    inline def `acos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixAtan")
    inline def `atan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixSinh")
    inline def `sinh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixCosh")
    inline def `cosh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixTanh")
    inline def `tanh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixSigmoid")
    inline def `sigmoid!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixClamp")
    inline def `clamp!`(floor: Float, ceil: Float): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatMatrixAddMatrix")
    inline def +=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixAddNowhereMatrix")
    inline def +=(other: SelectionCopy.Nowhere["+= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractMatrix")
    inline def -=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractNowhereMatrix")
    inline def -=(other: SelectionCopy.Nowhere["-= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyMatrix")
    inline def *=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyNowhereMatrix")
    inline def *=(other: SelectionCopy.Nowhere["*= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixDivideMatrix")
    inline def /=(other: Matrix[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixDivideNowhereMatrix")
    inline def /=(other: SelectionCopy.Nowhere["/= Matrix"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension
end FloatMatrixElementwiseGuards

private[vecxt] object FloatMatrixPlatformGuards:
  extension (a: SelectedMatrix[Float])
    @targetName("selectedFloatMatrixAddNumber")
    inline def +=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixAddArray")
    inline def +=(other: Array[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractNumber")
    inline def -=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixSubtractArray")
    inline def -=(other: Array[Float]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyNumber")
    inline def *=(other: Float): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMultiplyNowhereNumber")
    inline def *=(other: SelectionCopy.Nowhere["*= Number"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMask")
    inline def *:*=(other: Matrix[Boolean]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedFloatMatrixMaskNowhereMask")
    inline def *:*=(other: SelectionCopy.Nowhere["*:*= Mask"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

  // `2.0 *= m` changes `m`, and is not rewritten.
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
end FloatMatrixPlatformGuards

private[vecxt] object FloatMatmulGuards:
  extension (m: Matrix[Float])
    @targetName("matmulIntoSelectedFloatMatrixFull")
    inline def `matmulInPlace!`(b: Matrix[Float], c: SelectedMatrix[Float], alpha: Float, beta: Float): Unit =
      scala.compiletime.error(SelectionCopy.Write)
  end extension
end FloatMatmulGuards

private[vecxt] object IntMatrixPlatformGuards:
  extension (a: SelectedMatrix[Int])
    @targetName("selectedIntMatrixMask")
    inline def *:*=(other: Matrix[Boolean]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("selectedIntMatrixMaskNowhereMask")
    inline def *:*=(other: SelectionCopy.Nowhere["*:*= Mask"]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension
end IntMatrixPlatformGuards

private[vecxt] object IntMatmulGuards:
  extension (m: Matrix[Int])
    @targetName("matmulIntoSelectedIntMatrixFull")
    inline def `matmulInPlace!`(b: Matrix[Int], c: SelectedMatrix[Int], alpha: Int, beta: Int): Unit =
      scala.compiletime.error(SelectionCopy.Write)
  end extension
end IntMatmulGuards

private[vecxt] object BooleanMatrixGuards:
  extension (a: SelectedMatrix[Boolean])
    @targetName("selectedBooleanMatrixNot")
    inline def `not!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
  end extension
end BooleanMatrixGuards

private[vecxt] object NDArrayDoubleMathGuards:
  extension (a: SelectedNDArray[Double])
    @targetName("selectedDoubleNDArrayAbs")
    inline def `abs!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayExpm1")
    inline def `expm1!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayLog10")
    inline def `log10!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayLog1p")
    inline def `log1p!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayCbrt")
    inline def `cbrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayAsin")
    inline def `asin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayAcos")
    inline def `acos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayAtan")
    inline def `atan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArraySinh")
    inline def `sinh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayCosh")
    inline def `cosh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayTanh")
    inline def `tanh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArraySigmoid")
    inline def `sigmoid!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayExp")
    inline def `exp!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayLog")
    inline def `log!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArraySqrt")
    inline def `sqrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArraySin")
    inline def `sin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayCos")
    inline def `cos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayTan")
    inline def `tan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedDoubleNDArrayClamp")
    inline def `clamp!`(floor: Double, ceil: Double): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
  end extension
end NDArrayDoubleMathGuards

private[vecxt] object NDArrayFloatMathGuards:
  extension (a: SelectedNDArray[Float])
    @targetName("selectedFloatNDArrayAbs")
    inline def `abs!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayExpm1")
    inline def `expm1!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayLog10")
    inline def `log10!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayLog1p")
    inline def `log1p!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayCbrt")
    inline def `cbrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayAsin")
    inline def `asin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayAcos")
    inline def `acos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayAtan")
    inline def `atan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArraySinh")
    inline def `sinh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayCosh")
    inline def `cosh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayTanh")
    inline def `tanh!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArraySigmoid")
    inline def `sigmoid!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayExp")
    inline def `exp!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayLog")
    inline def `log!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArraySqrt")
    inline def `sqrt!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArraySin")
    inline def `sin!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayCos")
    inline def `cos!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayTan")
    inline def `tan!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedFloatNDArrayClamp")
    inline def `clamp!`(floor: Float, ceil: Float): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
  end extension
end NDArrayFloatMathGuards

private[vecxt] object NDArrayBooleanGuards:
  extension (a: SelectedNDArray[Boolean])
    @targetName("selectedBooleanNDArrayNot")
    inline def `not!`: Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
  end extension
end NDArrayBooleanGuards

private[vecxt] object MatrixWriteGuards:
  extension [A](a: SelectedMatrix[A])
    @targetName("selectedMatrixUpdateRowCol")
    inline def update(rc: RowCol, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdate")
    inline def update(row: Row, col: Col, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateMask")
    inline def update(idx: Matrix[Boolean], value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateWhere")
    inline def update(fct: A => Boolean, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateSelected")
    inline def update(rows: RangeExtender, cols: RangeExtender, values: Matrix[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateSelectedColumn")
    inline def update(rows: RangeExtender, col: Int, values: Matrix[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateSelectedRow")
    inline def update(row: Int, cols: RangeExtender, values: Matrix[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedMatrixUpdateInPlace")
    inline def updateInPlace(row: RangeExtender, col: RangeExtender, to: Array[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
  end extension
end MatrixWriteGuards

private[vecxt] object MatrixMapGuards:
  extension [A](a: SelectedMatrix[A])
    @targetName("selectedMatrixMapRows")
    inline def mapRowsInPlace(f: Array[A] => Array[A]): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
    @targetName("selectedMatrixMapCols")
    inline def mapColsInPlace(f: Array[A] => Array[A]): Unit = scala.compiletime.error(SelectionCopy.InPlaceMethod)
  end extension
end MatrixMapGuards

private[vecxt] object NDArrayWriteGuards:
  extension [A](a: SelectedNDArray[A])
    @targetName("selectedNDArrayUpdate1")
    inline def update(i0: Int, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdate2")
    inline def update(i0: Int, i1: Int, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdate3")
    inline def update(i0: Int, i1: Int, i2: Int, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdate4")
    inline def update(i0: Int, i1: Int, i2: Int, i3: Int, value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdateAt")
    inline def update(indices: Array[Int], value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdateSelected2")
    inline def update(s0: RangeExtender, s1: RangeExtender, values: NDArray[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdateSelected3")
    inline def update(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, values: NDArray[A]): Unit =
      scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdateSelected4")
    inline def update(
        s0: RangeExtender,
        s1: RangeExtender,
        s2: RangeExtender,
        s3: RangeExtender,
        values: NDArray[A]
    ): Unit = scala.compiletime.error(SelectionCopy.Write)
  end extension
end NDArrayWriteGuards

private[vecxt] object NDArrayMaskGuards:
  extension [A](a: SelectedNDArray[A])
    @targetName("selectedNDArrayUpdateMask")
    inline def update(mask: NDArray[Boolean], value: A): Unit = scala.compiletime.error(SelectionCopy.Write)
    @targetName("selectedNDArrayUpdateMaskValues")
    inline def update(mask: NDArray[Boolean], values: NDArray[A]): Unit = scala.compiletime.error(SelectionCopy.Write)
  end extension
end NDArrayMaskGuards
