package vecxt

/** Everything most programs need, in one import: `import vecxt.all.*`.
  *
  * It has the methods on arrays, the types `Matrix` and `NDArray` with their operations, and the linear algebra
  * functions.
  *
  * {{{
  * val x = Array(1.0, 2.0, 3.0)
  * x + x // => [2.0, 4.0, 6.0]
  *
  * val m = Matrix.fromRows(Array(1.0, 0.0, 1.0), Array(0.0, 2.0, 0.0))
  * m * x // => [4.0, 4.0]
  * m @@ m.T // => [[2.0, 0.0], [0.0, 4.0]]
  * m.toNDArray.sum // => 4.0
  * }}}
  *
  * `Array`, `Matrix` and `NDArray` of `Double` and `Float` share their element-wise functions, comparisons and
  * reductions, under the same names:
  *
  * {{{
  * val x = Array(0.0, 1000.0)
  * x.tanh // => [0.0, 1.0]
  * Matrix(x, 1, 2).tanh // => [[0.0, 1.0]]
  * Matrix(x, 1, 2).toNDArray.tanh // => [[0.0, 1.0]]
  * }}}
  *
  * Most names are the same on every platform. The functions of `Svd`, `Cholesky`, `Eigenvalues`, `LU`, `Solve` and
  * `QR`, for `Double` and `Float`, are implemented only on the JVM: calling one in code for JS or Native is a compile
  * error that says so. `det` and `inv` work everywhere.
  *
  * Some names are not included, and need their own import or a full name:
  *   - the exceptions, such as `vecxt.MatrixDimensionMismatch` and `vecxt.VectorDimensionMismatch`
  *   - the aliases `vecxt.Row`, `vecxt.Col` and `vecxt.RowCol`
  *   - `vecxt.OneAndZero`, for using `Matrix.zeros` and similar with a new element type
  *   - `vecxt.rangeExtender.RangeExtender`, the type of a selection such as `0 to 2` or `::`
  *   - the tail risk measures, in `vecxt.reinsurance`
  *
  * On the JVM, the Vector API is an incubating module, so programs must be run with
  * `--add-modules=jdk.incubator.vector`.
  */
object all:

  // arrays
  export vecxt.arrayUtil.*
  export vecxt.doublearrays.*
  export vecxt.floatarrays.*
  export vecxt.intarrays.*

  export vecxt.LongArrays.*
  export vecxt.BooleanArrays.*

  export vecxt.DoubleArraysX.*
  export vecxt.FloatArraysX.*
  export vecxt.IntArraysX.*
  export vecxt.ArrayElementwise.*

  export vecxt.VarianceMode
  export vecxt.MeanAndVariance
  export vecxt.MeanAndVarianceF
  export vecxt.ComparisonOp

  // matricies
  export vecxt.OneAndZero.given_OneAndZero_Boolean
  export vecxt.OneAndZero.given_OneAndZero_A
  export vecxt.matrix.*
  export vecxt.matrixUtil.*
  export vecxt.MatrixHelper.*
  export vecxt.MatrixInstance.*
  export vecxt.JvmDoubleMatrix.*
  export vecxt.JvmFloatMatrix.*
  export vecxt.JsFloatMatrix.*
  export vecxt.NativeFloatMatrix.*
  export vecxt.JvmIntMatrix.*
  export vecxt.IntMatrix.*
  export vecxt.BooleanMatrix.*
  export vecxt.JsDoubleMatrix.*
  export vecxt.NativeDoubleMatrix.*
  export vecxt.DoubleMatrix.*
  export vecxt.FloatMatrix.*
  export vecxt.DoubleMatrixElementwise.*
  export vecxt.FloatMatrixElementwise.*
  export vecxt.JvmNativeDoubleMatrix.*
  export vecxt.dimensionExtender.DimensionExtender.*

  export vecxt.Determinant.* // Import determinant implementations
  export vecxt.FloatDeterminant.*
  export vecxt.Svd.* // JS and native are stubs
  export vecxt.Cholesky.* // JS and native are stubs
  export vecxt.Eigenvalues.* // JS and native are stubs
  export vecxt.LU.* // JS and native are stubs
  export vecxt.Solve.* // JS and native are stubs
  export vecxt.QR.* // JS and native are stubs
  // Random
  export vecxt.cosineSimilarity
  // ndarray
  export vecxt.ndarray.*
  export vecxt.ndarrayOps.*
  export vecxt.NDArrayDoubleOps.*
  export vecxt.NDArrayDoubleMath.*
  export vecxt.NDArrayReductions.*
  export vecxt.NDArrayIntOps.*
  export vecxt.NDArrayIntReductions.*
  export vecxt.NDArrayBooleanOps.*
  export vecxt.NDArrayFloatOps.*
  export vecxt.NDArrayFloatMath.*
  export vecxt.NDArrayFloatReductions.*
  export vecxt.NDArrayBooleanIndexing.*
  export vecxt.NDArrayWhere.*
  export vecxt.broadcast.*
  export vecxt.MatrixNDArrayBridge.*
end all
