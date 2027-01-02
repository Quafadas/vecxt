//> using scala "3.5.2"
//> using javaOpt "--add-modules=jdk.incubator.vector"

import vecxt.all.*

/** The library's operations, exercised end to end. Two jobs, and the second is the reason it is shaped like this.
  *
  * It is documentation that cannot go stale, and it is the audited model of user code: the C6a specialization scan can
  * only find a failure on a path something actually calls, and C9 measures emitted bytecode per library operation
  * against exactly this call set. An operation with no call site here is unaudited.
  *
  * **One operation group per method, deliberately.** It used to be a single `testCheatsheet` body. With
  * `-Xmax-inlines:10000` and a few hundred `inline` operations expanded into it, that method was a single enormous one
  * — and above HotSpot's `HugeMethodLimit` a method is never JIT compiled at all, so it would have run interpreted for
  * the whole of its life. That is check C1 of https://github.com/Quafadas/vecxt/issues/105, and the plan is explicit
  * about this file: a 9KB uncompilable entry point is not a representative model of user code, and it masks real
  * regressions in everything it inlines. Groups are sized so each one stays well inside the budget.
  *
  * Each group builds its own fixtures rather than sharing them. Duplicating a five-element array literal costs nothing
  * and keeps the groups independent, so one can be split again without untangling what it borrowed.
  */
object CheatsheetTest:

  @main def testCheatsheet(): Unit =
    println("=== Testing vecxt Linear Algebra Operations ===\n")

    arrayCreation()
    matrixCreation()
    indexingAndSlicing()
    matrixRangeSlicing()
    matrixReverseSlicing()
    elementWiseOps()
    matrixOps()
    reductions()
    extrema()
    normsAndDistances()
    arrayMath()
    matrixMath()
    logicalOps()
    booleanIndexing()
    arrayManipulation()

    floatArrays()
    floatStatistics()
    intArrays()
    longArrays()
    booleanArrays()

    ndArrayFloat()
    ndArrayFloatReductions()
    ndArrayInt()
    ndArrayBoolean()

    matrixFloat()
    matrixInt()
    matrixBoolean()

    doubleArrayArithmetic()
    doubleArrayMaths()
    doubleArrayInPlace()
    doubleArrayComparisons()
    doubleArrayStatistics()
    floatArrayArithmetic()
    floatArrayMaths()
    floatArrayInPlace()
    floatArrayComparisons()
    floatArrayStatistics()
    ndArrayDoubleArithmetic()
    ndArrayDoubleMaths()
    ndArrayDoubleMathsOfViews()
    ndArrayDoubleInPlace()
    ndArrayDoubleComparisons()
    ndArrayDoubleWholeReductions()
    ndArrayDoubleAxisReductions()
    ndArrayFloatArithmetic()
    ndArrayFloatMaths()
    ndArrayFloatMathsOfViews()
    ndArrayFloatInPlace()
    ndArrayFloatComparisons()
    ndArrayFloatWholeReductions()
    ndArrayFloatAxisReductions()
    ndArrayIntArithmetic()
    ndArrayIntInPlace()
    ndArrayIntComparisons()
    ndArrayIntReductions()
    ndArrayBooleanOps()
    ndArrayWhere()
    ndArrayWhereNumbers()
    ndArrayMasks()
    ndArrayShapes()
    ndArrayElements()
    ndArrayConstruction()
    ndArrayBroadcast()
    matrixDoubleArithmetic()
    matrixDoubleInPlace()
    matrixDoubleMaths()
    matrixDoubleComparisons()
    matrixDoubleReductions()
    matrixDoubleLinearAlgebra()
    matrixFloatArithmetic()
    matrixFloatInPlace()
    matrixFloatMaths()
    matrixFloatComparisons()
    matrixFloatReductions()
    matrixFloatLinearAlgebra()
    matrixIntArithmetic()
    matrixIntInPlace()
    matrixIntReductions()
    matrixIntMatmul()
    matrixBooleanOps()
    matrixBuilding()
    intArrayOps()
    longAndBooleanArrays()

    println("\n=== All implemented operations tested successfully! ===")
  end testCheatsheet

  // ─── Double ────────────────────────────────────────────────────────────────

  private def arrayCreation(): Unit =
    println("--- Array/Vector Creation ---")
    val vec = Array(1.0, 2.0, 3.0)
    println(s"1D array: ${vec.mkString(", ")}")
    println((vec ** 2.0).printArr)
    println(s"Last element in vector: ${vec(vec.length - 1)}")
  end arrayCreation

  private def matrixCreation(): Unit =
    val mat = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 2, 3)
    println(s"2D matrix shape: ${mat.shape}")

    println(svd(mat))
    println(rank(mat))

    // QR decomposition
    val matSquare = Matrix(Array(1.0, 2.0, 3.0, 4.0), 2, 2)
    val (q, r) = qr(matSquare)
    println(s"Q matrix shape: ${q.shape}")
    println(s"R matrix shape: ${r.shape}")

    val zeros = Matrix.zeros[Double]((3, 4))(using summon[scala.reflect.ClassTag[Double]])
    println(s"Zeros matrix shape: ${zeros.shape}")

    val ones = Matrix.ones[Double]((3, 4))(using summon[scala.reflect.ClassTag[Double]])
    println(s"Ones matrix shape: ${ones.shape}")

    val eye = Matrix.eye[Double](3)(using summon[scala.reflect.ClassTag[Double]])
    println(s"Identity matrix shape: ${eye.shape}")

    println(s"Matrix dimensions: rows=${mat.rows}, cols=${mat.cols}")
    println(s"Number of elements: ${mat.numel}")
  end matrixCreation

  private def indexingAndSlicing(): Unit =
    println("\n--- Indexing and Slicing ---")
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)
    m.mean
    println("==== m =====")
    println(m.printMat)
    println("==== m =====")

    println(s"Element at (1, 1): ${m(1, 1)}")
    println(s"Row 0: ${m.row(0).mkString(", ")}")
    println(s"Column 1: ${m.col(1).mkString(", ")}")

    val mt = m.transpose
    println(s"Transposed matrix shape: ${mt.shape}")
  end indexingAndSlicing

  /** Split out of `indexingAndSlicing`, which C1 measured at 11647 bytes — past the point where HotSpot stops JIT
    * compiling a method at all. `printMat` is what costs: at roughly 1900 bytes per expansion, five of them in one
    * method is most of that figure on its own, so the range-slicing calls get two methods of their own.
    */
  private def matrixRangeSlicing(): Unit =
    val mBig = Matrix.rand(10, 10)
    println(s"First 5 rows: ${mBig(0 until 5, ::).printMat}")
    println(s"Last 5 rows: ${mBig(mBig.rows - 5 until mBig.rows, ::).printMat}")
    println(s"submatrix: ${mBig(0 to 2, 1 to 3).printMat}")
  end matrixRangeSlicing

  private def matrixReverseSlicing(): Unit =
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)
    println(s"submatrix: ${m((m.rows - 1 until 0 by -1), ::).printMat}")
    println(s"submatrix: ${m((m.rows - 1 until 0 by -1), ::).layoutString}")
  end matrixReverseSlicing

  private def elementWiseOps(): Unit =
    println("\n--- Element-wise Operations ---")
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 3.0, 4.0, 5.0)

    val sum = a + b
    println(s"Element-wise addition: ${sum.mkString(", ")}")

    val diff = a - b
    println(s"Element-wise subtraction: ${diff.mkString(", ")}")

    // Element-wise multiply/divide for matrices
    val mA = Matrix(Array(1.0, 2.0, 3.0, 4.0), 2, 2)
    val mB = Matrix(Array(2.0, 3.0, 4.0, 5.0), 2, 2)
    val mProd = mA.hadamard(mB)
    println(s"Element-wise multiply (matrix): shape ${mProd.shape}")

    val mQuot = mA /:/ mB
    println(s"Element-wise divide (matrix): shape ${mQuot.shape}")

    val scalarAdd = a + 10.0
    println(s"Scalar addition: ${scalarAdd.mkString(", ")}")

    val scalarMult = a * 2.0
    println(s"Scalar multiplication: ${scalarMult.mkString(", ")}")

    val scalarDiv = a / 2.0
    println(s"Scalar division: ${scalarDiv.mkString(", ")}")

    val negated = -a
    println(s"Negated: ${negated.mkString(", ")}")

    val absolute = a.abs
    println(s"Absolute value: ${absolute.mkString(", ")}")
  end elementWiseOps

  private def matrixOps(): Unit =
    println("\n--- Matrix Operations ---")
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 3.0, 4.0, 5.0)
    val m1 = Matrix(Array(1.0, 2.0, 3.0, 4.0), 2, 2)
    val m2 = Matrix(Array(5.0, 6.0, 7.0, 8.0), 2, 2)

    val mneg = -m1
    println(s"Negated matrix shape: ${mneg.shape}")

    val matmul = m1 @@ m2
    println(s"Matrix multiplication result shape: ${matmul.shape}")

    val dotProd = a.dot(b)
    println(s"Dot product: $dotProd")

    val det = m1.det
    println(s"Determinant: $det")

    // Test matrix with scalar operations
    val m3 = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 2, 3)
    val m3Scaled = m3 * 2.0
    println(s"Matrix scaled by 2: shape ${m3Scaled.shape}")

    val m3Plus = m3 + 5.0
    println(s"Matrix plus 5: shape ${m3Plus.shape}")

    val m3Minus = m3 - 1.0
    println(s"Matrix minus 1: shape ${m3Minus.shape}")

    val m3Div = m3 / 2.0
    println(s"Matrix divided by 2: shape ${m3Div.shape}")
  end matrixOps

  private def reductions(): Unit =
    println("\n--- Reductions and Aggregations ---")
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)

    println(s"Sum all elements (vector): ${a.sumSIMD}")
    println(s"Sum all elements (matrix): ${m.sum}")

    val sumRows = m.sum(Dimension.Rows)
    val sumAxis1 = m.sum(1)
    println(s"Sum along rows: ${sumRows.printMat}")
    println(s"Sum along axis 1, the same: ${sumAxis1.printMat}")

    val sumCols = m.sum(Dimension.Cols)
    println(s"Sum along columns: ${sumCols.shape}")
  end reductions

  private def extrema(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)

    val maxVal = m.raw.max
    println(s"Max value: $maxVal")

    val maxRows = m.max(Dimension.Rows)
    println(s"Max along rows: ${maxRows.shape}")

    val maxCols = m.max(Dimension.Cols)
    println(s"Max along columns: ${maxCols.shape}")

    val minVal = m.raw.min
    println(s"Min value: $minVal")

    val minRows = m.min(Dimension.Rows)
    println(s"Min along rows: ${minRows.shape}")

    val minCols = m.min(Dimension.Cols)
    println(s"Min along columns: ${minCols.shape}")

    println(s"Argmax index: ${a.argmax}")
    println(s"Argmin index: ${a.argmin}")
  end extrema

  private def normsAndDistances(): Unit =
    println("\n--- Norms and Distances ---")
    val v1 = Array(1.0, 2.0, 3.0)
    val v2 = Array(4.0, 5.0, 6.0)
    val negv2 = -v2
    println(s"Negated: ${negv2.mkString(", ")}")
    println(s"Cosine similarity: ${cosineSimilarity(v1, v2)}")
  end normsAndDistances

  private def arrayMath(): Unit =
    println("\n--- Mathematical Functions ---")
    val a = Array(1.0, 2.0, 3.0, 4.0)

    println(s"Exponential: ${a.exp.mkString(", ")}")
    println(s"Natural log: ${a.log.mkString(", ")}")
    println(s"Log base 10: ${a.log10.mkString(", ")}")
    println(s"Square root: ${a.sqrt.mkString(", ")}")
    println(s"Sine: ${a.sin.mkString(", ")}")
    println(s"Cosine: ${a.cos.mkString(", ")}")
    println(s"Arcsine: ${Array(0.5, 0.7, 0.9).asin.mkString(", ")}")
    println(s"Arccosine: ${Array(0.5, 0.7, 0.9).acos.mkString(", ")}")
    println(s"Arctangent: ${a.atan.mkString(", ")}")
    println(s"Hyperbolic sine: ${a.sinh.mkString(", ")}")
    println(s"Hyperbolic cosine: ${a.cosh.mkString(", ")}")
    // Note: tanh not available on arrays, skipping
  end arrayMath

  private def matrixMath(): Unit =
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)
    println(s"Matrix exp: shape ${m.exp.shape}")
    println(s"Matrix log: shape ${m.log.shape}")
    println(s"Matrix sqrt: shape ${m.sqrt.shape}")
    println(s"Matrix sin: shape ${m.sin.shape}")
    println(s"Matrix cos: shape ${m.cos.shape}")
  end matrixMath

  private def logicalOps(): Unit =
    println("\n--- Logical Operations ---")
    val intArr1 = Array(1, 2, 3, 4, 5)
    val intArr2 = Array(3, 2, 3, 1, 6)

    println(s"Greater than: ${(intArr1 > intArr2).mkString(", ")}")
    println(s"Less than: ${(intArr1 < intArr2).mkString(", ")}")
    println(s"Greater than or equal: ${(intArr1 >= intArr2).mkString(", ")}")
    println(s"Less than or equal: ${(intArr1 <= intArr2).mkString(", ")}")
    println(s"Equality: ${(intArr1 =:= intArr2).mkString(", ")}")
    println(s"Inequality: ${(intArr1 !:= intArr2).mkString(", ")}")
  end logicalOps

  private def booleanIndexing(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val boolArr = Array(true, false, true, false, true)
    val boolArr2 = Array(false, false, true, true, false)

    not(boolArr2)

    val filtered = a.mask(a > 2.0)
    println(s"Filtered (>2): ${filtered.mkString(", ")}")
    println(s"Count true values: ${boolArr.trues}")
  end booleanIndexing

  private def arrayManipulation(): Unit =
    println("\n--- Array Manipulation ---")
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3)
    val intArr1 = Array(1, 2, 3, 4, 5)

    println(s"Diagonal: ${m.diag.mkString(", ")}")
    println(s"Unique values: ${Array(1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0).unique.mkString(", ")}")

    val sorted = Array(3.0, 1.0, 4.0, 1.0, 5.0).clone()
    scala.util.Sorting.quickSort(sorted)
    println(s"Sorted: ${sorted.mkString(", ")}")

    println("\n--- Special Operations ---")
    println(s"Copied array: ${a.clone().mkString(", ")}")
    println(s"Increments (diff): ${intArr1.increments.mkString(", ")}")
    println(s"Log-sum-exp: ${a.logSumExp}")
    println(s"Filled matrix shape: ${Matrix.fill(7.0, (2, 3)).shape}")
  end arrayManipulation

  // ─── Non-Double element types ──────────────────────────────────────────────
  //
  // Everything above this line is Double. That mattered for vecxt/issues/105:
  // the C6a bytecode audit can only find a specialization failure on a code
  // path something actually calls, so element types with no call site here
  // were simply unaudited. These exercise Float, Int, Long and Boolean across
  // Array, NDArray and Matrix so the audit has real usage to look at.

  private def floatArrays(): Unit =
    println("\n--- Float arrays ---")
    val fa = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val fb = Array(2.0f, 3.0f, 4.0f, 5.0f)
    println(s"add: ${(fa + fb).mkString(", ")}")
    println(s"subtract: ${(fa - fb).mkString(", ")}")
    println(s"scalar multiply: ${(fa * 2.0f).mkString(", ")}")
    println(s"scalar divide: ${(fa / 2.0f).mkString(", ")}")
    println(s"power: ${(fa ** 2.0f).mkString(", ")}")
    println(s"sqrt: ${fa.sqrt.mkString(", ")}")
    println(s"exp: ${fa.exp.mkString(", ")}")
    println(s"cumsum: ${fa.cumsum.mkString(", ")}")
  end floatArrays

  private def floatStatistics(): Unit =
    val fa = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val fb = Array(2.0f, 3.0f, 4.0f, 5.0f)
    println(s"sum / sumSIMD: ${fa.sum} / ${fa.sumSIMD}")
    println(s"mean: ${fa.mean}")
    println(s"min / max: ${fa.min} / ${fa.max}")
    println(s"argmax: ${fa.argmax}")
    println(s"dot: ${fa.dot(fb)}")
    println(s"norm: ${fa.norm}")
    println(s"variance / std: ${fa.variance(VarianceMode.Sample)} / ${fa.std(VarianceMode.Sample)}")
  end floatStatistics

  private def intArrays(): Unit =
    println("\n--- Int arrays ---")
    val ia = Array(1, 2, 3, 4, 5)
    val ib = Array(5, 4, 3, 2, 1)
    println(s"add: ${(ia + ib).mkString(", ")}")
    println(s"subtract: ${(ia - ib).mkString(", ")}")
    println(s"scalar subtract: ${(ia - 1).mkString(", ")}")
    println(s"divide to Double: ${(ia / 2.0).mkString(", ")}")
    println(s"multiply by Float: ${(ia * 2.0f).mkString(", ")}")
    println(s"sumSIMD: ${ia.sumSIMD}")
    println(s"mean: ${ia.mean}")
    println(s"minSIMD / maxSIMD: ${ia.minSIMD} / ${ia.maxSIMD}")
    println(s"dot: ${ia.dot(ib)}")
    println(s"std: ${ia.std}")
    println(s"increments: ${ia.increments.mkString(", ")}")
  end intArrays

  private def longArrays(): Unit =
    println("\n--- Long arrays ---")
    val la = Array(1L, 2L, 3L, 4L)
    println(s"sumSIMD: ${la.sumSIMD}")
    println(s"gather: ${la.gather(Array(0, 2)).mkString(", ")}")
  end longArrays

  private def booleanArrays(): Unit =
    println("\n--- Boolean arrays ---")
    val ba1 = Array(true, false, true, false)
    val ba2 = Array(true, true, false, false)
    println(s"and: ${(ba1 && ba2).mkString(", ")}")
    println(s"or: ${(ba1 || ba2).mkString(", ")}")
    println(s"not: ${ba1.not.mkString(", ")}")
    println(s"any: ${ba1.any}")
    println(s"allTrue: ${ba1.allTrue}")
    println(s"trues: ${ba1.trues}")
  end booleanArrays

  private def ndArrayFloat(): Unit =
    println("\n--- NDArray[Float] ---")
    val ndf = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
    val ndf2 = NDArray(Array(6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f), Array(2, 3))
    println(s"add: ${(ndf + ndf2).toArray.mkString(", ")}")
    println(s"multiply: ${(ndf * ndf2).toArray.mkString(", ")}")
    println(s"scalar add: ${(ndf + 1.0f).toArray.mkString(", ")}")
    println(s"sqrt: ${ndf.sqrt.toArray.mkString(", ")}")
  end ndArrayFloat

  private def ndArrayFloatReductions(): Unit =
    val ndf = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
    println(s"sum / mean: ${ndf.sum} / ${ndf.mean}")
    println(s"min / max: ${ndf.min} / ${ndf.max}")
    println(s"product / variance: ${ndf.product} / ${ndf.variance}")
    println(s"norm / argmax: ${ndf.norm} / ${ndf.argmax}")
    println(s"sum along axis 0: ${ndf.sum(0).toArray.mkString(", ")}")
    // Non-monotonic index array forces the copy/gather path rather than a view.
    println(s"gather rows: ${ndf(Array(1, 0), ::).toArray.mkString(", ")}")
  end ndArrayFloatReductions

  private def ndArrayInt(): Unit =
    println("\n--- NDArray[Int] ---")
    val ndi = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
    val ndi2 = NDArray(Array(6, 5, 4, 3, 2, 1), Array(2, 3))
    println(s"add: ${(ndi + ndi2).toArray.mkString(", ")}")
    println(s"multiply: ${(ndi * ndi2).toArray.mkString(", ")}")
    println(s"modulo: ${(ndi % 3).toArray.mkString(", ")}")
    println(s"sum / mean: ${ndi.sum} / ${ndi.mean}")
    println(s"min / max: ${ndi.min} / ${ndi.max}")
    println(s"product / argmax: ${ndi.product} / ${ndi.argmax}")
    println(s"max along axis 0: ${ndi.max(0).toArray.mkString(", ")}")
    println(s"gather rows: ${ndi(Array(1, 0), ::).toArray.mkString(", ")}")
  end ndArrayInt

  private def ndArrayBoolean(): Unit =
    println("\n--- NDArray[Boolean] ---")
    val ndf = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
    val ndb1 = NDArray(Array(true, false, true, false, true, false), Array(2, 3))
    val ndb2 = NDArray(Array(true, true, false, false, true, true), Array(2, 3))
    println(s"and: ${(ndb1 && ndb2).toArray.mkString(", ")}")
    println(s"or: ${(ndb1 || ndb2).toArray.mkString(", ")}")
    println(s"not: ${ndb1.not.toArray.mkString(", ")}")
    println(s"any / all: ${ndb1.any} / ${ndb1.all}")
    println(s"countTrue: ${ndb1.countTrue}")
    println(s"countTrue along axis 0: ${ndb1.countTrue(0).toArray.mkString(", ")}")
    // Boolean mask indexing back into a numeric NDArray.
    println(s"masked select: ${ndf(ndb1).toArray.mkString(", ")}")
  end ndArrayBoolean

  private def matrixFloat(): Unit =
    println("\n--- Matrix[Float] ---")
    val fm1 = Matrix(Array(1.0f, 2.0f, 3.0f, 4.0f), 2, 2)
    val fm2 = Matrix(Array(5.0f, 6.0f, 7.0f, 8.0f), 2, 2)
    println(s"matmul shape: ${(fm1 @@ fm2).shape}")
    println(s"matmul with alpha/beta shape: ${fm1.matmul(fm2, 1.0f, 0.0f).shape}")
    println(s"scaled: ${(fm1 * 2.0f).printMat}")
    println(s"plus scalar: ${(fm1 + 1.0f).printMat}")
    println(s"column sums: ${fm1.sum(Dimension.Cols).raw.mkString(", ")}")
    println(s"sum along rows shape: ${fm1.sum(Dimension.Rows).shape}")
    println(s"max along cols shape: ${fm1.max(Dimension.Cols).shape}")
    println(s"ge mask: ${(fm1 >= 2.0f).printMat}")
    println(s"transpose: ${fm1.transpose.printMat}")
    println(s"row 0: ${fm1.row(0).mkString(", ")}")
  end matrixFloat

  private def matrixInt(): Unit =
    println("\n--- Matrix[Int] ---")
    val im1 = Matrix(Array(1, 2, 3, 4), 2, 2)
    val im2 = Matrix(Array(5, 6, 7, 8), 2, 2)
    println(s"matmul shape: ${(im1 @@ im2).shape}")
    println(s"divide to Double shape: ${(im1 / 2.0).shape}")
    println(s"divide to Float shape: ${(im1 / 2.0f).shape}")
    println(s"sum along rows shape: ${im1.sum(Dimension.Rows).shape}")
    println(s"min along cols shape: ${im1.min(Dimension.Cols).shape}")
    println(s"gt mask: ${(im1 >= 2).printMat}")
    println(s"transpose: ${im1.transpose.printMat}")
    println(s"diag: ${im1.diag.mkString(", ")}")
  end matrixInt

  private def matrixBoolean(): Unit =
    println("\n--- Matrix[Boolean] ---")
    val fm1 = Matrix(Array(1.0f, 2.0f, 3.0f, 4.0f), 2, 2)
    val bm = Matrix(Array(true, false, true, false), 2, 2)
    println(s"printMat: ${bm.printMat}")
    println(s"transpose: ${bm.transpose.printMat}")
    println(s"masked float matrix: ${(fm1 *:* bm).printMat}")
  end matrixBoolean

  // ─── Operation by operation ────────────────────────────────────────────────
  //
  // One line for each operation, labelled with its own source.

  private def doubleArrayArithmetic(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 2.0, 1.0, 5.0)
    show("a * b", a * b)
    show("a / b", a / b)
    show("a + 1.0", a + 1.0)
    show("a - 1.0", a - 1.0)
    show("-a", -a)
    show("a.abs", a.abs)
    show("a.maximum(b)", a.maximum(b))
    show("a.minimum(b)", a.minimum(b))
    show("a.clamp(1.5, 3.0)", a.clamp(1.5, 3.0))
    show("a.clampMin(2.0)", a.clampMin(2.0))
    show("a.clampMax(2.0)", a.clampMax(2.0))
    show("a.fma(2.0, 1.0)", a.fma(2.0, 1.0))
    show("a.cumsum", a.cumsum)
    show("a.increments", a.increments)
    show("a.productExceptSelf", a.productExceptSelf)
    show("a.outer(b)", a.outer(b))
    show("a.gather(Array(2, 0))", a.gather(Array(2, 0)))
    show("a.unique", a.unique)
    show("a.argsort", a.argsort)
    show("a.elementRanks", a.elementRanks)
  end doubleArrayArithmetic

  private def doubleArrayMaths(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val unit = Array(0.1, 0.5, 0.9)
    show("a.exp", a.exp)
    show("a.expm1", a.expm1)
    show("a.log", a.log)
    show("a.log10", a.log10)
    show("a.log1p", a.log1p)
    show("a.sqrt", a.sqrt)
    show("a.cbrt", a.cbrt)
    show("a.sin", a.sin)
    show("a.cos", a.cos)
    show("a.tan", a.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("a.atan", a.atan)
    show("a.sinh", a.sinh)
    show("a.cosh", a.cosh)
    show("a.tanh", a.tanh)
    show("a.sigmoid", a.sigmoid)
  end doubleArrayMaths

  /** These change `a` and return nothing, so there is one array and one line to print at the end. */
  private def doubleArrayInPlace(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 2.0, 1.0, 5.0)
    a += b
    a -= b
    a *= b
    a /= b
    a += 1.0
    a -= 1.0
    a *= 2.0
    a /= 2.0
    a.`fma!`(2.0, 1.0)
    a.`clamp!`(0.5, 9.0)
    a.`-!`
    a.`abs!`
    a.`sqrt!`
    a.`exp!`
    a.`log!`
    a.`sin!`
    a.`cos!`
    a.`tanh!`
    a.`sigmoid!`
    a.`cumsum!`
    a.`**!`(2.0)
    show("a", a)
  end doubleArrayInPlace

  private def doubleArrayComparisons(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 2.0, 1.0, 5.0)
    show("a < b", a < b)
    show("a < 2.0", a < 2.0)
    show("a <= b", a <= b)
    show("a <= 2.0", a <= 2.0)
    show("a > b", a > b)
    show("a > 2.0", a > 2.0)
    show("a >= b", a >= b)
    show("a >= 2.0", a >= 2.0)
    show("a =:= b", a =:= b)
    show("a =:= 2.0", a =:= 2.0)
    show("a !:= b", a !:= b)
    show("a !:= 2.0", a !:= 2.0)
    show("a.mask(a > 1.0)", a.mask(a > 1.0))
  end doubleArrayComparisons

  private def doubleArrayStatistics(): Unit =
    val a = Array(1.0, 2.0, 3.0, 4.0)
    val b = Array(2.0, 2.0, 1.0, 5.0)
    show("a.sum", a.sum)
    show("a.product", a.product)
    show("a.mean", a.mean)
    show("a.variance", a.variance)
    show("a.variance(VarianceMode.Sample)", a.variance(VarianceMode.Sample))
    show("a.std", a.std)
    show("a.std(VarianceMode.Sample)", a.std(VarianceMode.Sample))
    show("a.meanAndVariance", a.meanAndVariance)
    show("a.max", a.max)
    show("a.min", a.min)
    show("a.argmax", a.argmax)
    show("a.argmin", a.argmin)
    show("a.norm", a.norm)
    show("a.dot(b)", a.dot(b))
    show("a.logSumExp", a.logSumExp)
    show("a.covariance(b)", a.covariance(b))
    show("a.pearsonCorrelationCoefficient(b)", a.pearsonCorrelationCoefficient(b))
    show("a.spearmansRankCorrelation(b)", a.spearmansRankCorrelation(b))
  end doubleArrayStatistics

  private def floatArrayArithmetic(): Unit =
    val a = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val b = Array(2.0f, 2.0f, 1.0f, 5.0f)
    show("a * b", a * b)
    show("a / b", a / b)
    show("a + 1.0f", a + 1.0f)
    show("a - 1.0f", a - 1.0f)
    show("-a", -a)
    show("a.abs", a.abs)
    show("a.maximum(b)", a.maximum(b))
    show("a.minimum(b)", a.minimum(b))
    show("a.clamp(1.5f, 3.0f)", a.clamp(1.5f, 3.0f))
    show("a.clampMin(2.0f)", a.clampMin(2.0f))
    show("a.clampMax(2.0f)", a.clampMax(2.0f))
    show("a.fma(2.0f, 1.0f)", a.fma(2.0f, 1.0f))
    show("a.cumsum", a.cumsum)
    show("a.increments", a.increments)
    show("a.productExceptSelf", a.productExceptSelf)
    show("a.outer(b)", a.outer(b))
    show("a.gather(Array(2, 0))", a.gather(Array(2, 0)))
    show("a.unique", a.unique)
    show("a.argsort", a.argsort)
    show("a.elementRanks", a.elementRanks)
  end floatArrayArithmetic

  private def floatArrayMaths(): Unit =
    val a = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val unit = Array(0.1f, 0.5f, 0.9f)
    show("a.exp", a.exp)
    show("a.expm1", a.expm1)
    show("a.log", a.log)
    show("a.log10", a.log10)
    show("a.log1p", a.log1p)
    show("a.sqrt", a.sqrt)
    show("a.cbrt", a.cbrt)
    show("a.sin", a.sin)
    show("a.cos", a.cos)
    show("a.tan", a.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("a.atan", a.atan)
    show("a.sinh", a.sinh)
    show("a.cosh", a.cosh)
    show("a.tanh", a.tanh)
    show("a.sigmoid", a.sigmoid)
  end floatArrayMaths

  /** These change `a` and return nothing, so there is one array and one line to print at the end. */
  private def floatArrayInPlace(): Unit =
    val a = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val b = Array(2.0f, 2.0f, 1.0f, 5.0f)
    a += b
    a -= b
    a *= b
    a /= b
    a += 1.0f
    a -= 1.0f
    a *= 2.0f
    a /= 2.0f
    a.`fma!`(2.0f, 1.0f)
    a.`clamp!`(0.5f, 9.0f)
    a.`-!`
    a.`abs!`
    a.`sqrt!`
    a.`exp!`
    a.`log!`
    a.`sin!`
    a.`cos!`
    a.`tanh!`
    a.`sigmoid!`
    a.`cumsum!`
    a.`**!`(2.0f)
    show("a", a)
  end floatArrayInPlace

  private def floatArrayComparisons(): Unit =
    val a = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val b = Array(2.0f, 2.0f, 1.0f, 5.0f)
    show("a < b", a < b)
    show("a < 2.0f", a < 2.0f)
    show("a <= b", a <= b)
    show("a <= 2.0f", a <= 2.0f)
    show("a > b", a > b)
    show("a > 2.0f", a > 2.0f)
    show("a >= b", a >= b)
    show("a >= 2.0f", a >= 2.0f)
    show("a =:= b", a =:= b)
    show("a =:= 2.0f", a =:= 2.0f)
    show("a !:= b", a !:= b)
    show("a !:= 2.0f", a !:= 2.0f)
    show("a.mask(a > 1.0f)", a.mask(a > 1.0f))
  end floatArrayComparisons

  private def floatArrayStatistics(): Unit =
    val a = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val b = Array(2.0f, 2.0f, 1.0f, 5.0f)
    show("a.sum", a.sum)
    show("a.product", a.product)
    show("a.mean", a.mean)
    show("a.variance", a.variance)
    show("a.variance(VarianceMode.Sample)", a.variance(VarianceMode.Sample))
    show("a.std", a.std)
    show("a.std(VarianceMode.Sample)", a.std(VarianceMode.Sample))
    show("a.meanAndVariance", a.meanAndVariance)
    show("a.max", a.max)
    show("a.min", a.min)
    show("a.argmax", a.argmax)
    show("a.argmin", a.argmin)
    show("a.norm", a.norm)
    show("a.dot(b)", a.dot(b))
    show("a.logSumExp", a.logSumExp)
    show("a.covariance(b)", a.covariance(b))
    show("a.pearsonCorrelationCoefficient(b)", a.pearsonCorrelationCoefficient(b))
    show("a.spearmansRankCorrelation(b)", a.spearmansRankCorrelation(b))
  end floatArrayStatistics

  /** `view` has other strides than a dense array, so it takes the run kernels. */
  private def ndArrayDoubleArithmetic(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val b = NDArray(Array(2.0, 3.0, 2.0, 6.0, 1.0, 5.0), Array(2, 3))
    val view = a.T
    show("a + b", a + b)
    show("a - b", a - b)
    show("a * b", a * b)
    show("a / b", a / b)
    show("a + 2.0", a + 2.0)
    show("2.0 + a", 2.0 + a)
    show("a - 2.0", a - 2.0)
    show("2.0 - a", 2.0 - a)
    show("a * 2.0", a * 2.0)
    show("2.0 * a", 2.0 * a)
    show("a / 2.0", a / 2.0)
    show("2.0 / a", 2.0 / a)
    show("view + b.T.deepCopy", view + b.T.deepCopy)
    show("view - b.T.deepCopy", view - b.T.deepCopy)
    show("view * b.T.deepCopy", view * b.T.deepCopy)
    show("view / b.T.deepCopy", view / b.T.deepCopy)
    show("view + 2.0", view + 2.0)
    show("view - 2.0", view - 2.0)
    show("view * 2.0", view * 2.0)
    show("view / 2.0", view / 2.0)
    show("-a", -a)
    show("a.abs", a.abs)
    show("a ** 2.0", a ** 2.0)
    show("a.maximum(b)", a.maximum(b))
    show("a.minimum(b)", a.minimum(b))
    show("a.clamp(2.0, 4.0)", a.clamp(2.0, 4.0))
  end ndArrayDoubleArithmetic

  private def ndArrayDoubleMaths(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val unit = NDArray(Array(0.1, 0.5, 0.9), Array(3))
    show("a.exp", a.exp)
    show("a.expm1", a.expm1)
    show("a.log", a.log)
    show("a.log10", a.log10)
    show("a.log1p", a.log1p)
    show("a.sqrt", a.sqrt)
    show("a.cbrt", a.cbrt)
    show("a.sin", a.sin)
    show("a.cos", a.cos)
    show("a.tan", a.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("a.atan", a.atan)
    show("a.sinh", a.sinh)
    show("a.cosh", a.cosh)
    show("a.tanh", a.tanh)
    show("a.sigmoid", a.sigmoid)
  end ndArrayDoubleMaths

  private def ndArrayDoubleMathsOfViews(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val view = a.T
    val unit = NDArray(Array(0.1, 0.5, 0.9, 0.3), Array(2, 2)).T
    show("view.exp", view.exp)
    show("view.expm1", view.expm1)
    show("view.log", view.log)
    show("view.log10", view.log10)
    show("view.log1p", view.log1p)
    show("view.sqrt", view.sqrt)
    show("view.cbrt", view.cbrt)
    show("view.sin", view.sin)
    show("view.cos", view.cos)
    show("view.tan", view.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("view.atan", view.atan)
    show("view.sinh", view.sinh)
    show("view.cosh", view.cosh)
    show("view.tanh", view.tanh)
    show("view.sigmoid", view.sigmoid)
    show("-view", -view)
    show("view.abs", view.abs)
  end ndArrayDoubleMathsOfViews

  private def ndArrayDoubleInPlace(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val b = NDArray(Array(2.0, 3.0, 2.0, 6.0, 1.0, 5.0), Array(2, 3))
    a += b
    a -= b
    a *= b
    a /= b
    a += 1.0
    a -= 1.0
    a *= 2.0
    a /= 2.0
    a.`abs!`
    a.`sqrt!`
    a.`log1p!`
    a.`expm1!`
    a.`log!`
    a.`exp!`
    a.`sin!`
    a.`cos!`
    a.`tanh!`
    a.`sigmoid!`
    a.`clamp!`(0.1, 0.9)
    show("a", a)
  end ndArrayDoubleInPlace

  private def ndArrayDoubleComparisons(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val b = NDArray(Array(2.0, 3.0, 2.0, 6.0, 1.0, 5.0), Array(2, 3))
    val view = a.T
    show("a < b", a < b)
    show("a < 2.0", a < 2.0)
    show("view < b.T.deepCopy", view < b.T.deepCopy)
    show("view < 2.0", view < 2.0)
    show("a <= b", a <= b)
    show("a <= 2.0", a <= 2.0)
    show("view <= b.T.deepCopy", view <= b.T.deepCopy)
    show("view <= 2.0", view <= 2.0)
    show("a > b", a > b)
    show("a > 2.0", a > 2.0)
    show("view > b.T.deepCopy", view > b.T.deepCopy)
    show("view > 2.0", view > 2.0)
    show("a >= b", a >= b)
    show("a >= 2.0", a >= 2.0)
    show("view >= b.T.deepCopy", view >= b.T.deepCopy)
    show("view >= 2.0", view >= 2.0)
    show("a =:= b", a =:= b)
    show("a =:= 2.0", a =:= 2.0)
    show("view =:= b.T.deepCopy", view =:= b.T.deepCopy)
    show("view =:= 2.0", view =:= 2.0)
    show("a !:= b", a !:= b)
    show("a !:= 2.0", a !:= 2.0)
    show("view !:= b.T.deepCopy", view !:= b.T.deepCopy)
    show("view !:= 2.0", view !:= 2.0)
  end ndArrayDoubleComparisons

  private def ndArrayDoubleWholeReductions(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val x = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    show("a.sum", a.sum)
    show("a.mean", a.mean)
    show("a.min", a.min)
    show("a.max", a.max)
    show("a.product", a.product)
    show("a.variance", a.variance)
    show("a.std", a.std)
    show("a.norm", a.norm)
    show("a.argmax", a.argmax)
    show("a.argmin", a.argmin)
    show("x.dot(x)", x.dot(x))
    show("(a.T @@ a)", (a.T @@ a))
  end ndArrayDoubleWholeReductions

  private def ndArrayDoubleAxisReductions(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    show("a.sum(0)", a.sum(0))
    show("a.mean(0)", a.mean(0))
    show("a.min(0)", a.min(0))
    show("a.max(0)", a.max(0))
    show("a.product(0)", a.product(0))
    show("a.variance(0)", a.variance(0))
    show("a.std(0)", a.std(0))
    show("a.norm(0)", a.norm(0))
    show("a.argmax(0)", a.argmax(0))
    show("a.argmin(0)", a.argmin(0))
    show("a.sum(1)", a.sum(1))
  end ndArrayDoubleAxisReductions

  /** `view` has other strides than a dense array, so it takes the run kernels. */
  private def ndArrayFloatArithmetic(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val b = NDArray(Array(2.0f, 3.0f, 2.0f, 6.0f, 1.0f, 5.0f), Array(2, 3))
    val view = a.T
    show("a + b", a + b)
    show("a - b", a - b)
    show("a * b", a * b)
    show("a / b", a / b)
    show("a + 2.0f", a + 2.0f)
    show("2.0f + a", 2.0f + a)
    show("a - 2.0f", a - 2.0f)
    show("2.0f - a", 2.0f - a)
    show("a * 2.0f", a * 2.0f)
    show("2.0f * a", 2.0f * a)
    show("a / 2.0f", a / 2.0f)
    show("2.0f / a", 2.0f / a)
    show("view + b.T.deepCopy", view + b.T.deepCopy)
    show("view - b.T.deepCopy", view - b.T.deepCopy)
    show("view * b.T.deepCopy", view * b.T.deepCopy)
    show("view / b.T.deepCopy", view / b.T.deepCopy)
    show("view + 2.0f", view + 2.0f)
    show("view - 2.0f", view - 2.0f)
    show("view * 2.0f", view * 2.0f)
    show("view / 2.0f", view / 2.0f)
    show("-a", -a)
    show("a.abs", a.abs)
    show("a ** 2.0f", a ** 2.0f)
    show("a.maximum(b)", a.maximum(b))
    show("a.minimum(b)", a.minimum(b))
    show("a.clamp(2.0f, 4.0f)", a.clamp(2.0f, 4.0f))
  end ndArrayFloatArithmetic

  private def ndArrayFloatMaths(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val unit = NDArray(Array(0.1f, 0.5f, 0.9f), Array(3))
    show("a.exp", a.exp)
    show("a.expm1", a.expm1)
    show("a.log", a.log)
    show("a.log10", a.log10)
    show("a.log1p", a.log1p)
    show("a.sqrt", a.sqrt)
    show("a.cbrt", a.cbrt)
    show("a.sin", a.sin)
    show("a.cos", a.cos)
    show("a.tan", a.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("a.atan", a.atan)
    show("a.sinh", a.sinh)
    show("a.cosh", a.cosh)
    show("a.tanh", a.tanh)
    show("a.sigmoid", a.sigmoid)
  end ndArrayFloatMaths

  private def ndArrayFloatMathsOfViews(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val view = a.T
    val unit = NDArray(Array(0.1f, 0.5f, 0.9f, 0.3f), Array(2, 2)).T
    show("view.exp", view.exp)
    show("view.expm1", view.expm1)
    show("view.log", view.log)
    show("view.log10", view.log10)
    show("view.log1p", view.log1p)
    show("view.sqrt", view.sqrt)
    show("view.cbrt", view.cbrt)
    show("view.sin", view.sin)
    show("view.cos", view.cos)
    show("view.tan", view.tan)
    show("unit.asin", unit.asin)
    show("unit.acos", unit.acos)
    show("view.atan", view.atan)
    show("view.sinh", view.sinh)
    show("view.cosh", view.cosh)
    show("view.tanh", view.tanh)
    show("view.sigmoid", view.sigmoid)
    show("-view", -view)
    show("view.abs", view.abs)
  end ndArrayFloatMathsOfViews

  private def ndArrayFloatInPlace(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val b = NDArray(Array(2.0f, 3.0f, 2.0f, 6.0f, 1.0f, 5.0f), Array(2, 3))
    a += b
    a -= b
    a *= b
    a /= b
    a += 1.0f
    a -= 1.0f
    a *= 2.0f
    a /= 2.0f
    a.`abs!`
    a.`sqrt!`
    a.`log1p!`
    a.`expm1!`
    a.`log!`
    a.`exp!`
    a.`sin!`
    a.`cos!`
    a.`tanh!`
    a.`sigmoid!`
    a.`clamp!`(0.1f, 0.9f)
    show("a", a)
  end ndArrayFloatInPlace

  private def ndArrayFloatComparisons(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val b = NDArray(Array(2.0f, 3.0f, 2.0f, 6.0f, 1.0f, 5.0f), Array(2, 3))
    val view = a.T
    show("a < b", a < b)
    show("a < 2.0f", a < 2.0f)
    show("view < b.T.deepCopy", view < b.T.deepCopy)
    show("view < 2.0f", view < 2.0f)
    show("a <= b", a <= b)
    show("a <= 2.0f", a <= 2.0f)
    show("view <= b.T.deepCopy", view <= b.T.deepCopy)
    show("view <= 2.0f", view <= 2.0f)
    show("a > b", a > b)
    show("a > 2.0f", a > 2.0f)
    show("view > b.T.deepCopy", view > b.T.deepCopy)
    show("view > 2.0f", view > 2.0f)
    show("a >= b", a >= b)
    show("a >= 2.0f", a >= 2.0f)
    show("view >= b.T.deepCopy", view >= b.T.deepCopy)
    show("view >= 2.0f", view >= 2.0f)
    show("a =:= b", a =:= b)
    show("a =:= 2.0f", a =:= 2.0f)
    show("view =:= b.T.deepCopy", view =:= b.T.deepCopy)
    show("view =:= 2.0f", view =:= 2.0f)
    show("a !:= b", a !:= b)
    show("a !:= 2.0f", a !:= 2.0f)
    show("view !:= b.T.deepCopy", view !:= b.T.deepCopy)
    show("view !:= 2.0f", view !:= 2.0f)
  end ndArrayFloatComparisons

  private def ndArrayFloatWholeReductions(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    val x = NDArray(Array(1.0f, 2.0f, 3.0f), Array(3))
    show("a.sum", a.sum)
    show("a.mean", a.mean)
    show("a.min", a.min)
    show("a.max", a.max)
    show("a.product", a.product)
    show("a.variance", a.variance)
    show("a.std", a.std)
    show("a.norm", a.norm)
    show("a.argmax", a.argmax)
    show("a.argmin", a.argmin)
    show("x.dot(x)", x.dot(x))
    show("(a.T @@ a)", (a.T @@ a))
  end ndArrayFloatWholeReductions

  private def ndArrayFloatAxisReductions(): Unit =
    val a = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    show("a.sum(0)", a.sum(0))
    show("a.mean(0)", a.mean(0))
    show("a.min(0)", a.min(0))
    show("a.max(0)", a.max(0))
    show("a.product(0)", a.product(0))
    show("a.variance(0)", a.variance(0))
    show("a.std(0)", a.std(0))
    show("a.norm(0)", a.norm(0))
    show("a.argmax(0)", a.argmax(0))
    show("a.argmin(0)", a.argmin(0))
    show("a.sum(1)", a.sum(1))
  end ndArrayFloatAxisReductions

  /** `/` rounds towards zero, and all of these wrap on overflow. */
  private def ndArrayIntArithmetic(): Unit =
    val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
    val b = NDArray(Array(2, 3, 2, 6, 1, 5), Array(2, 3))
    val view = a.T
    show("a + b", a + b)
    show("a - b", a - b)
    show("a * b", a * b)
    show("a / b", a / b)
    show("a % b", a % b)
    show("a + 2", a + 2)
    show("a - 2", a - 2)
    show("a * 2", a * 2)
    show("a / 2", a / 2)
    show("a % 2", a % 2)
    show("12 + a", 12 + a)
    show("12 - a", 12 - a)
    show("12 * a", 12 * a)
    show("12 / a", 12 / a)
    show("view + b.T.deepCopy", view + b.T.deepCopy)
    show("view - b.T.deepCopy", view - b.T.deepCopy)
    show("view * b.T.deepCopy", view * b.T.deepCopy)
    show("view / b.T.deepCopy", view / b.T.deepCopy)
    show("view % b.T.deepCopy", view % b.T.deepCopy)
    show("view + 2", view + 2)
    show("view - 2", view - 2)
    show("view * 2", view * 2)
    show("view / 2", view / 2)
    show("view % 2", view % 2)
    show("a.neg", a.neg)
    show("a.abs", a.abs)
    show("view.neg", view.neg)
    show("view.abs", view.abs)
  end ndArrayIntArithmetic

  private def ndArrayIntInPlace(): Unit =
    val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
    val b = NDArray(Array(2, 3, 2, 6, 1, 5), Array(2, 3))
    a += b
    a -= b
    a *= b
    a += 1
    a -= 1
    a *= 2
    a += b.T.deepCopy.T
    show("a", a)
  end ndArrayIntInPlace

  private def ndArrayIntComparisons(): Unit =
    val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
    val b = NDArray(Array(2, 3, 2, 6, 1, 5), Array(2, 3))
    val view = a.T
    show("a < b", a < b)
    show("a < 2", a < 2)
    show("view < b.T.deepCopy", view < b.T.deepCopy)
    show("view < 2", view < 2)
    show("a <= b", a <= b)
    show("a <= 2", a <= 2)
    show("view <= b.T.deepCopy", view <= b.T.deepCopy)
    show("view <= 2", view <= 2)
    show("a > b", a > b)
    show("a > 2", a > 2)
    show("view > b.T.deepCopy", view > b.T.deepCopy)
    show("view > 2", view > 2)
    show("a >= b", a >= b)
    show("a >= 2", a >= 2)
    show("view >= b.T.deepCopy", view >= b.T.deepCopy)
    show("view >= 2", view >= 2)
    show("a =:= b", a =:= b)
    show("a =:= 2", a =:= 2)
    show("view =:= b.T.deepCopy", view =:= b.T.deepCopy)
    show("view =:= 2", view =:= 2)
    show("a !:= b", a !:= b)
    show("a !:= 2", a !:= 2)
    show("view !:= b.T.deepCopy", view !:= b.T.deepCopy)
    show("view !:= 2", view !:= 2)
  end ndArrayIntComparisons

  private def ndArrayIntReductions(): Unit =
    val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
    show("a.sum", a.sum)
    show("a.mean", a.mean)
    show("a.min", a.min)
    show("a.max", a.max)
    show("a.product", a.product)
    show("a.argmax", a.argmax)
    show("a.argmin", a.argmin)
    show("a.sum(0)", a.sum(0))
    show("a.mean(0)", a.mean(0))
    show("a.min(0)", a.min(0))
    show("a.max(0)", a.max(0))
    show("a.product(0)", a.product(0))
    show("a.argmax(0)", a.argmax(0))
    show("a.argmin(0)", a.argmin(0))
  end ndArrayIntReductions

  private def ndArrayBooleanOps(): Unit =
    val p = NDArray(Array(true, false, true, false), Array(2, 2))
    val q = NDArray(Array(true, true, false, false), Array(2, 2))
    show("p && q", p && q)
    show("p || q", p || q)
    show("p.T && q", p.T && q)
    show("p.T || q", p.T || q)
    show("p.not", p.not)
    show("p.T.not", p.T.not)
    show("p.any", p.any)
    show("p.all", p.all)
    show("p.countTrue", p.countTrue)
    show("p.any(0)", p.any(0))
    show("p.all(0)", p.all(0))
    show("p.countTrue(0)", p.countTrue(0))
    p.`not!`
    show("p", p)
  end ndArrayBooleanOps

  /** The forms that take a number are `inline`, so a call is the only way the audit sees them. */
  private def ndArrayWhere(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val i = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
    val f = NDArray(Array(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f), Array(2, 3))
    show("where(a > 2.0, a, -a)", where(a > 2.0, a, -a))
    show("where(a > 2.0, 0.0, a)", where(a > 2.0, 0.0, a))
    show("where(i > 2, i, i.neg)", where(i > 2, i, i.neg))
    show("where(f > 2.0f, f, -f)", where(f > 2.0f, f, -f))
  end ndArrayWhere

  private def ndArrayWhereNumbers(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    show("where(a > 2.0, a, 0.0)", where(a > 2.0, a, 0.0))
    show("where(a > 2.0, 1.0, -1.0)", where(a > 2.0, 1.0, -1.0))
  end ndArrayWhereNumbers

  private def ndArrayMasks(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    show("a(a > 2.0)", a(a > 2.0))
    a(a > 5.0) = 0.0
    a(a > 4.0) = NDArray(Array(9.0), Array(1))
    a(a > 2.0) += 1.0
    show("a", a)
  end ndArrayMasks

  private def ndArrayShapes(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    show("a.T", a.T)
    show("a.transpose(Array(1, 0))", a.transpose(Array(1, 0)))
    show("a.reshape(Array(3, 2))", a.reshape(Array(3, 2)))
    show("a.flatten", a.flatten)
    show("a.unsqueeze(0)", a.unsqueeze(0))
    show("a.unsqueeze(0).squeeze", a.unsqueeze(0).squeeze)
    show("a.unsqueeze(0).squeeze(0)", a.unsqueeze(0).squeeze(0))
    show("a.expandDims(1)", a.expandDims(1))
    show("a.slice(1, 0, 2)", a.slice(1, 0, 2))
    show("a(::, 1 until 3)", a(::, 1 until 3))
    show("a(0 to 0, ::)", a(0 to 0, ::))
    show("a(Array(1, 0), ::)", a(Array(1, 0), ::))
    show("a.toMatrix", a.toMatrix)
    show("a.deepCopy", a.deepCopy)
    show("a.layout", a.layout)
    show(
      "NDArray(Array(1.0, 2.0), Array(2)).gather(Array(1, 1))",
      NDArray(Array(1.0, 2.0), Array(2)).gather(Array(1, 1))
    )
  end ndArrayShapes

  private def ndArrayElements(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    show("a(1, 2)", a(1, 2))
    show("a.at(Array(1, 2))", a.at(Array(1, 2)))
    a(0, 1) = 7.0
    a.setAt(Array(1, 1), 8.0)
    a(Array(0), ::) = NDArray(Array(1.0, 2.0, 3.0), Array(1, 3))
    show("a", a)
  end ndArrayElements

  private def ndArrayConstruction(): Unit =
    show("NDArray.zeros[Double](Array(2, 2))", NDArray.zeros[Double](Array(2, 2)))
    show("NDArray.ones[Int](Array(2, 2))", NDArray.ones[Int](Array(2, 2)))
    show("NDArray.fill(Array(2, 2), 7.0)", NDArray.fill(Array(2, 2), 7.0))
    show("NDArray.fromArray(Array(1.0, 2.0))", NDArray.fromArray(Array(1.0, 2.0)))
    show("NDArray.scalar(3.0)", NDArray.scalar(3.0))
  end ndArrayConstruction

  private def ndArrayBroadcast(): Unit =
    val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
    val perColumn = NDArray(Array(10.0, 20.0, 30.0), Array(3))
    show("a + perColumn.broadcastTo(a.shape)", a + perColumn.broadcastTo(a.shape))
    show("broadcastShape(Array(2, 3), Array(3))", broadcastShape(Array(2, 3), Array(3)))
    show("broadcastPair(a, perColumn)._2", broadcastPair(a, perColumn)._2)
  end ndArrayBroadcast

  private def matrixDoubleArithmetic(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    val n = Matrix.fromRows(Array(2.0, 1.0), Array(1.0, 3.0))
    show("m + n", m + n)
    show("m - n", m - n)
    show("m * n", m * n)
    show("m / n", m / n)
    show("m +:+ n", m +:+ n)
    show("m -:- n", m -:- n)
    show("m.hadamard(n)", m.hadamard(n))
    show("m /:/ n", m /:/ n)
    show("m + 2.0", m + 2.0)
    show("m - 2.0", m - 2.0)
    show("m * 2.0", m * 2.0)
    show("m / 2.0", m / 2.0)
    show("2.0 * m", 2.0 * m)
    show("-m", -m)
    show("m.abs", m.abs)
    show("m ** 2.0", m ** 2.0)
    show("m.maximum(n)", m.maximum(n))
    show("m.minimum(n)", m.minimum(n))
    show("m.clamp(2.0, 3.0)", m.clamp(2.0, 3.0))
  end matrixDoubleArithmetic

  private def matrixDoubleInPlace(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    val n = Matrix.fromRows(Array(2.0, 1.0), Array(1.0, 3.0))
    m += n
    m -= n
    m *= n
    m /= n
    m += 2.0
    m -= 2.0
    m *= 2.0
    m /= 2.0
    m += Array(1.0, 2.0)
    m.`abs!`
    m.`sqrt!`
    m.`exp!`
    m.`log!`
    m.`sin!`
    m.`cos!`
    show("m", m)
  end matrixDoubleInPlace

  private def matrixDoubleMaths(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    show("m.exp", m.exp)
    show("m.log", m.log)
    show("m.sqrt", m.sqrt)
    show("m.sin", m.sin)
    show("m.cos", m.cos)
    show("m.tan", m.tan)
    show("m.tanh", m.tanh)
    show("m.sigmoid", m.sigmoid)
  end matrixDoubleMaths

  private def matrixDoubleComparisons(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    val n = Matrix.fromRows(Array(2.0, 1.0), Array(1.0, 3.0))
    show("m < 2.0", m < 2.0)
    show("m <= 2.0", m <= 2.0)
    show("m > 2.0", m > 2.0)
    show("m >= 2.0", m >= 2.0)
    show("m > n", m > n)
    show("m =:= n", m =:= n)
    show("m *:* (m > 2.0)", m *:* (m > 2.0))
  end matrixDoubleComparisons

  private def matrixDoubleReductions(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    show("m.sum", m.sum)
    show("m.mean", m.mean)
    show("m.max", m.max)
    show("m.min", m.min)
    show("m.product", m.product)
    show("m.variance", m.variance)
    show("m.std", m.std)
    show("m.norm", m.norm)
    show("m.argmax", m.argmax)
    show("m.argmin", m.argmin)
    show("m.trace", m.trace)
    show("m.sum(0)", m.sum(0))
    show("m.mean(0)", m.mean(0))
    show("m.max(0)", m.max(0))
    show("m.min(0)", m.min(0))
    show("m.product(0)", m.product(0))
    show("m.variance(0)", m.variance(0))
    show("m.std(0)", m.std(0))
    show("m.norm(0)", m.norm(0))
    show("m.argmax(0)", m.argmax(0))
    show("m.argmin(0)", m.argmin(0))
  end matrixDoubleReductions

  private def matrixDoubleLinearAlgebra(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    val n = Matrix.fromRows(Array(2.0, 1.0), Array(1.0, 3.0))
    val v = Array(1.0, 2.0)
    show("m @@ n", m @@ n)
    show("m * v", m * v)
    show("m.det", m.det)
    show("m.inv", m.inv)
    show("solve(m, n)", solve(m, n))
    show("solve(m, v)", solve(m, v))
    show("pinv(m)", pinv(m))
    show("rank(m)", rank(m))
    show("eig(m)", eig(m))
    show("cholesky(n)", cholesky(n))
    show("lu(m)", lu(m))
    show("qr(m)", qr(m))
    show("svd(m)", svd(m))
  end matrixDoubleLinearAlgebra

  private def matrixFloatArithmetic(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    val n = Matrix.fromRows(Array(2.0f, 1.0f), Array(1.0f, 3.0f))
    show("m + n", m + n)
    show("m - n", m - n)
    show("m * n", m * n)
    show("m / n", m / n)
    show("m +:+ n", m +:+ n)
    show("m -:- n", m -:- n)
    show("m.hadamard(n)", m.hadamard(n))
    show("m /:/ n", m /:/ n)
    show("m + 2.0f", m + 2.0f)
    show("m - 2.0f", m - 2.0f)
    show("m * 2.0f", m * 2.0f)
    show("m / 2.0f", m / 2.0f)
    show("2.0f * m", 2.0f * m)
    show("-m", -m)
    show("m.abs", m.abs)
    show("m ** 2.0f", m ** 2.0f)
    show("m.maximum(n)", m.maximum(n))
    show("m.minimum(n)", m.minimum(n))
    show("m.clamp(2.0f, 3.0f)", m.clamp(2.0f, 3.0f))
  end matrixFloatArithmetic

  private def matrixFloatInPlace(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    val n = Matrix.fromRows(Array(2.0f, 1.0f), Array(1.0f, 3.0f))
    m += n
    m -= n
    m *= n
    m /= n
    m += 2.0f
    m -= 2.0f
    m *= 2.0f
    m /= 2.0f
    m += Array(1.0f, 2.0f)
    m.`abs!`
    m.`sqrt!`
    m.`exp!`
    m.`log!`
    m.`sin!`
    m.`cos!`
    show("m", m)
  end matrixFloatInPlace

  private def matrixFloatMaths(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    show("m.exp", m.exp)
    show("m.log", m.log)
    show("m.sqrt", m.sqrt)
    show("m.sin", m.sin)
    show("m.cos", m.cos)
    show("m.tan", m.tan)
    show("m.tanh", m.tanh)
    show("m.sigmoid", m.sigmoid)
  end matrixFloatMaths

  private def matrixFloatComparisons(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    val n = Matrix.fromRows(Array(2.0f, 1.0f), Array(1.0f, 3.0f))
    show("m < 2.0f", m < 2.0f)
    show("m <= 2.0f", m <= 2.0f)
    show("m > 2.0f", m > 2.0f)
    show("m >= 2.0f", m >= 2.0f)
    show("m > n", m > n)
    show("m =:= n", m =:= n)
    show("m *:* (m > 2.0f)", m *:* (m > 2.0f))
  end matrixFloatComparisons

  private def matrixFloatReductions(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    show("m.sum", m.sum)
    show("m.mean", m.mean)
    show("m.max", m.max)
    show("m.min", m.min)
    show("m.product", m.product)
    show("m.variance", m.variance)
    show("m.std", m.std)
    show("m.norm", m.norm)
    show("m.argmax", m.argmax)
    show("m.argmin", m.argmin)
    show("m.trace", m.trace)
    show("m.sum(0)", m.sum(0))
    show("m.mean(0)", m.mean(0))
    show("m.max(0)", m.max(0))
    show("m.min(0)", m.min(0))
    show("m.product(0)", m.product(0))
    show("m.variance(0)", m.variance(0))
    show("m.std(0)", m.std(0))
    show("m.norm(0)", m.norm(0))
    show("m.argmax(0)", m.argmax(0))
    show("m.argmin(0)", m.argmin(0))
  end matrixFloatReductions

  private def matrixFloatLinearAlgebra(): Unit =
    val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
    val n = Matrix.fromRows(Array(2.0f, 1.0f), Array(1.0f, 3.0f))
    val v = Array(1.0f, 2.0f)
    show("m @@ n", m @@ n)
    show("m * v", m * v)
    show("m.det", m.det)
    show("m.inv", m.inv)
    show("solve(m, n)", solve(m, n))
    show("solve(m, v)", solve(m, v))
    show("pinv(m)", pinv(m))
    show("rank(m)", rank(m))
    show("eig(m)", eig(m))
    show("cholesky(n)", cholesky(n))
    show("lu(m)", lu(m))
    show("qr(m)", qr(m))
    show("svd(m)", svd(m))
  end matrixFloatLinearAlgebra

  private def matrixIntArithmetic(): Unit =
    val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
    val n = Matrix.fromRows(Array(2, 1), Array(1, 3))
    show("m + n", m + n)
    show("m - n", m - n)
    show("m * n", m * n)
    show("m +:+ n", m +:+ n)
    show("m -:- n", m -:- n)
    show("m.hadamard(n)", m.hadamard(n))
    show("m + 2", m + 2)
    show("m - 2", m - 2)
    show("m * 2", m * 2)
    show("2 + m", 2 + m)
    show("2 - m", 2 - m)
    show("2 * m", 2 * m)
    show("-m", -m)
    show("m @@ n", m @@ n)
    show("m.T @@ n", m.T @@ n)
    show("m *:* (m > 2)", m *:* (m > 2))
  end matrixIntArithmetic

  private def matrixIntInPlace(): Unit =
    val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
    val n = Matrix.fromRows(Array(2, 1), Array(1, 3))
    val c = Matrix.zeros[Int]((2, 2))
    m += n
    m -= n
    m *= n
    m += 1
    m -= 1
    m *= 2
    m.`matmulInPlace!`(n, c, 1, 0)
    show("c", c)
  end matrixIntInPlace

  private def matrixIntReductions(): Unit =
    val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
    show("m < 2", m < 2)
    show("m <= 2", m <= 2)
    show("m > 2", m > 2)
    show("m >= 2", m >= 2)
    show("m.sum", m.sum)
    show("m.max", m.max)
    show("m.min", m.min)
    show("m.product", m.product)
    show("m.sum(0)", m.sum(0))
    show("m.max(0)", m.max(0))
    show("m.min(0)", m.min(0))
    show("m.product(0)", m.product(0))
  end matrixIntReductions

  /** Large enough for the packed SIMD kernel: small products take a plain loop. */
  private def matrixIntMatmul(): Unit =
    val m = Matrix.randInt(12, 12)
    show("m @@ m", m @@ m)
  end matrixIntMatmul

  private def matrixBooleanOps(): Unit =
    val p = Matrix.fromRows(Array(true, false), Array(true, false))
    val q = Matrix.fromRows(Array(true, true), Array(false, false))
    show("p && q", p && q)
    show("p || q", p || q)
    show("p.not", p.not)
    show("p.any", p.any)
    show("p.allTrue", p.allTrue)
    show("p.trues", p.trues)
    p.`not!`
    show("p", p)
  end matrixBooleanOps

  private def matrixBuilding(): Unit =
    val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
    show("Matrix.fromColumns(Array(1.0, 2.0), Array(3.0, 4.0))", Matrix.fromColumns(Array(1.0, 2.0), Array(3.0, 4.0)))
    show("Matrix.createDiagonal(Array(1.0, 2.0))", Matrix.createDiagonal(Array(1.0, 2.0)))
    show("m.horzcat(m)", m.horzcat(m))
    show("m.vertcat(m)", m.vertcat(m))
    show("Matrix.tile(m, 2, 2)", Matrix.tile(m, 2, 2))
    show("m.toNDArray", m.toNDArray)
    show("m.deepCopy", m.deepCopy)
    show("m.diag", m.diag)
    show("m(Array(1, 0), ::)", m(Array(1, 0), ::))
    show("linspace(1, 3, 5)", linspace(1, 3, 5))
  end matrixBuilding

  private def intArrayOps(): Unit =
    val a = Array(1, 2, 3, 4)
    val b = Array(2, 2, 1, 5)
    show("a < 2", a < 2)
    show("a <= 2", a <= 2)
    show("a > 2", a > 2)
    show("a >= 2", a >= 2)
    show("a =:= 2", a =:= 2)
    show("a !:= 2", a !:= 2)
    show("a.gather(Array(2, 0))", a.gather(Array(2, 0)))
    show("a.mask(a > 1)", a.mask(a > 1))
    show("a.contiguous", a.contiguous)
    a += b
    a -= b
    a -= 1
    show("a", a)
  end intArrayOps

  private def longAndBooleanArrays(): Unit =
    val l = Array(1L, 2L, 3L)
    val p = Array(true, false, true)
    show("l.sumSIMD", l.sumSIMD)
    p.`not!`
    show("p", p)
  end longAndBooleanArrays

  /** Prints one result. Not `inline`, and it takes `Any`, so that a line above costs little more than the operation. */
  private def show(operation: String, result: Any): Unit =
    val text = result match
      case a: NDArray[?] => s"${scala.runtime.ScalaRunTime.stringOf(a.data)}, shape ${a.shape.mkString("x")}"
      case m: Matrix[?]  => s"${scala.runtime.ScalaRunTime.stringOf(m.raw)}, shape ${m.shape}"
      case other         => scala.runtime.ScalaRunTime.stringOf(other)
    println(s"$operation = $text")
  end show

end CheatsheetTest
