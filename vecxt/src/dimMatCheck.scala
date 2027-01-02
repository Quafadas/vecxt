package vecxt

import vecxt.annotations.Thin
import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.MatrixInstance.*
import vecxt.matrix.*

/** Checks that the matrix product `a @@ b` is defined: `a` needs as many columns as `b` has rows.
  *
  * This and the other checks in this file are used inside the library. They are not part of `vecxt.all`, but the
  * exceptions they throw reach the user, and are in the package `vecxt`.
  *
  * {{{
  * val a = Matrix.zeros[Double]((2, 3))
  * vecxt.dimMatCheck(a, Matrix.zeros[Double]((3, 4)))
  * vecxt.dimMatCheck(a, Matrix.zeros[Double]((2, 3))) // throws MatrixDimensionMismatch
  * }}}
  */
object dimMatCheck:
  /** Throws [[MatrixDimensionMismatch]] unless `a.cols == b.rows`. */
  def apply(a: Matrix[?], b: Matrix[?]): Unit =
    if a.cols != b.rows then throw MatrixDimensionMismatch(a.rows, a.cols, b.rows, b.cols)
end dimMatCheck

/** Checks that two matrices have the same shape, as elementwise operations need. There is no broadcasting between
  * matrices.
  *
  * {{{
  * val a = Matrix.zeros[Double]((2, 3))
  * vecxt.sameDimMatCheck(a, Matrix.ones[Double]((2, 3)))
  * vecxt.sameDimMatCheck(a, a.T) // throws MatrixDimensionMismatch
  * }}}
  */
object sameDimMatCheck:
  /** Throws [[MatrixDimensionMismatch]] unless both dimensions agree. The layouts may differ. */
  def apply(a: Matrix[?], b: Matrix[?]): Unit =
    if !(a.cols == b.cols && a.rows == b.rows) then throw MatrixDimensionMismatch(a.rows, a.cols, b.rows, b.cols)
end sameDimMatCheck

/** Validates the output matrix `c` of a `matmulInPlace!` call: it must be shaped exactly `(m.rows, b.cols)` and dense
  * column-major. `matmulInPlace!` hardcodes `ldc = m.rows` and always writes (and, when `beta != 0`, reads) `c`
  * assuming that layout, so a wrongly-shaped or non-dense-column-major `c` would otherwise be corrupted or misread
  * silently instead of failing loudly. `matmul`/`@@` always build a conforming `c` themselves, so this only bites
  * direct callers of the in-place API.
  *
  * {{{
  * val m = Matrix.zeros[Double]((2, 3))
  * val b = Matrix.zeros[Double]((3, 4))
  * vecxt.matmulOutputCheck(m, b, Matrix.zeros[Double]((2, 4)))
  * vecxt.matmulOutputCheck(m, b, Matrix.zeros[Double]((4, 2))) // throws MatrixDimensionMismatch
  * vecxt.matmulOutputCheck(m, b, Matrix.zeros[Double]((4, 2)).T) // throws UnsupportedLayoutException
  * }}}
  *
  * It does not check that `m` and `b` themselves fit together, which is for [[dimMatCheck]].
  */
object matmulOutputCheck:
  /** Throws [[MatrixDimensionMismatch]] if `c` has the wrong shape, or [[UnsupportedLayoutException]] if it is not
    * dense column-major.
    */
  def apply(m: Matrix[?], b: Matrix[?], c: Matrix[?]): Unit =
    if !(c.rows == m.rows && c.cols == b.cols) then throw MatrixDimensionMismatch(m.rows, b.cols, c.rows, c.cols)
    end if
    if !c.isDenseColMajor then
      throw UnsupportedLayoutException(
        s"matmulInPlace! requires a dense column-major output matrix `c`, but got layout: ${c.layoutString}"
      )
    end if
  end apply
end matmulOutputCheck

/** Whether a single BLAS leading dimension can describe `m`.
  *
  * {{{
  * val m = Matrix.zeros[Double]((4, 4))
  * vecxt.blasLeadingDimensionCheck(m(1 to 2, 1 to 3)) // => true
  * vecxt.blasLeadingDimensionCheck(m.T) // => true
  * vecxt.blasLeadingDimensionCheck(m(0 to 2 by 2, ::)) // => false
  * }}}
  *
  * BLAS addresses a matrix as one block in which one axis is contiguous and the other advances by a constant `lda` —
  * `a(offset + p + q * lda)`. So an operand is expressible exactly when one of its strides is `1` *and* the other is a
  * valid leading dimension for the extent BLAS will check it against.
  *
  * The second half is the part that is easy to drop, and dropping it is not harmless. `lda` must be at least the
  * block's row count or the routine rejects the call, and layouts satisfying `stride == 1` while failing it do occur: a
  * broadcast column has `colStride == 0`, repeating one column across the matrix, which no leading dimension expresses.
  * Guarding on `stride == 1` alone therefore lets a broadcast operand through to BLAS with `lda = 0`.
  *
  * Which extent applies follows from which stride is unit, because that also decides the transpose flag: an operand
  * with `rowStride == 1` is passed untransposed and its block has `rows` rows, so `colStride` must be at least `rows`;
  * one with `colStride == 1` is passed transposed, its block has `cols` rows, so `rowStride` must be at least `cols`.
  *
  * Callers that need to know *which* of the two cases holds — to pick the transpose flag and `lda` — should test the
  * halves directly rather than call this, or use [[blasIsColumnMajor]]; this is for the guard that decides whether BLAS
  * can be used at all.
  */
object blasLeadingDimensionCheck:
  /** True if `m` can be passed to BLAS without copying it. `m.offset` still has to be passed along. */
  def apply(m: Matrix[?]): Boolean =
    (m.rowStride == 1 && m.colStride >= m.rows) || (m.colStride == 1 && m.rowStride >= m.cols)
end blasLeadingDimensionCheck

/** `m` itself if BLAS can address it, else a dense copy. Every second row, reversed columns and broadcasts need one.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2), Array(3, 4), Array(5, 6))
  * vecxt.blasAddressable(m.T).raw eq m.raw // => true
  * val everySecondRow = m(0 to 2 by 2, ::)
  * vecxt.blasAddressable(everySecondRow).raw // => [1, 5, 2, 6]
  * }}}
  *
  * Since the result may share memory with `m`, use it only for operands that BLAS reads.
  */
object blasAddressable:
  /** Returns `m`, or a dense column-major copy of it if [[blasLeadingDimensionCheck]] is false. */
  def apply[A: ClassTag](m: Matrix[A]): Matrix[A] = if blasLeadingDimensionCheck(m) then m else m.deepCopy
end blasAddressable

/** Which half of [[blasLeadingDimensionCheck]] holds: true to pass `m` to BLAS untransposed with `lda = colStride`,
  * false to pass it transposed with `lda = rowStride`.
  *
  * `rowStride == 1` alone does not decide it. A row-major n x 1 matrix has both strides equal to 1, and is only valid
  * transposed: untransposed, its `lda` of 1 is smaller than its n rows and BLAS rejects the call.
  *
  * {{{
  * val m = Matrix.zeros[Double]((2, 3))
  * vecxt.blasIsColumnMajor(m) // => true
  * vecxt.blasIsColumnMajor(m.T) // => false
  * vecxt.blasIsColumnMajor(Matrix.zeros[Double]((1, 3)).T) // => false
  * }}}
  *
  * Precondition: [[blasLeadingDimensionCheck]] is true. This does not check it, and false would otherwise mean nothing.
  */
object blasIsColumnMajor:
  /** True to pass `m` untransposed, false to pass it transposed. */
  def apply(m: Matrix[?]): Boolean = m.rowStride == 1 && m.colStride >= m.rows
end blasIsColumnMajor

/** If this is true, then we can use the same memory layout for element-wise operations: element `i` of one raw array is
  * at the same position in its matrix as element `i` of the other.
  *
  * Precondition: the two have the same shape, which [[sameDimMatCheck]] tests. This does not compare the shapes.
  *
  * {{{
  * val a = Matrix.zeros[Double]((2, 3))
  * val sameLayout = vecxt.sameDenseElementWiseMemoryLayoutCheck
  * sameLayout(a, Matrix.zeros[Boolean]((2, 3))) // => true
  * sameLayout(a, Matrix.zeros[Double]((3, 2)).T) // => false
  * sameLayout(a(::, 0 to 1), a(::, 0 to 1)) // => false
  * }}}
  */
object sameDenseElementWiseMemoryLayoutCheck:
  /** True if both matrices are dense in the same order and fill their arrays exactly. */
  def apply[A, B](a: Matrix[A], b: Matrix[B]): Boolean =
    a.layout.sameElementOrderAs(b.layout)
end sameDenseElementWiseMemoryLayoutCheck

/** Checks that a matrix can be changed in place: that no two of its rows, and no two of its columns, are the same
  * storage. They are if a stride is zero and there is more than one row or column along it, as in a broadcast.
  *
  * Such a change has no useful meaning. `m += 1.0` would add 1 to an element once for each time that it is repeated, or
  * once for each SIMD vector that holds it. NumPy makes such arrays read-only for the same reason.
  *
  * {{{
  * val m = Matrix(Array(1.0, 2.0), 8, 2, 0, 1, 0) // one row, 8 times
  * vecxt.inPlaceMatCheck(m) // throws UnsupportedLayoutException
  * vecxt.inPlaceMatCheck(m.deepCopy)
  * vecxt.inPlaceMatCheck(Matrix(Array(1.0, 2.0), 1, 2, 0, 1, 0)) // one row, so nothing is repeated
  * }}}
  *
  * The in-place methods which change a whole matrix, row or column call it. Setting one element, as in `m(0, 0) = 1.0`,
  * does not.
  *
  * Caveat: it only looks for a zero stride. Other strides can also overlap, as in `Matrix(raw, 3, 3, 1, 1, 0)`, and
  * those are not detected.
  */
object inPlaceMatCheck:
  /** Throws [[UnsupportedLayoutException]] if `m` repeats a row or a column. An empty matrix is allowed. */
  def apply(m: Matrix[?]): Unit =
    if (m.rowStride == 0 && m.rows > 1 && m.cols > 0) || (m.colStride == 0 && m.cols > 1 && m.rows > 0) then fail(m)

  // Apart from the check, so that the check stays small enough to inline.
  private def fail(m: Matrix[?]): Nothing =
    throw UnsupportedLayoutException(
      s"Cannot change a broadcast matrix in place, as its elements share storage. Use deepCopy first. Got layout: ${m.layoutString}"
    )
end inPlaceMatCheck

/** Checks that a position is inside a matrix. `m(row, col)` and `m(row, col) = x` both call it, so its message says
  * "Tried to update" for a read too.
  *
  * {{{
  * val m = Matrix.zeros[Double]((2, 3))
  * vecxt.indexCheckMat(m, (1, 2))
  * vecxt.indexCheckMat(m, (2, 0)) // throws IndexOutOfBoundsException
  * vecxt.indexCheckMat(m, (0, -1)) // throws IndexOutOfBoundsException
  * }}}
  *
  * The versions for a specific element type do the same as the general one.
  */
object indexCheckMat:

  /** Throws `IndexOutOfBoundsException` unless `row` and `col` are inside `a`.
    *
    * The form to use for a single element: a tuple of the position would box both numbers, for every element read.
    */
  @Thin
  def apply(a: Matrix[?], row: Int, col: Int): Unit =
    if row < 0 || col < 0 || row >= a.rows || col >= a.cols then outside(a, row, col)

  // Apart from the check, so that the check is small enough to be inlined anywhere. It returns `Unit`, not `Nothing`,
  // because a call that returns `Nothing` adds a throw to the caller, which puts the check over the limit.
  private def outside(a: Matrix[?], row: Int, col: Int): Unit =
    throw java.lang.IndexOutOfBoundsException(
      s"Tried to update a ${a.rows} x ${a.cols} matrix at $row, $col, which is not valid. Please check your indexing."
    )

  /** Throws `IndexOutOfBoundsException` unless `dim`, as `(row, col)`, is inside `a`. */
  def apply(a: Matrix[?], dim: RowCol): Unit =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  /** The check for a `Matrix[Double]`. */
  @targetName("indexCheckMatInDouble")
  def apply(a: Matrix[Double], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  /** The check for a `Matrix[Float]`. */
  @targetName("indexCheckMatInFloat")
  def apply(a: Matrix[Float], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  /** The check for a `Matrix[Int]`. */
  @targetName("indexCheckMatInInt")
  def apply(a: Matrix[Int], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  /** The check for a `Matrix[Long]`. */
  @targetName("indexCheckMatInLong")
  def apply(a: Matrix[Long], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )
end indexCheckMat

/** Checks that an array has exactly the elements that a dense matrix needs. An empty matrix is allowed.
  *
  * {{{
  * vecxt.dimMatInstantiateCheck(Array(1, 2, 3, 4, 5, 6), (2, 3))
  * vecxt.dimMatInstantiateCheck(Array(1, 2, 3, 4, 5, 6), (2, 2)) // throws InvalidMatrix
  * vecxt.dimMatInstantiateCheck(Array(1, 2, 3, 4, 5, 6), (-2, -3)) // throws InvalidMatrix
  * vecxt.dimMatInstantiateCheck(Array.empty[Int], (65536, 65536)) // throws InvalidMatrix
  * }}}
  */
object dimMatInstantiateCheck:
  /** Throws [[InvalidMatrix]] if a dimension is negative, or if `rows * cols` is not the length of `raw`. */
  def apply[A](raw: Array[A], dim: RowCol) =
    val len = genericArray.length(raw)
    if dim._1 < 0 || dim._2 < 0 || dim._1.toLong * dim._2 != len // Int would wrap
    then throw InvalidMatrix(dim._1, dim._2, len)
    end if
  end apply
end dimMatInstantiateCheck

/** Checks that a matrix has at least one element, as the LAPACK decompositions need.
  *
  * {{{
  * vecxt.nonEmptyMatCheck(Matrix.zeros[Double]((1, 1)))
  * vecxt.nonEmptyMatCheck(Matrix.zeros[Double]((0, 3))) // throws MatrixEmptyException
  * }}}
  */
object nonEmptyMatCheck:
  /** Throws [[MatrixEmptyException]] if `mat` has no rows or no columns. */
  def apply(mat: Matrix[?]): Unit =
    if mat.cols == 0 || mat.rows == 0 then throw MatrixEmptyException()
end nonEmptyMatCheck

/** Checks that a matrix is square. An empty 0 x 0 matrix is.
  *
  * {{{
  * vecxt.squareMatCheck(Matrix.zeros[Double]((2, 2)))
  * vecxt.squareMatCheck(Matrix.zeros[Double]((2, 3))) // throws MatrixNotSquareException
  * }}}
  */
object squareMatCheck:
  /** Throws [[MatrixNotSquareException]] if `mat` has different numbers of rows and columns. */
  def apply(mat: Matrix[?]): Unit =
    if mat.rows != mat.cols then throw MatrixNotSquareException(mat.rows, mat.cols)
end squareMatCheck

/** Throws `IllegalArgumentException` if an element is NaN or infinite. Only elements of `mat` itself are looked at, not
  * the others that `raw` holds if `mat` is a view.
  */
private[vecxt] object finiteMatCheck:
  def apply(mat: Matrix[Double]): Unit =
    var i = 0
    while i < mat.rows do
      var j = 0
      while j < mat.cols do
        if !java.lang.Double.isFinite(mat(i, j)) then fail(i, j, mat(i, j))
        end if
        j += 1
      end while
      i += 1
    end while
  end apply

  @targetName("floatFiniteMatCheck")
  def apply(mat: Matrix[Float]): Unit =
    var i = 0
    while i < mat.rows do
      var j = 0
      while j < mat.cols do
        if !java.lang.Float.isFinite(mat(i, j)) then fail(i, j, mat(i, j))
        end if
        j += 1
      end while
      i += 1
    end while
  end apply

  private def fail(i: Int, j: Int, value: Double): Nothing =
    throw new IllegalArgumentException(s"Matrix must be finite, but has mat($i, $j) = $value")
end finiteMatCheck

/** Checks that a matrix is square, and symmetric up to rounding.
  *
  * {{{
  * vecxt.symmetricMatCheck(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 5.0)))
  * vecxt.symmetricMatCheck(Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 5.0))) // throws MatrixNotSymmetricException
  * }}}
  *
  * The tolerance is relative: `mat(i, j)` and `mat(j, i)` may differ by less than `tol` times the largest of
  * `|mat(i, j)|`, `|mat(j, i)|` and `sqrt(|mat(i, i) * mat(j, j)|)`. So the result does not depend on the scale of the
  * matrix, nor on the units of its separate variables. The diagonal takes part because the rounding error in a computed
  * covariance is proportional to it: two variables that are uncorrelated have a covariance that is only noise, and its
  * mirrored elements need not even have the same sign.
  *
  * NaN is not equal to anything, so an off-diagonal NaN is reported as not symmetric. So is an infinity, unless the
  * mirrored element is the same infinity.
  *
  * {{{
  * val nan = Matrix.fromRows(Array(1.0, Double.NaN), Array(5.0, 1.0))
  * vecxt.symmetricMatCheck(nan) // throws MatrixNotSymmetricException
  * }}}
  */
object symmetricMatCheck:
  /** Throws if a `Matrix[Double]` is not symmetric. It compares each pair of mirrored elements, and stops at the first
    * that differ.
    *
    * @param tol
    *   the relative difference allowed between `mat(i, j)` and `mat(j, i)`
    * @throws vecxt.MatrixNotSquareException
    *   if `mat` is not square
    * @throws vecxt.MatrixNotSymmetricException
    *   if two mirrored elements differ by more than the tolerance
    */
  def apply(mat: Matrix[Double], tol: Double = 1e-7): Unit =
    squareMatCheck(mat)
    var i = 0
    while i < mat.rows do
      var j = 0
      while j < i do
        val lower = mat(i, j)
        val upper = mat(j, i)
        if lower != upper && !isRounding(lower, upper, mat(i, i), mat(j, j), tol) then
          throw MatrixNotSymmetricException(mat.rows, mat.cols, i, j, lower, upper)
        end if
        j += 1
      end while
      i += 1
    end while
  end apply

  /** The check for a `Matrix[Float]`. Its relative tolerance is always `1e-5`, as a `Float` has only about 7 digits.
    *
    * {{{
    * vecxt.symmetricMatCheck(Matrix.fromRows(Array(1.0f, 1000000.0f), Array(1000001.0f, 1.0f)))
    * vecxt.symmetricMatCheck(Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 1.0f))) // throws MatrixNotSymmetricException
    * }}}
    *
    * @throws vecxt.MatrixNotSquareException
    *   if `mat` is not square
    * @throws vecxt.MatrixNotSymmetricException
    *   if two mirrored elements differ by more than the tolerance
    */
  @targetName("floatSymmetricMatCheck")
  def apply(mat: Matrix[Float]): Unit =
    squareMatCheck(mat)
    var i = 0
    while i < mat.rows do
      var j = 0
      while j < i do
        val lower = mat(i, j)
        val upper = mat(j, i)
        if lower != upper && !isRounding(lower, upper, mat(i, i), mat(j, j), 1e-5) then
          throw MatrixNotSymmetricException(mat.rows, mat.cols, i, j, lower, upper)
        end if
        j += 1
      end while
      i += 1
    end while
  end apply

  private def isRounding(lower: Double, upper: Double, diagI: Double, diagJ: Double, tol: Double): Boolean =
    // Two roots, as the product of the diagonal elements can overflow or underflow.
    val diagonal = math.sqrt(math.abs(diagI)) * math.sqrt(math.abs(diagJ))
    val scale = math.max(diagonal, math.max(math.abs(lower), math.abs(upper)))
    // Strictly less: false if anything is NaN, and if only one of the two is infinite.
    math.abs(lower - upper) < tol * scale
  end isRounding
end symmetricMatCheck

/** Thrown by operations that need at least one element, such as the matrix decompositions, for an empty matrix. */
case class MatrixEmptyException() extends Exception("Matrix must be non-empty")

/** Thrown by operations that need a square matrix. `rows` and `cols` are its actual dimensions. */
case class MatrixNotSquareException(rows: Int, cols: Int)
    extends Exception(s"Matrix must be square, but has dimensions ($rows, $cols)")

/** Thrown by operations that need a symmetric matrix, and names the first pair of elements found to differ.
  *
  * @param i
  *   the row of `valueIJ`, which is in the lower triangle
  * @param j
  *   the column of `valueIJ`
  * @param valueIJ
  *   the element at `(i, j)`
  * @param valueJI
  *   the element at `(j, i)`
  */
case class MatrixNotSymmetricException(rows: Int, cols: Int, i: Int, j: Int, valueIJ: Double, valueJI: Double)
    extends Exception(
      s"Matrix must be symmetric, but ($rows, $cols) matrix has mat($i, $j) = $valueIJ != mat($j, $i) = $valueJI"
    )

/** The same check as [[dimMatInstantiateCheck]], for an `Array[Double]`.
  *
  * {{{
  * vecxt.dimMatDInstantiateCheck(Array(1.0, 2.0, 3.0, 4.0), (2, 3)) // throws InvalidMatrix
  * }}}
  */
object dimMatDInstantiateCheck:
  /** Throws [[InvalidMatrix]] if a dimension is negative, or if `rows * cols` is not the length of `raw`. */
  def apply(raw: Array[Double], dim: RowCol): Unit =
    if dim._1 < 0 || dim._2 < 0 || dim._1.toLong * dim._2 != raw.length // Int would wrap
    then throw InvalidMatrix(dim._1, dim._2, raw.length)
end dimMatDInstantiateCheck

/** Thrown when the shapes of two matrices do not fit an operation.
  *
  * {{{
  * val a = Matrix.zeros[Double]((2, 3))
  * val b = Matrix.zeros[Double]((4, 5))
  * a.horzcat(b) // throws MatrixDimensionMismatch
  *
  * val message = try { a.horzcat(b); "" } catch { case e: vecxt.MatrixDimensionMismatch => e.getMessage }
  * message // => Matrix dimensions do not match. Matrix A : (2, 3), Matrix B : (4, 5)
  * }}}
  */
case class MatrixDimensionMismatch(aRows: Int, aCols: Int, bRows: Int, bCols: Int)
    extends Exception(
      s"Matrix dimensions do not match. Matrix A : ($aRows, $aCols), Matrix B : ($bRows, $bCols)"
    )

/** Thrown when the dimensions given for a matrix are not possible for its array.
  *
  * {{{
  * Matrix(Array(1, 2, 3, 4), 2, 3) // throws InvalidMatrix
  *
  * val message = try { Matrix(Array(1, 2, 3, 4), 2, 3); "" } catch { case e: vecxt.InvalidMatrix => e.getMessage }
  * message // => Matrix dimensions do not match. Matrix A : (2, 3), is provided with data of length 4
  * }}}
  *
  * @param data
  *   the length of the array
  */
case class InvalidMatrix(rows: Int, cols: Int, data: Int)
    extends Exception(
      s"Matrix dimensions do not match. Matrix A : ($rows, $cols), is provided with data of length $data"
    )

/** Thrown when an operation cannot work with the memory layout of a matrix, although its shape is right.
  * `matrix.deepCopy` gives a dense column-major matrix.
  */
case class UnsupportedLayoutException(message: String) extends Exception(message)

/** Thrown by a reduction of a matrix for an axis other than 0 (one result per column) or 1 (one per row).
  *
  * `DimensionExtender` (`Int | Dimension`) accepts any `Int`, not just the two meaningful values (`Cols`/`0`,
  * `Rows`/`1`) - so `reduceAlongDimension`'s `dim` can't be validated at compile time and a caller can genuinely reach
  * this at runtime, e.g. `mat.sum(2)`.
  *
  * {{{
  * Matrix.ones[Double]((2, 3)).sum(2) // throws InvalidDimensionException
  * }}}
  */
case class InvalidDimensionException(dim: Int)
    extends Exception(s"Invalid dimension: $dim. Expected 0 (one result per column) or 1 (one per row).")
