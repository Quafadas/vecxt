package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.MatrixInstance.*
import vecxt.matrix.*

object dimMatCheck:
  def apply(a: Matrix[?], b: Matrix[?]): Unit =
    if a.cols != b.rows then throw MatrixDimensionMismatch(a.rows, a.cols, b.rows, b.cols)
end dimMatCheck

object sameDimMatCheck:
  def apply(a: Matrix[?], b: Matrix[?]): Unit =
    if !(a.cols == b.cols && a.rows == b.rows) then throw MatrixDimensionMismatch(a.rows, a.cols, b.rows, b.cols)
end sameDimMatCheck

/** Validates the output matrix `c` of a `matmulInPlace!` call: it must be shaped exactly `(m.rows, b.cols)` and dense
  * column-major. `matmulInPlace!` hardcodes `ldc = m.rows` and always writes (and, when `beta != 0`, reads) `c`
  * assuming that layout, so a wrongly-shaped or non-dense-column-major `c` would otherwise be corrupted or misread
  * silently instead of failing loudly. `matmul`/`@@` always build a conforming `c` themselves, so this only bites
  * direct callers of the in-place API.
  */
object matmulOutputCheck:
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
  * halves directly rather than call this; this is for the guard that decides whether BLAS can be used at all.
  */
object blasLeadingDimensionCheck:
  def apply(m: Matrix[?]): Boolean =
    (m.rowStride == 1 && m.colStride >= m.rows) || (m.colStride == 1 && m.rowStride >= m.cols)
end blasLeadingDimensionCheck

/** `m` itself if BLAS can address it, else a dense copy. Every second row, reversed columns and broadcasts need one. */
object blasAddressable:
  def apply[A: ClassTag](m: Matrix[A]): Matrix[A] = if blasLeadingDimensionCheck(m) then m else m.deepCopy
end blasAddressable

/** Which half of [[blasLeadingDimensionCheck]] holds: true to pass `m` to BLAS untransposed with `lda = colStride`,
  * false to pass it transposed with `lda = rowStride`.
  *
  * `rowStride == 1` alone does not decide it. A row-major n x 1 matrix has both strides equal to 1, and is only valid
  * transposed: untransposed, its `lda` of 1 is smaller than its n rows and BLAS rejects the call.
  */
object blasIsColumnMajor:
  def apply(m: Matrix[?]): Boolean = m.rowStride == 1 && m.colStride >= m.rows
end blasIsColumnMajor

/** If this is true, then we can use the same memory layout for element-wise operations
  */
object sameDenseElementWiseMemoryLayoutCheck:
  def apply[A, B](a: Matrix[A], b: Matrix[B]): Boolean =
    a.layout.sameElementOrderAs(b.layout)
end sameDenseElementWiseMemoryLayoutCheck

object indexCheckMat:

  def apply(a: Matrix[?], dim: RowCol): Unit =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  @targetName("indexCheckMatInDouble")
  def apply(a: Matrix[Double], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  @targetName("indexCheckMatInFloat")
  def apply(a: Matrix[Float], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  @targetName("indexCheckMatInInt")
  def apply(a: Matrix[Int], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )

  @targetName("indexCheckMatInLong")
  def apply(a: Matrix[Long], dim: RowCol) =
    if !(dim._1 >= 0 && dim._2 >= 0 && dim._1 < a.rows && dim._2 < a.cols) then
      throw java.lang.IndexOutOfBoundsException(
        s"Tried to update a ${a.rows} x ${a.cols} matrix at ${dim._1}, ${dim._2}, which is not valid. Please check your indexing."
      )
end indexCheckMat

object dimMatInstantiateCheck:
  def apply[A](raw: Array[A], dim: RowCol) =
    val len = genericArray.length(raw)
    if dim._1 < 0 || dim._2 < 0 || dim._1.toLong * dim._2 != len // Int would wrap
    then throw InvalidMatrix(dim._1, dim._2, len)
    end if
  end apply
end dimMatInstantiateCheck

object nonEmptyMatCheck:
  def apply(mat: Matrix[?]): Unit =
    if mat.cols == 0 || mat.rows == 0 then throw MatrixEmptyException()
end nonEmptyMatCheck

object squareMatCheck:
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

/** Throws `MatrixNotSymmetricException` if two mirrored elements differ by more than rounding explains, and
  * `MatrixNotSquareException` if the matrix is not square.
  *
  * The tolerance is relative: `mat(i, j)` and `mat(j, i)` may differ by less than `tol` times the largest of
  * `|mat(i, j)|`, `|mat(j, i)|` and `sqrt(|mat(i, i) * mat(j, j)|)`. So the result does not depend on the scale of the
  * matrix, nor on the units of its separate variables. The diagonal takes part because the rounding error in a computed
  * covariance is proportional to it: two variables that are uncorrelated have a covariance that is only noise, and its
  * mirrored elements need not even have the same sign.
  *
  * NaN is not equal to anything, so an off-diagonal NaN is reported as not symmetric.
  */
object symmetricMatCheck:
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

  /** As for `Double`, with a tolerance of `1e-5`, as a `Float` has only about 7 digits. */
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

case class MatrixEmptyException() extends Exception("Matrix must be non-empty")

case class MatrixNotSquareException(rows: Int, cols: Int)
    extends Exception(s"Matrix must be square, but has dimensions ($rows, $cols)")

case class MatrixNotSymmetricException(rows: Int, cols: Int, i: Int, j: Int, valueIJ: Double, valueJI: Double)
    extends Exception(
      s"Matrix must be symmetric, but ($rows, $cols) matrix has mat($i, $j) = $valueIJ != mat($j, $i) = $valueJI"
    )

object dimMatDInstantiateCheck:
  def apply(raw: Array[Double], dim: RowCol): Unit =
    if dim._1 < 0 || dim._2 < 0 || dim._1.toLong * dim._2 != raw.length // Int would wrap
    then throw InvalidMatrix(dim._1, dim._2, raw.length)
end dimMatDInstantiateCheck

case class MatrixDimensionMismatch(aCols: Int, aRows: Int, bCols: Int, bRows: Int)
    extends Exception(
      s"Matrix dimensions do not match. Matrix A : ($aRows, $aCols), Matrix B : ($bRows, $bCols)"
    )

case class InvalidMatrix(cols: Int, rows: Int, data: Int)
    extends Exception(
      s"Matrix dimensions do not match. Matrix A : ($cols, $rows), is provided with data of length $data"
    )

case class UnsupportedLayoutException(message: String) extends Exception(message)

/** `DimensionExtender` (`Int | Dimension`) accepts any `Int`, not just the two meaningful values (`Cols`/`0`,
  * `Rows`/`1`) - so `reduceAlongDimension`'s `dim` can't be validated at compile time and a caller can genuinely reach
  * this at runtime, e.g. `mat.sum(2)`.
  */
case class InvalidDimensionException(dim: Int)
    extends Exception(s"Invalid dimension: $dim. Expected 0 (one result per column) or 1 (one per row).")
