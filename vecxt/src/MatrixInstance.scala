package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.MatrixHelper.zeros
import vecxt.matrix.*
import vecxt.rangeExtender.*

/** Indexing and slicing of a [[matrix.Matrix]]: `m(i, j)` reads an element, `m(rows, cols)` selects a part, and
  * `m(i, j) = x` writes. It works for any element type and for any layout, views included.
  *
  * Rows and columns count from 0. A selection is `::` for all of them, a `Range`, or an `Array[Int]`, and in `m(0, ::)`
  * and `m(::, 0)` a single `Int` may stand for one row or one column.
  *
  * {{{
  * val m = Matrix.fromRows(
  *   Array(1, 2, 3, 4),
  *   Array(5, 6, 7, 8),
  *   Array(9, 10, 11, 12)
  * )
  * m(1, 2) // => 7
  * m(1, ::) // => [[5, 6, 7, 8]]
  * m(::, 1) // => [[2], [6], [10]]
  * m(0 to 1, 2 to 3) // => [[3, 4], [7, 8]]
  * m(Array(2, 0), ::) // => [[9, 10, 11, 12], [1, 2, 3, 4]]
  * m(m.rows - 1, m.cols - 1) // => 12
  * }}}
  *
  * Caveat: a selection is often a view, which shares its elements with `m`. See [[submatrix]] for when, and use
  * [[deepCopy]] to avoid it.
  */
object MatrixInstance:
  extension [A](m: Matrix[A])
    /** Sets the element at `(row, col)`, with the position as a tuple.
      *
      * {{{
      * val m = Matrix.zeros[Int]((2, 3))
      * val position = (1, 2)
      * m(position) = 5
      * m // => [[0, 0, 0], [0, 0, 5]]
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    inline def update(rc: RowCol, value: A): Unit =
      update(rc._1, rc._2, value)
    end update

    /** Sets the element at `row` and `col`, which is what `m(row, col) = value` calls. On a view, this changes the
      * matrix it came from.
      *
      * {{{
      * val m = Matrix.zeros[Int]((2, 3))
      * m(0, 1) = 7
      * m.T(2, 1) = 8
      * m // => [[0, 7, 0], [0, 0, 8]]
      * m(2, 0) = 1 // throws IndexOutOfBoundsException
      * }}}
      *
      * The two branches this used to have — one for `offset == 0 && rowStride == 1 && colStride == rows`, one for
      * `offset == 0 && rowStride == cols && colStride == 1` — computed exactly what `linearIndex` computes under each
      * of those same guards (`0 + row*1 + col*rows` and `0 + row*cols + col*1` respectively, i.e. the same integer
      * `linearIndex` returns). Unlike the SIMD fast paths in e.g. `doublematrix.scala`, which trade a guard for a
      * genuinely cheaper bulk vectorised op, this guard bought nothing: `linearIndex` is `@Thin` (three field reads and
      * some arithmetic, asserted under `MaxInlineSize` by check C3), so it was already going to inline at this call
      * site for free. The two branches were strictly more bytecode — three comparisons and a duplicated arithmetic
      * expression — for the same result.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    inline def update(row: Row, col: Col, value: A): Unit =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col)) = value
    end update

    /** Sets every element of `m` selected by `idx` to `value`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, -2.0, 3.0), Array(-4.0, 5.0, -6.0))
      * m(m < 0.0) = 0.0
      * m // => [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
      * }}}
      *
      * `idx` and `m` need only agree on shape, not on physical layout — a mask built from a row-major matrix applied to
      * a column-major target (or vice versa) is ordinary usage, since e.g. scalar arithmetic can return either layout
      * depending on its input (see `DoubleMatrix.*`). Reading `idx.raw(i)`/writing `m.raw(i)` at the same flat index
      * `i` is therefore only valid when both share one element order *and* both own their entire backing array
      * (`hasSimpleContiguousMemoryLayout`) — a view's `raw.length` can exceed its `numel`, and its `offset` is never
      * zero-safe to assume away. The fast path below is gated on exactly that; everything else goes through the same
      * `(i, j)` accessors as any other correct-by-construction indexing in this file.
      *
      * @param idx
      *   true where the value should change, in the same shape as `m`
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("updateIdx")
    inline def update(idx: Matrix[Boolean], value: A): Unit =
      sameDimMatCheck(idx, m)
      val fastPath =
        m.layout.sameElementOrderAs(
          idx.layout
        ) && m.hasSimpleContiguousMemoryLayout && idx.hasSimpleContiguousMemoryLayout
      if fastPath then
        var i = 0
        val bound = m.numel
        while i < bound do
          // Always writes, so that the choice need not be a branch, which a random mask would mispredict.
          val old = m.raw(i)
          m.raw(i) = if idx.raw(i) then value else old
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          if idx(i, j) then m(i, j) = value
          end if
        }
      end if
    end update

    /** Sets every element for which `fct` is true to `value`. Unlike a mask, this builds no intermediate matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m((x: Int) => x % 2 == 0) = 0
      * m // => [[1, 0, 3], [0, 5, 0]]
      * }}}
      *
      * @param fct
      *   tested once on each element, in an order that depends on the layout
      */
    @targetName("updateFct")
    inline def update(inline fct: A => Boolean, value: A): Unit =
      m.layout.foreach2D { (i, j) =>
        if fct(m(i, j)) then m(i, j) = value
        end if
      }
    end update

    /** Overwrites a single row or column of `m` from `to`, in place.
      *
      * One selection must be `::`, and the other must select one position. Write that one as `Array(i)`: an `Int` is
      * not accepted here.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.updateInPlace(Array(1), ::, Array(40, 50, 60))
      * m // => [[1, 2, 3], [40, 50, 60]]
      * m.updateInPlace(::, Array(0), Array(-1, -2))
      * m // => [[-1, 2, 3], [-2, 50, 60]]
      * m.updateInPlace(0 to 1, 0 to 1, Array(0, 0)) // throws UnsupportedOperationException
      * }}}
      *
      * Caveat: the length of `to` is not checked. Extra elements are ignored. If there are too few, it fails with an
      * index error after writing the ones it has, except on JS, where reading past the end of an array is undefined
      * behaviour.
      *
      * Indexes via `m.layout.linearIndex`, so this is correct for any offset/stride — a submatrix view included — not
      * just a dense column-major matrix. Uses a `while` loop rather than `Range#foreach`, since this is an
      * `inline def`: a `for`/`foreach` body is materialised (the `Range` object and the closure) at every call site,
      * not just once.
      *
      * @param to
      *   the new elements, as many as the row or column has
      * @throws java.lang.IndexOutOfBoundsException
      *   if a selected position is outside the matrix
      * @throws java.lang.UnsupportedOperationException
      *   if the selections are not one whole row or one whole column
      */
    inline def updateInPlace(
        row: RangeExtender,
        col: RangeExtender,
        to: Array[A]
    ): Unit =
      selectionCheck(row, m.rows)
      selectionCheck(col, m.cols)
      val cols = range(col, m.cols)
      val rows = range(row, m.rows)
      (row, col) match
        case (_: ::.type, _) if cols.length == 1 =>
          var i = 0
          while i < m.rows do
            m.raw(m.layout.linearIndex(i, cols.head)) = to(i)
            i += 1
          end while

        case (_, _: ::.type) if rows.length == 1 =>
          var c = 0
          while c < m.cols do
            m.raw(m.layout.linearIndex(rows.head, c)) = to(c)
            c += 1
          end while

        case _ =>
          throw new UnsupportedOperationException(
            "Currently only allowed to update a single row or column. Use (0,::) to update the first row"
          )
      end match
    end updateInPlace

    /** Selects one column, or some rows of it, as a matrix with one column. Use `m.col(i)` for an array.
      *
      * It follows the rules of [[submatrix]], so `m(::, 1)` is a view.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * m(::, 1) // => [[2], [5], [8]]
      * m(1 to 2, 0) // => [[4], [7]]
      * }}}
      */
    def apply(rowRange: RangeExtender, col: Int)(using ClassTag[A]): Matrix[A] =
      apply(rowRange, Array(col))
    end apply

    /** Selects one row, or some columns of it, as a matrix with one row. Use `m.row(i)` for an array.
      *
      * It follows the rules of [[submatrix]], so `m(1, ::)` is a view.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(1, ::) // => [[4, 5, 6]]
      * m(1, Array(2, 0)) // => [[6, 4]]
      * }}}
      */
    def apply(row: Int, colRange: RangeExtender)(using ClassTag[A]): Matrix[A] =
      apply(Array(row), colRange)
    end apply

    /** Selects arbitrary rows and columns — a gather, not a slice: either index array may be out of order, repeated or
      * sparse. The same as [[submatrix]].
      *
      * Two paths. When both selections are `::`, a `Range` with any step, or consecutive indices, the result is a
      * zero-copy [[submatrix]] view; otherwise the selected elements are gathered into a fresh dense column-major
      * matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * m(0 to 1, 1 to 2) // => [[2, 3], [5, 6]]
      * m(0 to 2 by 2, ::) // => [[1, 2, 3], [7, 8, 9]]
      * m(::, Array(2, 2, 0)) // => [[3, 3, 1], [6, 6, 4], [9, 9, 7]]
      * }}}
      */
    def apply(rowRange: RangeExtender, colRange: RangeExtender)(using ClassTag[A]): Matrix[A] =
      submatrix(rowRange, colRange)
    end apply

    /** Returns a dense column-major copy, which shares nothing with this matrix.
      *
      * Caveat: this currently throws [[InvalidMatrix]] if the matrix has no rows or no columns.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val copy = m(::, 1 to 2).deepCopy
      * copy(0, 0) = 20
      * copy // => [[20, 3], [5, 6]]
      * m // => [[1, 2, 3], [4, 5, 6]]
      * copy.raw // => [20, 5, 3, 6]
      *
      * Matrix.zeros[Int]((0, 3)).deepCopy // throws InvalidMatrix
      * }}}
      *
      * For a matrix of a mutable reference type, the elements themselves are shared.
      */
    def deepCopy(using ct: ClassTag[A]): Matrix[A] =
      deepCopy(asRowMajor = false)
    end deepCopy

    /** Returns a dense copy. Like the other version, it currently throws [[InvalidMatrix]] if the matrix is empty.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.deepCopy(asRowMajor = true).raw // => [1, 2, 3, 4, 5, 6]
      * m.deepCopy(asRowMajor = false).raw // => [1, 4, 2, 5, 3, 6]
      * m.deepCopy(asRowMajor = true) // => [[1, 2, 3], [4, 5, 6]]
      * }}}
      *
      * @param asRowMajor
      *   If true, returns row-major layout; if false, returns column-major layout
      */
    def deepCopy(asRowMajor: Boolean)(using ct: ClassTag[A]): Matrix[A] =
      val l = m.layout
      val out = Array.ofDim[A](m.numel)
      if if asRowMajor then l.isDenseRowMajor else l.isDenseColMajor then System.arraycopy(m.raw, 0, out, 0, m.numel)
      else
        val rows = IndexedCopy.offsets(m.rows, m.rowStride)
        val cols = IndexedCopy.offsets(m.cols, m.colStride)
        // Row-major order is the column-major order of the transpose.
        IndexedCopy(m.raw, m.offset, if asRowMajor then Array(cols, rows) else Array(rows, cols), out)
      end if
      if asRowMajor then Matrix(out, m.rows, m.cols, m.cols, 1, 0)
      else Matrix(out, m.rows, m.cols, 1, m.rows, 0)
      end if
    end deepCopy

    /** Element retrieval, with the position as a tuple.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val position = (1, 2)
      * m(position) // => 6
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    /** Returns a matrix of the same dimension, all elements are zero except those selected by the index, which keep
      * their value.
      *
      * This is not a way to collect the elements into an array: the result has the shape of `m`, and is always a dense
      * copy.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(Array((0, 1), (1, 2))) // => [[0, 2, 0], [0, 0, 6]]
      * }}}
      *
      * @param indexes
      *   the positions to keep, as `(row, col)`
      * @throws java.lang.IndexOutOfBoundsException
      *   if a position is outside the matrix
      */
    transparent inline def apply(b: RowCol): A =
      indexCheckMat(m, b)
      apply(b._1, b._2)
    end apply

    /** The index in `raw` of the element at `row` and `col`. It is the checked version of `m.layout.linearIndex`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.elementIndex(0, 2) // => 4
      * m.raw(m.elementIndex(0, 2)) // => 3
      * m.elementIndex(0, 3) // throws IndexOutOfBoundsException
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    def elementIndex(row: Row, col: Col): Int =
      indexCheckMat(m, (row, col))
      // inline if boundsCheck == BoundsCheck.DoBoundsCheck.yes then
      // println(s"Element index for ($row, $col) in matrix with shape ${m.shape} is being checked")
      // println(s"Offset: ${m.offset}, Row stride: ${m.rowStride}, Col stride: ${m.colStride}")
      // println(s"Calculated index: ${m.layout.linearIndex(row, col)}")
      // println(s"element: ${m.raw(m.layout.linearIndex(row, col))}")
      // end if
      m.layout.linearIndex(row, col)

    end elementIndex

    /** The element at `row` and `col`, counting from 0. Negative positions do not count from the end.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(1, 0) // => 4
      * m.T(1, 0) // => 2
      * m(0, 3) // throws IndexOutOfBoundsException
      * m(0, -1) // throws IndexOutOfBoundsException
      * }}}
      *
      * See `update(row, col, value)` above: the two layout-specific branches this used to have were provably dead —
      * arithmetically identical, under their own guards, to `linearIndex(row, col)` — and `linearIndex` being `@Thin`
      * means the guards weren't buying a cheaper op either. Since this is `transparent inline`, every one of those
      * redundant comparisons was replicated into every call site in the library and in every downstream user, not paid
      * once.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix. The message says "Tried to update", for a read as well.
      */
    transparent inline def apply(row: Row, col: Col): A =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col))
    end apply

    /** Returns a matrix of the same dimension, all elements are zero except those selected by the index
      *
      * @param indexes
      * @param boundsCheck
      * @param ct
      * @return
      */
    inline def apply(
        indexes: Array[RowCol]
    )(using ct: ClassTag[A], onz: OneAndZero[A]): Matrix[A] =
      val newMat = Matrix.zeros(m.shape)
      var i = 0
      while i < indexes.length do
        val nextEntry = m(indexes(i))
        newMat(indexes(i)) = nextEntry
        i += 1
      end while
      newMat
    end apply

    /** The selected rows and columns: a zero-copy view when both are `::`, a `Range` with any step, or consecutive
      * indices, else a dense column-major copy. Writing to a view changes `m`; use [[deepCopy]] to avoid that.
      *
      * `m(rowRange, colRange)` is the usual way to write it.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      *
      * val view = m.submatrix(0 to 1, 1 to 2)
      * view // => [[2, 3], [5, 6]]
      * view(0, 0) = 20
      * m(0, 1) // => 20
      *
      * val copy = m.submatrix(Array(2, 0), ::)
      * copy // => [[7, 8, 9], [1, 20, 3]]
      * copy(0, 0) = 70
      * m(2, 0) // => 7
      *
      * m.submatrix(2 to 0 by -1, 0 to 2 by 2) // => [[7, 9], [4, 6], [1, 3]]
      * m.submatrix(0 to 3, ::) // throws IndexOutOfBoundsException
      * }}}
      *
      * Caveats: whether an `Array[Int]` gives a view depends on its *values*: `Array(0, 1)` and `Array(1)` do,
      * `Array(0, 2)` does not. So do not rely on a write reaching `m`, or on it not doing so, unless the indices are
      * fixed. An empty selection gives an empty copy. A view keeps the whole array of `m` in memory.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if any selected position is outside the matrix
      */
    def submatrix(rowRange: RangeExtender, colRange: RangeExtender)(using ct: ClassTag[A]): Matrix[A] =
      selectionCheck(rowRange, m.rows)
      selectionCheck(colRange, m.cols)
      val nRows = selectedCount(rowRange, m.rows)
      val nCols = selectedCount(colRange, m.cols)
      val row = runStart(rowRange, m.rows)
      val col = runStart(colRange, m.cols)

      if row >= 0 && col >= 0 then
        Matrix(
          raw = m.raw,
          rows = nRows,
          cols = nCols,
          rowStride = m.rowStride * runStep(rowRange),
          colStride = m.colStride * runStep(colRange),
          offset = m.layout.linearIndex(row, col)
        )
      else
        val out = Array.ofDim[A](nRows * nCols)
        val rows = IndexedCopy.offsets(range(rowRange, m.rows), m.rowStride)
        val cols = IndexedCopy.offsets(range(colRange, m.cols), m.colStride)
        IndexedCopy(m.raw, m.offset, Array(rows, cols), out)
        Matrix(out, (nRows, nCols))
      end if
    end submatrix

  end extension

end MatrixInstance
