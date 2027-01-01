package vecxt
import scala.annotation.publicInBinary
import scala.annotation.targetName

import vecxt.annotations.Thin
import vecxt.rangeExtender.MatrixRange.RangeExtender
import vecxt.rangeExtender.MatrixRange.SliceExtender

object matrix:

  /** Describes the memory layout of a [[Matrix]]: dimensions, strides, offset, and the length of the backing array.
    *
    * This is a `final class` (not a `case class` and not a `sealed trait`) for performance reasons:
    *   - `case class` synthesises `productElement: Int => Object`, which boxes — unacceptable on the central layout
    *     type of a performance library (vecxt/issues/105).
    *   - A `sealed trait` makes all field reads `invokeinterface`, which defeats C2's escape analysis and blocks scalar
    *     replacement of `FloatVector`/`VectorMask` temporaries.
    *   - `final class` gives 5-byte getters, under `MaxTrivialSize` (6) — the strongest inline category.
    *
    * The `kind` field is reserved for Phase 3 structured layouts (Diagonal, Triangular, etc.). In Phase 1/2 it is
    * always [[Layout.Strided]]. Do not branch on `kind` yet.
    *
    * Invariant enforced by every checked factory: `raw.length == dataLength`. This is what makes a shared `Layout` safe
    * — the array length is baked in, not re-read from the array. `dataLength` is set by the concrete factory overloads
    * with `raw.length` (one `arraylength` instruction), and by the generic ones with `genericArray.length` — never
    * `raw.size`, which routes even a concrete `Array[Double]` through `ArrayOps.size$extension` and
    * `ScalaRunTime$.array_length` (vecxt/issues/105, checks C6a and C6b). The predicate
    * `hasSimpleContiguousMemoryLayout` is computed entirely from `Layout` fields and is not generic.
    */
  final class Layout @publicInBinary() private[matrix] (
      val rows: Row,
      val cols: Col,
      val rowStride: Int,
      val colStride: Int,
      val offset: Int,
      val dataLength: Int,
      val kind: Byte
  ):
    val numel: Int = rows * cols
    val isDenseColMajor: Boolean = rowStride == 1 && colStride == rows && offset == 0
    val isDenseRowMajor: Boolean = rowStride == cols && colStride == 1 && offset == 0
    val hasSimpleContiguousMemoryLayout: Boolean =
      (isDenseRowMajor || isDenseColMajor) && dataLength == numel

    /** Computes the linear (flat) index into the backing array for element at (row, col).
      *
      * A plain `def`, not `inline`: three field reads and some integer arithmetic is well inside `MaxInlineSize`, so C2
      * inlines it at every call site including the cold ones, with better information than the compiler has. `@Thin` is
      * what asserts that (vecxt/issues/105, check C3) rather than leaving it to a comment.
      */
    @Thin
    def linearIndex(row: Int, col: Int): Int = offset + row * rowStride + col * colStride

    /** Returns the axis that carries unit stride, i.e. the axis along which consecutive indices are adjacent in the
      * backing array: `0` if `rowStride == 1` (rows), `1` if `colStride == 1` (cols), or `-1` if neither axis is
      * contiguous. Used to order traversals so the innermost loop walks the contiguous axis, e.g. [[foreach2D]].
      */
    def unitStrideAxis: Int =
      if rowStride == 1 then 0
      else if colStride == 1 then 1
      else -1

    /** Traverses every `(row, col)` pair exactly once, ordering the loop nest so the unit-stride axis (per
      * [[unitStrideAxis]]) is innermost. This keeps both the read from a layout with `rowStride == 1` and the write
      * into a column-major destination (whose own unit-stride axis is always rows) cache-friendly, instead of the "rows
      * outer, cols inner" order that strides by `colStride`/`rows` on every innermost step.
      *
      * `inline` with an `inline` body so no closure is allocated per element — mirrors the pattern already used by
      * `DoubleMatrix.reduceAlongDimension`.
      */
    inline def foreach2D(inline body: (Int, Int) => Unit): Unit =
      if unitStrideAxis == 1 then
        var i = 0
        while i < rows do
          var j = 0
          while j < cols do
            body(i, j)
            j += 1
          end while
          i += 1
        end while
      else
        var j = 0
        while j < cols do
          var i = 0
          while i < rows do
            body(i, j)
            i += 1
          end while
          j += 1
        end while
      end if
    end foreach2D

    /** Number of contiguous segments this layout decomposes into along the unit-stride axis: one segment per coordinate
      * of the *other* axis, since every coordinate along [[unitStrideAxis]] is contiguous in the backing array. `-1`
      * when [[unitStrideAxis]] is `-1` (no useful decomposition — both strides are non-unit).
      */
    def segmentCount: Int =
      if unitStrideAxis == 0 then cols
      else if unitStrideAxis == 1 then rows
      else -1

    /** Length of each contiguous segment — the extent of the unit-stride axis. `-1` when [[unitStrideAxis]] is `-1`.
      */
    def segmentLength: Int =
      if unitStrideAxis == 0 then rows
      else if unitStrideAxis == 1 then cols
      else -1

    /** Start offset (into the backing array) of segment `idx` along the non-unit-stride axis, i.e. `linearIndex` with
      * the unit-stride coordinate fixed at `0`. Only meaningful when [[unitStrideAxis]] is `0` or `1`.
      */
    def segmentStart(idx: Int): Int =
      if unitStrideAxis == 0 then linearIndex(0, idx) else linearIndex(idx, 0)

    /** Returns the transposed layout: rows ↔ cols, rowStride ↔ colStride. Shares the same backing data. */
    def transpose: Layout = new Layout(cols, rows, colStride, rowStride, offset, dataLength, kind)

    /** Returns a copy of this layout with a different `dataLength`. Use when constructing a matrix backed by an array
      * of a different size than the original (e.g., after slicing or materialising a submatrix).
      */
    def withDataLength(newLength: Int): Layout =
      new Layout(rows, cols, rowStride, colStride, offset, newLength, kind)

    /** Returns true if this layout and `that` layout have the same element traversal order, which allows elementwise
      * operations to proceed directly over the raw arrays without reindexing.
      *
      * Requires `dataLength == numel` on both sides, same as [[hasSimpleContiguousMemoryLayout]]: without it, a view
      * that is dense and offset-0 but doesn't own its entire backing array (e.g. the leading columns of a larger
      * col-major matrix via `submatrix`) would satisfy the orientation/stride check while raw-array operations reach
      * past what the view logically owns.
      */
    def sameElementOrderAs(that: Layout): Boolean =
      (isDenseColMajor && that.isDenseColMajor && rowStride == that.rowStride || isDenseRowMajor && that.isDenseRowMajor && colStride == that.colStride) &&
        dataLength == numel && that.dataLength == that.numel

    /** Reproduces the original `Matrix#layout` string byte-for-byte so no test or `experiments` output changes. */
    override def toString: String =
      s"rows: $rows, cols: $cols, rowStride: $rowStride, colStride: $colStride, " +
        s"offset: $offset, data length: $dataLength"

    override def equals(that: Any): Boolean = that match
      case l: Layout =>
        rows == l.rows && cols == l.cols && rowStride == l.rowStride &&
        colStride == l.colStride && offset == l.offset && dataLength == l.dataLength && kind == l.kind
      case _ => false

    override def hashCode: Int =
      var h = rows.hashCode()
      h = 31 * h + cols.hashCode()
      h = 31 * h + rowStride.hashCode()
      h = 31 * h + colStride.hashCode()
      h = 31 * h + offset.hashCode()
      h = 31 * h + dataLength.hashCode()
      h = 31 * h + kind.hashCode()
      h
    end hashCode
  end Layout

  object Layout:
    /** Standard strided layout — the only kind used in Phase 1 and Phase 2. */
    val Strided: Byte = 0

    /** Public factory for creating [[Layout]] instances. The constructor is `private[matrix]` to prevent bypassing the
      * checked `Matrix` factories; this companion factory allows direct construction for testing and internal tooling.
      */
    def apply(
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int,
        dataLength: Int,
        kind: Byte = Strided
    ): Layout =
      new Layout(rows, cols, rowStride, colStride, offset, dataLength, kind)
  end Layout

  /** This is a matrix. The constructor is private to ensure that you deliberately opt in or out of the bounds check.
    *
    * @param raw
    *   The underlying array that holds the matrix data.
    * @param layout
    *   The memory layout describing dimensions, strides, offset and data length.
    * @tparam A
    *   The type of elements in the matrix, specialized for Double, Boolean
    */
  final class Matrix[A] @publicInBinary() private[matrix] (
      val raw: Array[A],
      val layout: Layout
  ):
    // Plain `def`s, not `inline`. Each is one field read on `layout` reaching one field read on `Layout` — both
    // `final class`, so both getters are trivial and monomorphic by construction. `inline` here bought nothing the JIT
    // could not recover and spent C2's inlining budget in every caller that touched a matrix, which is the case
    // site/docs/blog/2026-07-28-Inlining.md rules out ("do not use `inline` merely to avoid a call"). `@Thin` asserts
    // what the comment used to claim: inside `MaxInlineSize`, no backward branch (vecxt/issues/105, check C3).
    @Thin
    def rows: Row = layout.rows

    @Thin
    def cols: Col = layout.cols

    @Thin
    def rowStride: Int = layout.rowStride

    @Thin
    def colStride: Int = layout.colStride

    @Thin
    def offset: Int = layout.offset

    @Thin
    def numel: Int = layout.numel

    @Thin
    def isDenseColMajor: Boolean = layout.isDenseColMajor

    @Thin
    def isDenseRowMajor: Boolean = layout.isDenseRowMajor

    /** If the matrix is dense and contiguous, it means that the data is stored in a single block of memory in row or
      * column major order, with the exact number of elements matching the number of rows and columns.
      *
      * We can take advantage of this for performance.
      *
      * Originally checked `(isDenseRowMajor || isDenseColMajor) && raw.size == numel`. The array length is now baked
      * into `layout.dataLength` at construction time (vecxt/issues/105, check C6a): every checked factory reads it once
      * and stores it in the `Layout`, so this predicate is no longer generic — it reads only `Int` fields.
      */
    @Thin
    def hasSimpleContiguousMemoryLayout: Boolean = layout.hasSimpleContiguousMemoryLayout

    /** Runtime element type of the backing store - `double` for a specialised `Matrix[Double]`, `java.lang.Object` for
      * one whose data got boxed into an `Object[]`. See `NDArray#elementClass` for why this is exposed rather than
      * asserted in the constructor, and `specialisation.test.scala` for what asserts it.
      */
    def elementClass: Class[?] = raw.getClass.getComponentType

    /** Returns the layout description string. Delegates to [[Layout.toString]].
      *
      * Renamed from `layout` (which now refers to the [[Layout]] value) to `layoutString`. The string format is
      * unchanged: "rows: …, cols: …, rowStride: …, colStride: …, offset: …, data length: …".
      */
    def layoutString: String = layout.toString

    // Selections are members, with no `using` clause, because the compiler rewrites `m(rows, cols) += x` to
    // `m(rows, cols) = m(rows, cols) + x` only for members. As extension methods they would not take part.

    /** The selected rows and columns, as a view: writing to it changes this matrix. An empty selection is a copy. */
    @targetName("slice")
    def apply(rows: SliceExtender, cols: SliceExtender): Matrix[A] = MatrixInstance.select(this, rows, cols)

    /** One column, as a view. */
    @targetName("sliceColumn")
    def apply(rows: SliceExtender, col: Int): Matrix[A] = MatrixInstance.select(this, rows, Array(col))

    /** One row, as a view. */
    @targetName("sliceRow")
    def apply(row: Int, cols: SliceExtender): Matrix[A] = MatrixInstance.select(this, Array(row), cols)

    /** Selects any rows and columns: an `Array[Int]` may be out of order, repeated or sparse. A view if its indices are
      * consecutive, else a dense column-major copy.
      *
      * Either way `m(Array(0, 2), ::) += x` changes `m`, as do `-=`, `*=` and `/=`: see [[SelectedMatrix]]. A position
      * selected twice is changed once.
      *
      * {{{
      * val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 3, 2)
      * m(Array(0, 2), ::) += 10.0
      * m // => [[11.0, 14.0], [2.0, 5.0], [13.0, 16.0]]
      * }}}
      */
    @targetName("select")
    def apply(rows: RangeExtender, cols: RangeExtender): SelectedMatrix[A] = MatrixInstance.select(this, rows, cols)

    /** Any rows of one column. */
    @targetName("selectColumn")
    def apply(rows: RangeExtender, col: Int): SelectedMatrix[A] = MatrixInstance.select(this, rows, Array(col))

    /** Any columns of one row. */
    @targetName("selectRow")
    def apply(row: Int, cols: RangeExtender): SelectedMatrix[A] = MatrixInstance.select(this, Array(row), cols)

    /** Sets the selected rows and columns to `values`, in place. `values` must have the shape of the selection; if it
      * does not, nothing is changed.
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("updateSelected")
    def update(rows: RangeExtender, cols: RangeExtender, values: Matrix[A]): Unit =
      MatrixInstance.assignSelected(this, rows, cols, values)

    /** Sets any rows of one column, in place. */
    @targetName("updateSelectedColumn")
    def update(rows: RangeExtender, col: Int, values: Matrix[A]): Unit =
      MatrixInstance.assignSelected(this, rows, Array(col), values)

    /** Sets any columns of one row, in place. */
    @targetName("updateSelectedRow")
    def update(row: Int, cols: RangeExtender, values: Matrix[A]): Unit =
      MatrixInstance.assignSelected(this, Array(row), cols, values)
  end Matrix

  /** What `m(Array(0, 2), ::)` returns: an ordinary `Matrix`, which may be a copy of the selected elements.
    *
    * Its type differs only so that `m(Array(0, 2), ::) += x` can change `m`, as [[vecxt.ndarray.SelectedNDArray]] does
    * for `NDArray`. After `val s = m(Array(0, 2), ::)`, `s += x` is a compile error. To change only the copy, use
    * `val s = m(Array(0, 2), ::).deepCopy`.
    */
  opaque type SelectedMatrix[A] <: Matrix[A] = Matrix[A]

  private[vecxt] object SelectedMatrix:
    def apply[A](m: Matrix[A]): SelectedMatrix[A] = m
  end SelectedMatrix

  object Matrix:

    def apply[A](
        raw: Array[A],
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int = 0
    ): Matrix[A] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(
        raw = raw,
        layout = new Layout(rows, cols, rowStride, colStride, offset, genericArray.length(raw), Layout.Strided)
      )
    end apply

    // Concrete overloads of the constructor above (vecxt/issues/105, check C6a): overload resolution
    // picks these over the generic `apply[A]` whenever the caller already holds a concretely-typed
    // array, which routes the call into strideMatInstantiateCheck's matching concrete overload instead
    // of its generic one. This only fixes the check *inside this factory* - Matrix's own constructor
    // body (`hasSimpleContiguousMemoryLayout`) stays generic regardless, since it's the same single
    // compiled class either way; see the comment on that field.
    def apply(raw: Array[Double], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Double] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    def apply(raw: Array[Float], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Float] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    def apply(raw: Array[Int], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Int] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    def apply(raw: Array[Long], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Long] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    def apply(
        raw: Array[Boolean],
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int
    ): Matrix[Boolean] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** Constructs a checked `Matrix` from an existing [[Layout]]. Throws `IllegalArgumentException` if
      * `raw.length != layout.dataLength` — that mismatch would mean the array is too small (or too large) for the
      * layout that was promised at construction time. Also delegates to [[strideMatInstantiateCheck]] to verify that
      * every element reachable via the layout's strides and offset falls within `raw`'s bounds.
      */
    def apply[A](raw: Array[A], layout: Layout): Matrix[A] =
      val len = genericArray.length(raw)
      if len != layout.dataLength then
        throw new IllegalArgumentException(
          s"raw array length $len does not match layout.dataLength ${layout.dataLength}"
        )
      end if
      strideMatInstantiateCheck(raw, layout.rows, layout.cols, layout.rowStride, layout.colStride, layout.offset)
      new Matrix(raw, layout)
    end apply

    def apply[A](raw: Array[A], dim: RowCol): Matrix[A] =
      dimMatInstantiateCheck(raw, dim)

      new Matrix(
        raw = raw,
        layout = new Layout(dim._1, dim._2, 1, dim._1, 0, genericArray.length(raw), Layout.Strided)
      )
    end apply

    /** Assumes column major order.
      *
      * @param raw
      * @param rows
      * @param cols
      * @param boundsCheck
      * @return
      */
    def apply[A](raw: Array[A], rows: Row, cols: Col): Matrix[A] =
      dimMatInstantiateCheck(raw, (rows, cols))
      new Matrix(
        raw = raw,
        layout = new Layout(rows, cols, 1, rows, 0, genericArray.length(raw), Layout.Strided)
      )
    end apply

    def apply[A](dim: RowCol, raw: Array[A]): Matrix[A] =
      Matrix(raw, dim._1, dim._2)
    end apply

    /** Unchecked internal constructor — use only when the invariant `raw.length == layout.dataLength` has already been
      * proven at the call site (e.g., the array was just created with exactly that length, or it comes from an existing
      * checked `Matrix`). Mirrors `ndarray.mkNDArray`.
      */
    private[vecxt] def mkMatrix[A](raw: Array[A], layout: Layout): Matrix[A] = new Matrix(raw, layout)
  end Matrix

  extension [A](m: Matrix[A])

    // transparent inline def refinedRaw = m.raw

    def shape: RowCol = (m.rows, m.cols)

    // inline def rows: Row = m._2

    // inline def cols: Col = m._3

    // inline def numel: Int = m.raw.length

  end extension

end matrix
