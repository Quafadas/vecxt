package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.annotations.Thin
import vecxt.broadcast.ShapeMismatchException
import vecxt.broadcast.sameShape
import vecxt.ndarray.*
import vecxt.rangeExtender.MatrixRange.*

object ndarrayOps:
  def sameAndContiguousMemoryLayout(a: NDArray[?], b: NDArray[?]): Boolean =
    (a.isColMajor && b.isColMajor) || (a.isRowMajor && b.isRowMajor)

  /** `b`, or a copy of it if it shares memory with `target`. A loop which writes `target` while reading `b` in another
    * order would otherwise read elements it had already overwritten, as in `a += a.T`.
    */
  private[vecxt] def readableWhileWriting[A: ClassTag](b: NDArray[A], target: NDArray[?]): NDArray[A] =
    if b.data eq target.data then mkNDArray(b.toArray, b.shape, colMajorStrides(b.shape), 0)
    else b

  private def wrongSelectorCount(ndim: Int, selectors: Seq[RangeExtender]): InvalidNDArray =
    val hint = selectors match
      case Seq(_: Array[Int]) =>
        ". An Array[Int] selects positions along one axis: to read or write one element by its coordinates, use `at` or `setAt`"
      case _ => ""
    InvalidNDArray(s"Expected $ndim selectors for ndim=$ndim, got ${selectors.length}$hint")
  end wrongSelectorCount

  /** `arr(selectors)`: a view if every selector allows it, else a dense column-major copy. */
  private[vecxt] def select[A](arr: NDArray[A], selectors: Seq[RangeExtender]): NDArray[A] =
    if selectors.length != arr.ndim then throw wrongSelectorCount(arr.ndim, selectors)
    end if

    // Validate bounds and determine if the result can be a view
    var isView = true
    var k = 0
    while k < arr.ndim do
      selectionCheck(selectors(k), arr.shape(k))
      selectors(k) match
        case _: ::.type    => // always a view
        case _: Range      => // a view: its step goes into the stride
        case _: Array[Int] => isView = false
      end match
      k += 1
    end while

    // Compute output shape from selectors
    val newShape = new Array[Int](arr.ndim)
    k = 0
    while k < arr.ndim do
      newShape(k) = selectors(k) match
        case _: ::.type    => arr.shape(k)
        case r: Range      => r.length
        case a: Array[Int] => a.length
      k += 1
    end while

    if isView then
      val newStrides = arr.strides.clone()
      var newOffset = arr.offset
      k = 0
      while k < arr.ndim do
        val start = selectors(k) match
          case _: ::.type => 0
          case r: Range   =>
            if r.length > 1 then newStrides(k) *= r.step
            end if
            if r.isEmpty then 0 else r.start
            end if
          case _: Array[Int] => 0 // not a view
        newOffset += start * arr.strides(k)
        k += 1
      end while
      mkNDArray(arr.data, newShape, newStrides, newOffset)
    else
      // Copy/gather path
      val axes = new Array[Array[Int]](arr.ndim)
      k = 0
      while k < arr.ndim do
        axes(k) = selectors(k) match
          case _: ::.type => IndexedCopy.offsets(arr.shape(k), arr.strides(k))
          case selector   => IndexedCopy.offsets(range(selector, arr.shape(k)), arr.strides(k))
        k += 1
      end while
      val out = ClassTag[A](arr.elementClass).newArray(shapeProduct(newShape))
      IndexedCopy(arr.data, arr.offset, axes, out)
      mkNDArray(out, newShape, colMajorStrides(newShape), 0)
    end if
  end select

  /** `arr(selectors) = values`. Everything is checked before the first write. */
  private[vecxt] def assignSelected[A](arr: NDArray[A], selectors: Seq[RangeExtender], values: NDArray[A]): Unit =
    if selectors.length != arr.ndim then throw wrongSelectorCount(arr.ndim, selectors)
    end if
    if !arr.isContiguous then throw InvalidNDArray("Assignment to a selection requires a contiguous NDArray")
    end if
    val shape = new Array[Int](arr.ndim)
    val axes = new Array[Array[Int]](arr.ndim)
    var k = 0
    while k < arr.ndim do
      selectionCheck(selectors(k), arr.shape(k))
      shape(k) = selectedCount(selectors(k), arr.shape(k))
      axes(k) = IndexedCopy.offsets(range(selectors(k), arr.shape(k)), arr.strides(k))
      k += 1
    end while
    if values.ndim != 0 && !sameShape(values.shape, shape) then
      throw ShapeMismatchException(
        s"Assignment to a selection of shape [${shape.mkString(",")}] needs values of the same shape or a 0-d array, not [${values.shape.mkString(",")}]."
      )
    end if
    val spread =
      if values.ndim == 0 then mkNDArray(values.data, shape, new Array[Int](arr.ndim), values.offset) else values
    val dense = spread.isColMajor && !(spread.data eq arr.data)
    val src = if dense then spread.data else spread.toArray(using ClassTag(arr.elementClass))
    IndexedCopy.scatter(src, arr.data, arr.offset, axes)
  end assignSelected

  extension [A](arr: NDArray[A])

    // ── Element read (apply) ────────────────────────────────────────────────

    /** Read a single element from a 1D NDArray. */
    inline def apply(i0: Int): A =

      if arr.ndim != 1 then throw InvalidNDArray(s"Rank mismatch: expected ndim=1, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if

      arr.data(arr.offset + i0 * arr.strides(0))
    end apply

    /** Read a single element from a 2D NDArray (col-major: first index = row, second = column). */
    inline def apply(i0: Int, i1: Int): A =

      if arr.ndim != 2 then throw InvalidNDArray(s"Rank mismatch: expected ndim=2, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if

      arr.data(arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1))
    end apply

    /** Read a single element from a 3D NDArray. */
    inline def apply(i0: Int, i1: Int, i2: Int): A =
      if arr.ndim != 3 then throw InvalidNDArray(s"Rank mismatch: expected ndim=3, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if
      if i2 < 0 || i2 >= arr.shape(2) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i2 out of bounds for dim 2 of size ${arr.shape(2)}"
        )
      end if
      arr.data(arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1) + i2 * arr.strides(2))
    end apply

    /** Read a single element from a 4D NDArray. */
    inline def apply(i0: Int, i1: Int, i2: Int, i3: Int): A =

      if arr.ndim != 4 then throw InvalidNDArray(s"Rank mismatch: expected ndim=4, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if
      if i2 < 0 || i2 >= arr.shape(2) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i2 out of bounds for dim 2 of size ${arr.shape(2)}"
        )
      end if
      if i3 < 0 || i3 >= arr.shape(3) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i3 out of bounds for dim 3 of size ${arr.shape(3)}"
        )
      end if
      arr.data(
        arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1) + i2 * arr.strides(2) + i3 * arr.strides(3)
      )
    end apply

    /** The element at the given coordinates, one for each axis. For an array of any number of axes.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.at(Array(1, 2)) // => 6
      * }}}
      *
      * `a(Array(...))` is something else: there an `Array[Int]` selects positions along an axis. See [[gather]].
      *
      * @throws vecxt.InvalidNDArray
      *   if there is not exactly one index for each axis
      * @throws java.lang.IndexOutOfBoundsException
      *   if an index is negative or too large
      */
    inline def at(indices: Array[Int]): A =
      indexNDArrayCheck(arr, indices)
      var pos = arr.offset
      var k = 0
      while k < indices.length do
        pos += indices(k) * arr.strides(k)
        k += 1
      end while
      arr.data(pos)
    end at

    /** Read the single element of a 0-d NDArray. */
    inline def scalar: A =
      if arr.ndim != 0 then throw InvalidNDArray(s"scalar accessor requires ndim=0, got ndim=${arr.ndim}")
      end if
      arr.data(arr.offset)
    end scalar

    // ── Element write (update) ──────────────────────────────────────────────

    /** Write a single element in a 1D NDArray. */
    inline def update(i0: Int, value: A): Unit =
      if arr.ndim != 1 then throw InvalidNDArray(s"Rank mismatch: expected ndim=1, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      arr.data(arr.offset + i0 * arr.strides(0)) = value
    end update

    /** Write a single element in a 2D NDArray. */
    inline def update(i0: Int, i1: Int, value: A): Unit =

      if arr.ndim != 2 then throw InvalidNDArray(s"Rank mismatch: expected ndim=2, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if
      arr.data(arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1)) = value
    end update

    /** Write a single element in a 3D NDArray. */
    inline def update(i0: Int, i1: Int, i2: Int, value: A): Unit =

      if arr.ndim != 3 then throw InvalidNDArray(s"Rank mismatch: expected ndim=3, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if
      if i2 < 0 || i2 >= arr.shape(2) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i2 out of bounds for dim 2 of size ${arr.shape(2)}"
        )
      end if
      arr.data(arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1) + i2 * arr.strides(2)) = value
    end update

    /** Write a single element in a 4D NDArray. */
    inline def update(i0: Int, i1: Int, i2: Int, i3: Int, value: A): Unit =

      if arr.ndim != 4 then throw InvalidNDArray(s"Rank mismatch: expected ndim=4, got ndim=${arr.ndim}")
      end if
      if i0 < 0 || i0 >= arr.shape(0) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i0 out of bounds for dim 0 of size ${arr.shape(0)}"
        )
      end if
      if i1 < 0 || i1 >= arr.shape(1) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i1 out of bounds for dim 1 of size ${arr.shape(1)}"
        )
      end if
      if i2 < 0 || i2 >= arr.shape(2) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i2 out of bounds for dim 2 of size ${arr.shape(2)}"
        )
      end if
      if i3 < 0 || i3 >= arr.shape(3) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index $i3 out of bounds for dim 3 of size ${arr.shape(3)}"
        )
      end if
      arr.data(
        arr.offset + i0 * arr.strides(0) + i1 * arr.strides(1) + i2 * arr.strides(2) + i3 * arr.strides(3)
      ) = value
    end update

    /** Sets the selected elements to `values`, which has the shape of the selection, or is 0-d, which sets them all to
      * the same value. Changes this array in place, which must be contiguous. If `values` does not fit, nothing is
      * changed.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if `values` does not fit
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("updateSelected1")
    def update(s0: RangeExtender, values: NDArray[A]): Unit =
      assignSelected(arr, Seq(s0), values)

    @targetName("updateSelected2")
    def update(s0: RangeExtender, s1: RangeExtender, values: NDArray[A]): Unit =
      assignSelected(arr, Seq(s0, s1), values)

    @targetName("updateSelected3")
    def update(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, values: NDArray[A]): Unit =
      assignSelected(arr, Seq(s0, s1, s2), values)

    @targetName("updateSelected4")
    def update(s0: RangeExtender, s1: RangeExtender, s2: RangeExtender, s3: RangeExtender, values: NDArray[A]): Unit =
      assignSelected(arr, Seq(s0, s1, s2, s3), values)

    /** Sets the element at the given coordinates, one for each axis. The counterpart of [[at]].
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.setAt(Array(1, 2), 60)
      * a // => [[1, 3, 5], [2, 4, 60]]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if there is not exactly one index for each axis
      * @throws java.lang.IndexOutOfBoundsException
      *   if an index is negative or too large
      */
    inline def setAt(indices: Array[Int], value: A): Unit =
      indexNDArrayCheck(arr, indices)
      var pos = arr.offset
      var k = 0
      while k < indices.length do
        pos += indices(k) * arr.strides(k)
        k += 1
      end while
      arr.data(pos) = value
    end setAt

    /** Write the single element of a 0-d NDArray. */
    inline def setScalar(value: A): Unit =

      if arr.ndim != 0 then throw InvalidNDArray(s"setScalar requires ndim=0, got ndim=${arr.ndim}")
      end if
      arr.data(arr.offset) = value
    end setScalar

    // ── Slice (view, no copy) ───────────────────────────────────────────────

    /** Returns a view of `arr` with dimension `dim` restricted to `[start, end)`.
      *
      * The returned NDArray shares the backing `data` — mutation through the view is visible in the original.
      */
    // ── View constructors: generic in signature, never touching an element ──
    //
    // These seven were `inline` because `A` is in scope, which is the wrong question — the policy in
    // site/docs/blog/2026-07-28-Inlining.md asks whether a method is generic *at the point where it touches an
    // element*. None of them touches one: they read and build `shape` and `strides`, which are `Array[Int]` and never
    // abstract, then hand `arr.data` on by reference. `arraylength` and `iaload` throughout, no `ScalaRunTime`.
    //
    // `toArray`, `reshape` and `flatten` do copy elements, but through `IndexedCopy`, which recovers the concrete array
    // type before it reads one.
    //
    // No `@HotPath` or `@Thin` here except on the one-call forwarder. The loops below run once per *dimension*, not
    // once per element, so `@HotPath` would be the wrong claim, and a loop of any kind rules out `@Thin`. The
    // annotation vocabulary has no slot for shape arithmetic, and inventing one is not this change's job.
    def slice(dim: Int, start: Int, end: Int): NDArray[A] =

      if dim < 0 || dim >= arr.ndim then throw InvalidNDArray(s"Dimension $dim out of range [0, ${arr.ndim})")
      end if
      if start < 0 || start >= arr.shape(dim) then
        throw InvalidNDArray(s"Start $start out of range [0, ${arr.shape(dim)})")
      end if
      if end <= start || end > arr.shape(dim) then
        throw InvalidNDArray(
          s"End $end invalid: must satisfy start ($start) < end <= dim_size (${arr.shape(dim)})"
        )
      end if
      val newShape = arr.shape.clone()
      newShape(dim) = end - start
      val newOffset = arr.offset + start * arr.strides(dim)
      mkNDArray(arr.data, newShape, arr.strides.clone(), newOffset)
    end slice

    // ── Transpose / T ──────────────────────────────────────────────────────

    /** Swap the two axes of a 2D NDArray (zero-copy view). */
    def T: NDArray[A] =
      if arr.ndim != 2 then throw InvalidNDArray(s"T requires ndim=2, got ndim=${arr.ndim}")
      end if
      mkNDArray(
        arr.data,
        Array(arr.shape(1), arr.shape(0)),
        Array(arr.strides(1), arr.strides(0)),
        arr.offset
      )
    end T

    /** Permute the dimensions of the NDArray according to `perm` (zero-copy view).
      *
      * `perm` must be a permutation of `0 until ndim`.
      */
    def transpose(perm: Array[Int]): NDArray[A] =

      if perm.length != arr.ndim then
        throw InvalidNDArray(
          s"Permutation length (${perm.length}) must match ndim (${arr.ndim})"
        )
      end if
      val seen = new Array[Boolean](arr.ndim)
      var k = 0
      while k < perm.length do
        if perm(k) < 0 || perm(k) >= arr.ndim then
          throw InvalidNDArray(s"Permutation value ${perm(k)} out of range [0, ${arr.ndim})")
        end if
        if seen(perm(k)) then throw InvalidNDArray(s"Permutation has duplicate value ${perm(k)}")
        end if
        seen(perm(k)) = true
        k += 1
      end while

      val newShape = new Array[Int](arr.ndim)
      val newStrides = new Array[Int](arr.ndim)
      k = 0
      while k < arr.ndim do
        newShape(k) = arr.shape(perm(k))
        newStrides(k) = arr.strides(perm(k))
        k += 1
      end while
      mkNDArray(arr.data, newShape, newStrides, arr.offset)
    end transpose

    // ── Reshape ────────────────────────────────────────────────────────────

    /** Returns an NDArray with a different shape but the same total number of elements.
      *
      * If the array is already dense column-major, returns a zero-copy view. Otherwise a column-major copy is made
      * first.
      */
    def reshape(newShape: Array[Int])(using ct: ClassTag[A]): NDArray[A] =

      shapeCheck(newShape)
      if shapeProduct(newShape) != arr.numel then
        throw InvalidNDArray(
          s"Cannot reshape array of ${arr.numel} elements to shape [${newShape.mkString(",")}]"
        )
      end if
      if arr.isColMajor then
        // Fast path: isColMajor guarantees offset==0, dense col-major strides, and data.length==numel,
        // so we can safely reuse the backing array and assign new col-major strides.
        mkNDArray(arr.data, newShape.clone(), colMajorStrides(newShape), 0)
      else
        // Copy to contiguous col-major order first (handles row-major and strided views).
        val contiguous = arr.toArray
        mkNDArray(contiguous, newShape.clone(), colMajorStrides(newShape), 0)
      end if
    end reshape

    // ── Squeeze / Unsqueeze ────────────────────────────────────────────────

    /** Remove all dimensions of size 1 (zero-copy view). */
    def squeeze: NDArray[A] =
      var count = 0
      var i = 0
      while i < arr.ndim do
        if arr.shape(i) != 1 then count += 1
        end if
        i += 1
      end while
      val newShape = new Array[Int](count)
      val newStrides = new Array[Int](count)
      var j = 0
      i = 0
      while i < arr.ndim do
        if arr.shape(i) != 1 then
          newShape(j) = arr.shape(i)
          newStrides(j) = arr.strides(i)
          j += 1
        end if
        i += 1
      end while
      mkNDArray(arr.data, newShape, newStrides, arr.offset)
    end squeeze

    /** Remove dimension `dim`, which must have size 1 (zero-copy view). */
    def squeeze(dim: Int): NDArray[A] =

      if dim < 0 || dim >= arr.ndim then throw InvalidNDArray(s"Dimension $dim out of range [0, ${arr.ndim})")
      end if
      if arr.shape(dim) != 1 then
        throw InvalidNDArray(
          s"Cannot squeeze dimension $dim of size ${arr.shape(dim)}: size must be 1"
        )
      end if
      val newShape = new Array[Int](arr.ndim - 1)
      val newStrides = new Array[Int](arr.ndim - 1)
      var j = 0
      var i = 0
      while i < arr.ndim do
        if i != dim then
          newShape(j) = arr.shape(i)
          newStrides(j) = arr.strides(i)
          j += 1
        end if
        i += 1
      end while
      mkNDArray(arr.data, newShape, newStrides, arr.offset)
    end squeeze

    /** Insert a size-1 dimension at position `dim` (zero-copy view).
      *
      * `dim` must be in `[0, ndim]`.
      */
    def unsqueeze(dim: Int): NDArray[A] =

      if dim < 0 || dim > arr.ndim then throw InvalidNDArray(s"Dimension $dim out of range [0, ${arr.ndim}]")
      end if
      val newNdim = arr.ndim + 1
      val newShape = new Array[Int](newNdim)
      val newStrides = new Array[Int](newNdim)
      var i = 0
      while i < dim do
        newShape(i) = arr.shape(i)
        newStrides(i) = arr.strides(i)
        i += 1
      end while
      newShape(dim) = 1
      // Stride=1 for a size-1 dimension is always safe: we never move more than 0
      // steps in that dimension, so the stride value is irrelevant for data access.
      newStrides(dim) = 1
      i = dim + 1
      while i < newNdim do
        newShape(i) = arr.shape(i - 1)
        newStrides(i) = arr.strides(i - 1)
        i += 1
      end while
      mkNDArray(arr.data, newShape, newStrides, arr.offset)
    end unsqueeze

    /** Alias for `unsqueeze`. */
    @Thin
    def expandDims(dim: Int): NDArray[A] =
      arr.unsqueeze(dim)

    // ── Flatten ────────────────────────────────────────────────────────────

    /** Returns the elements as a 1D array, in column-major order.
      *
      * If the array is dense column-major this is a zero-copy view. Otherwise, row-major arrays included, the elements
      * are copied.
      */
    def flatten(using ct: ClassTag[A]): NDArray[A] =
      val data = if arr.isColMajor then arr.data else arr.toArray
      mkNDArray(data, Array(arr.numel), Array(1), 0)
    end flatten

    // ── Multi-dimensional slice/select ─────────────────────────────────────

    /** Multi-dimensional slice/select. One selector per dimension.
      *
      *   - `::` → keep entire dimension (zero-copy)
      *   - `Range` → slice with any step, also backwards (zero-copy)
      *
      * The result is a view: writing to it changes `arr`. Use [[deepCopy]] for a result that is always independent.
      *
      * Number of selectors must equal `arr.ndim`. Always validates bounds.
      */
    @targetName("sliceAll")
    def apply(selectors: SliceExtender*): NDArray[A] = select(arr, selectors)

    /** Multi-dimensional slice/select, where a selector may also be an `Array[Int]` → gather. If any selector is one,
      * the result is a copy.
      *
      * For one to four axes, `a(selectors) += x` changes `a` also when the selection is a copy. For any other number,
      * it does not compile.
      */
    @targetName("selectAll")
    def apply(selectors: RangeExtender*): SelectedNDArray[A] = SelectedNDArray(select(arr, selectors))

    /** The elements of a 1-d array at the given positions, in the order of the positions, as a new array. A position
      * may be repeated.
      *
      * `v(indices)` selects the same elements.
      *
      * {{{
      * val v = NDArray(Array(5.0, 6.0, 7.0), Array(3))
      * v.gather(Array(2, 0, 0)) // => [7.0, 5.0, 5.0]
      * v.gather(Array(2)) // => [7.0]
      * }}}
      *
      * For more axes, give one selector for each: `a(Array(0, 2), ::)`. To read one element by its coordinates, use
      * [[at]].
      *
      * @param indices
      *   positions in this array, counted from 0
      * @throws vecxt.InvalidNDArray
      *   if this array is not 1-d
      * @throws java.lang.IndexOutOfBoundsException
      *   if a position is negative or too large
      */
    def gather(indices: Array[Int]): NDArray[A] = select(arr, Seq(indices))

    // ── toArray ────────────────────────────────────────────────────────────

    /** Materialise to a contiguous `Array[A]` in column-major order.
      *
      * If the array is already dense col-major with offset=0, returns a clone of the backing data.
      */
    def toArray(using ct: ClassTag[A]): Array[A] =
      val out = new Array[A](arr.numel)
      if arr.isColMajor then System.arraycopy(arr.data, 0, out, 0, arr.numel)
      else
        val axes = new Array[Array[Int]](arr.ndim)
        var k = 0
        while k < arr.ndim do
          axes(k) = IndexedCopy.offsets(arr.shape(k), arr.strides(k))
          k += 1
        end while
        IndexedCopy(arr.data, arr.offset, axes, out)
      end if
      out
    end toArray

    /** An independent copy, dense and column-major. Writing to it never changes `arr`, even if `arr` is a view. */
    def deepCopy(using ct: ClassTag[A]): NDArray[A] =
      mkNDArray(arr.toArray, arr.shape.clone(), colMajorStrides(arr.shape), 0)
    end deepCopy

  end extension

end ndarrayOps
