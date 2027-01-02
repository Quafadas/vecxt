package vecxt

import scala.reflect.ClassTag

import vecxt.ndarray.*
import vecxt.ndarrayOps.readableWhileWriting

/** Elementwise loops for operands which are views: slices, transposes, or arrays stretched by broadcasting.
  *
  * Everything taking a function is `inline`, so that each operation gets loops of its own. Expand each one in a method
  * that does nothing else, to keep its callers small. The loops over one run are in [[ElementwiseRuns]].
  *
  * A `kernel` handles one run, and is called as `kernel(x, px, sx, y, py, sy, out, po, len)`: `len` elements, where
  * operand `x` starts at position `px` of its data and advances by `sx`, `y` likewise, and the results go to adjacent
  * elements of `out` from `po`. A step can be 0, for a stretched axis or a number, or negative.
  *
  * Nothing here compares shapes. Callers must have checked that two operands have the same shape.
  */
private[vecxt] object NDArrayElementwise:

  /** Splits two operands of the same shape into runs, in column-major order: elements a fixed step apart in each.
    *
    * A run covers the first axis, and each axis after it for as long as both operands carry on in the same steps. A
    * block of whole columns is one run, for example.
    *
    * A new object is at the first run. There are `numel / length` runs: call [[next]] between them, and not at all if
    * the arrays have no elements. A 0-d array is one run of one element.
    */
  final private[vecxt] class Runs(a: NDArray[?], b: NDArray[?]):
    private val shape = a.shape
    private val stridesA = a.strides
    private val stridesB = b.strides

    /** Elements in a run. */
    var length = 1

    /** How far apart neighbours in a run are in the data of each operand. */
    var stepA = 1
    var stepB = 1

    /** Where the current run starts in the data of each operand. */
    var posA: Int = a.offset
    var posB: Int = b.offset

    // The first axis which is not part of a run.
    private var outer = 0

    locally {
      var joins = true
      while joins && outer < shape.length do
        val size = shape(outer)
        // An axis of length 1 is never stepped along, so its strides do not matter.
        if size != 1 then
          if length == 1 then
            stepA = stridesA(outer)
            stepB = stridesB(outer)
            length = size
          else if stridesA(outer) == stepA * length && stridesB(outer) == stepB * length then length *= size
          else joins = false
        end if
        if joins then outer += 1
        end if
      end while
    }

    private val coord = new Array[Int](shape.length - outer)

    /** Moves `posA` and `posB` to the next run. After the last run it returns to the first. */
    def next(): Unit =
      var k = outer
      var carry = true
      while carry && k < shape.length do
        val c = coord(k - outer) + 1
        posA += stridesA(k)
        posB += stridesB(k)
        if c < shape(k) then
          coord(k - outer) = c
          carry = false
        else
          coord(k - outer) = 0
          posA -= stridesA(k) * shape(k)
          posB -= stridesB(k) * shape(k)
          k += 1
        end if
      end while
    end next
  end Runs

  /** One run of `f(x, y)`: `len` elements, each operand starting at its `p` and advancing by its `s`, written to
    * adjacent elements of `out` from `po`. Starts at element `from` of the run.
    *
    * A loop for each of the usual steps, because a compiler can only vectorise a step it knows.
    *
    * `po` is where element 0 of the run goes, so with `from` above 0 the first write is to `po + from`. That lets a
    * SIMD loop leave its last few elements to this one. `f` may be expanded several times.
    */
  inline def run[A, B, C](
      x: Array[A],
      px: Int,
      sx: Int,
      y: Array[B],
      py: Int,
      sy: Int,
      out: Array[C],
      po: Int,
      from: Int,
      len: Int
  )(inline f: (A, B) => C): Unit =
    var ix = px + from * sx
    var iy = py + from * sy
    var o = po + from
    val end = po + len
    if sx == 1 && sy == 1 then
      while o < end do
        out(o) = f(x(ix), y(iy))
        ix += 1
        iy += 1
        o += 1
      end while
    else if sx == 1 && sy == 0 && o < end then
      val yi = y(iy)
      while o < end do
        out(o) = f(x(ix), yi)
        ix += 1
        o += 1
      end while
    else if sx == 0 && sy == 1 && o < end then
      val xi = x(ix)
      while o < end do
        out(o) = f(xi, y(iy))
        iy += 1
        o += 1
      end while
    else
      while o < end do
        out(o) = f(x(ix), y(iy))
        ix += sx
        iy += sy
        o += 1
      end while
    end if
  end run

  /** Fills `out` in column-major order, a run at a time: `kernel(x, px, sx, y, py, sy, out, po, len)`.
    *
    * `a` and `b` must have the same shape, and `out` at least `a.numel` elements. If `out` is also the data of an
    * operand, each element must be read before it is overwritten: [[zipInPlace]] sees to that.
    */
  inline def fill[A, C](a: NDArray[A], b: NDArray[A], out: Array[C])(
      inline kernel: (Array[A], Int, Int, Array[A], Int, Int, Array[C], Int, Int) => Unit
  ): Unit =
    val n = a.numel
    if n > 0 then
      val runs = new Runs(a, b)
      val len = runs.length
      var o = 0
      while o < n do
        kernel(a.data, runs.posA, runs.stepA, b.data, runs.posB, runs.stepB, out, o, len)
        o += len
        if o < n then runs.next()
        end if
      end while
    end if
  end fill

  /** An operation on two arrays of the same shape. The result is new, dense and column-major. */
  inline def zip[A, C: ClassTag](a: NDArray[A], b: NDArray[A])(
      inline kernel: (Array[A], Int, Int, Array[A], Int, Int, Array[C], Int, Int) => Unit
  ): NDArray[C] =
    val out = new Array[C](a.numel)
    fill(a, b, out)(kernel)
    dense(out, a)
  end zip

  /** An operation on an array and the one element of `s`, which the kernel sees as `y` with a step of 0. The result is
    * new, dense and column-major.
    */
  inline def zipNumber[A, C: ClassTag](a: NDArray[A], s: Array[A])(
      inline kernel: (Array[A], Int, Int, Array[A], Int, Int, Array[C], Int, Int) => Unit
  ): NDArray[C] =
    val out = new Array[C](a.numel)
    fill(a, a, out)((x, px, sx, _, _, _, o, po, len) => kernel(x, px, sx, s, 0, 0, o, po, len))
    dense(out, a)
  end zipNumber

  /** Sets `a`, which must be contiguous, to the result of an operation on `a` and `b`.
    *
    * `b` must have the same shape. It may share memory with `a`, as in `a += a.T`: it is then copied first.
    */
  inline def zipInPlace[A: ClassTag](a: NDArray[A], b: NDArray[A])(
      inline kernel: (Array[A], Int, Int, Array[A], Int, Int, Array[A], Int, Int) => Unit
  ): Unit =
    val y = readableWhileWriting(b, a)
    // `fill` writes in column-major order, so swap the axes of a row-major target.
    val colMajor = a.isColMajor
    fill(if colMajor then a else reversedAxes(a), if colMajor then y else reversedAxes(y), a.data)(kernel)
  end zipInPlace

  /** `f` of each element, once for each and in column-major order. The result is new, dense and column-major. */
  inline def map[A, C: ClassTag](a: NDArray[A])(inline f: A => C): NDArray[C] =
    val out = new Array[C](a.numel)
    fill(a, a, out)((x, px, sx, _, _, _, o, po, len) =>
      var ix = px
      var to = po
      val end = po + len
      if sx == 1 then
        while to < end do
          o(to) = f(x(ix))
          ix += 1
          to += 1
        end while
      else
        while to < end do
          o(to) = f(x(ix))
          ix += sx
          to += 1
        end while
      end if
    )
    dense(out, a)
  end map

  /** Whether to copy a view so as to use the SIMD version of a function which is slow one element at a time. */
  def worthCopying(a: NDArray[?]): Boolean = RunReductions.HasSimd && a.numel >= 32

  /** Wraps `out`, without copying it, as a column-major array of the shape of `like`. */
  private[vecxt] def dense[C](out: Array[C], like: NDArray[?]): NDArray[C] =
    mkNDArray(out, like.shape.clone(), colMajorStrides(like.shape), 0)

  /** A view of `a` with its axes in the opposite order, which makes a row-major array column-major. */
  private[vecxt] def reversedAxes[A](a: NDArray[A]): NDArray[A] =
    mkNDArray(a.data, a.shape.reverse, a.strides.reverse, a.offset)

end NDArrayElementwise
