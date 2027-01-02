package vecxt

/** One run of an elementwise operation (see [[NDArrayElementwise]]). JS and Native have no SIMD here.
  *
  * Each method handles one run of `len` elements. `x` starts at index `px` and advances by `sx`, and `y` likewise. The
  * results go to adjacent elements of `out`, from index `po`. A step of 0 repeats one element, which is how a number is
  * passed. Nothing is checked, so the caller must make sure that every index is in range and that `len` is not 0.
  */
private[vecxt] object ElementwiseRuns:
  import NDArrayElementwise.run

  /** `x + y` for one run of `Double`. */
  def add(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Double],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ + _)

  /** `x - y` for one run of `Double`. */
  def subtract(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Double],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ - _)

  /** `x * y` for one run of `Double`. */
  def multiply(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Double],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ * _)

  /** `x / y` for one run of `Double`. Dividing by zero gives an infinity or NaN. */
  def divide(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Double],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ / _)

  /** `x > y` for one run of `Double`. False if either is NaN. */
  def greater(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ > _)

  /** `x >= y` for one run of `Double`. False if either is NaN. */
  def greaterOrEqual(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ >= _)

  /** `x == y` for one run of `Double`. False if either is NaN, and true of 0.0 and -0.0. */
  def equal(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ == _)

  /** `x != y` for one run of `Double`. True if either is NaN, and false of 0.0 and -0.0. */
  def notEqual(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ != _)

  /** `x + y` for one run of `Float`. */
  def add(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Float],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ + _)

  /** `x - y` for one run of `Float`. */
  def subtract(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Float],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ - _)

  /** `x * y` for one run of `Float`. */
  def multiply(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Float],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ * _)

  /** `x / y` for one run of `Float`. Dividing by zero gives an infinity or NaN. */
  def divide(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Float],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ / _)

  /** `x > y` for one run of `Float`. False if either is NaN. */
  def greater(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ > _)

  /** `x >= y` for one run of `Float`. False if either is NaN. */
  def greaterOrEqual(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ >= _)

  /** `x == y` for one run of `Float`. False if either is NaN, and true of 0.0 and -0.0. */
  def equal(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ == _)

  /** `x != y` for one run of `Float`. True if either is NaN, and false of 0.0 and -0.0. */
  def notEqual(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ != _)

  /** `x + y` for one run of `Int`. Wraps on overflow. */
  def add(x: Array[Int], px: Int, sx: Int, y: Array[Int], py: Int, sy: Int, out: Array[Int], po: Int, len: Int): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ + _)

  /** `x - y` for one run of `Int`. Wraps on overflow. */
  def subtract(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Int],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ - _)

  /** `x * y` for one run of `Int`. Wraps on overflow. */
  def multiply(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Int],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ * _)

  /** `x / y` for one run of `Int`, rounded towards zero. `Int.MinValue / -1` wraps to `Int.MinValue`.
    *
    * @throws java.lang.ArithmeticException
    *   if an element of `y` is zero. The results before it have then been written to `out`.
    */
  def divide(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Int],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ / _)

  /** `x % y` for one run of `Int`. A result which is not zero has the sign of `x`.
    *
    * @throws java.lang.ArithmeticException
    *   if an element of `y` is zero. The results before it have then been written to `out`.
    */
  def remainder(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Int],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ % _)

  /** `x > y` for one run of `Int`. */
  def greater(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ > _)

  /** `x >= y` for one run of `Int`. */
  def greaterOrEqual(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ >= _)

  /** `x == y` for one run of `Int`. */
  def equal(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ == _)

  /** `x != y` for one run of `Int`. */
  def notEqual(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ != _)

end ElementwiseRuns
