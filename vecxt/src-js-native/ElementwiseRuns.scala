package vecxt

/** One run of an elementwise operation (see [[NDArrayElementwise]]). JS and Native have no SIMD here. */
private[vecxt] object ElementwiseRuns:
  import NDArrayElementwise.run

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

  def add(x: Array[Int], px: Int, sx: Int, y: Array[Int], py: Int, sy: Int, out: Array[Int], po: Int, len: Int): Unit =
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ + _)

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
