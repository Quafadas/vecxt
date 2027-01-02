package vecxt.decimal64.conformance

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import vecxt.decimal64.Decimal64Arrays

// The build compiles a copy of upstream's `Decimal64Spec` into this package. There, `Decimal64` is upstream's own type,
// but the operators below win over the companion's (lexical scope comes first), so every assertion upstream makes about
// them is made about `Decimal64Arrays`.

/** Enough leading zeros to fill a few vectors, so the operand reaches the vector loops at any lane count. The zeros
  * share the operand's exponent if it is small, and don't affect the results.
  */
private def padded(x: Decimal64): Array[Decimal64] =
  val bits = Decimal64.toUnderlying(x)
  val isSmall = (bits & 0x6000000000000000L) != 0x6000000000000000L
  val zero = Decimal64.fromUnderlying(if isSmall then bits & 0x7fe0000000000000L else 0x31c0000000000000L)
  val xs = Array.fill[Decimal64](16)(zero)
  xs(14) = x
  xs
end padded

private def sumOf(x: Decimal64, y: Decimal64): Decimal64 =
  val xs = padded(x)
  xs(15) = y
  Decimal64Arrays.sum(xs)
end sumOf

extension (x: Decimal64)
  def +(y: Decimal64): Decimal64 = sumOf(x, y)
  def -(y: Decimal64): Decimal64 =
    sumOf(x, Decimal64.fromUnderlying(Decimal64.toUnderlying(y) ^ 0x8000000000000000L))
  def *(y: Decimal64): Decimal64 = Decimal64Arrays.dot(padded(x))(padded(y))
  def <(y: Decimal64): Boolean = Decimal64Arrays.<(padded(x))(y)(14)
  def <=(y: Decimal64): Boolean = Decimal64Arrays.<=(padded(x))(y)(14)
  def >(y: Decimal64): Boolean = Decimal64Arrays.>(padded(x))(y)(14)
  def >=(y: Decimal64): Boolean = Decimal64Arrays.>=(padded(x))(y)(14)
  def toDouble: Double = Decimal64Arrays.toDoubleArray(padded(x))(14)
end extension
