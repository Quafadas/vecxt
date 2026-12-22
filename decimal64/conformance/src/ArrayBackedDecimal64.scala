package vecxt.decimal64.conformance

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import vecxt.decimal64.Decimal64Arrays.sum

// The build compiles a copy of upstream's `Decimal64Spec` into this package. There, `Decimal64` is upstream's own type,
// but `+` and `-` resolve to the extensions below (lexical scope wins over the companion), so every assertion upstream
// makes about addition is made about `vecxt.decimal64.Decimal64Arrays.sum`.

/** Enough leading zeros to fill a block, so the operands reach the vector loop at any lane count. The zeros share `x`'s
  * exponent if it is finite, and adding them is exact.
  */
private def sumOf(x: Decimal64, y: Decimal64): Decimal64 =
  val bits = Decimal64.toUnderlying(x)
  val small = (bits & 0x6000000000000000L) != 0x6000000000000000L
  val zero = Decimal64.fromUnderlying(if small then bits & 0x7fe0000000000000L else 0x31c0000000000000L)
  val xs = Array.fill[Decimal64](16)(zero)
  xs(14) = x
  xs(15) = y
  xs.sum
end sumOf

extension (x: Decimal64)
  def +(y: Decimal64): Decimal64 = sumOf(x, y)
  def -(y: Decimal64): Decimal64 =
    sumOf(x, Decimal64.fromUnderlying(Decimal64.toUnderlying(y) ^ 0x8000000000000000L))
end extension
