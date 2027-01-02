package vecxt

import munit.FunSuite

import vecxt.all.*

/** On the JVM the elements left over after the last whole vector are handled apart from the rest, so these try every
  * length up to several vectors, whatever the number of lanes.
  */
class EveryLengthSuite extends FunSuite:

  private val lengths = 0 to 70

  private def checkDouble(name: String, op: Array[Double] => Unit, expected: Double => Double): Unit =
    test(s"$name on Array[Double] of every length") {
      for n <- lengths do
        val a = Array.tabulate(n)(i => 0.05 + (i * 7 % 71) / 80.0)
        val want = a.map(expected)
        op(a)
        for i <- 0 until n do assertEqualsDouble(a(i), want(i), 1e-12, s"n = $n, i = $i")
        end for
    }

  private def checkFloat(name: String, op: Array[Float] => Unit, expected: Double => Double): Unit =
    test(s"$name on Array[Float] of every length") {
      for n <- lengths do
        val a = Array.tabulate(n)(i => (0.05 + (i * 7 % 71) / 80.0).toFloat)
        val want = a.map(x => expected(x.toDouble).toFloat)
        op(a)
        for i <- 0 until n do assertEqualsFloat(a(i), want(i), 2e-6f, s"n = $n, i = $i")
        end for
    }

  checkDouble("-!", _.`-!`, -_)
  checkDouble("sqrt!", _.`sqrt!`, Math.sqrt)
  checkDouble("exp!", _.`exp!`, Math.exp)
  checkDouble("log!", _.`log!`, Math.log)
  checkDouble("sin!", _.`sin!`, Math.sin)
  checkDouble("cbrt!", _.`cbrt!`, Math.cbrt)
  checkFloat("-!", _.`-!`, -_)
  checkFloat("sqrt!", _.`sqrt!`, Math.sqrt)
  checkFloat("exp!", _.`exp!`, Math.exp)
  checkFloat("log!", _.`log!`, Math.log)
  checkFloat("sin!", _.`sin!`, Math.sin)
  checkFloat("cbrt!", _.`cbrt!`, Math.cbrt)

  test("allTrue and any find one different element wherever it is") {
    for n <- lengths do
      assert(Array.fill(n)(true).allTrue, s"n = $n")
      assert(!Array.fill(n)(false).any, s"n = $n")
      for k <- 0 until n do
        assert(!Array.tabulate(n)(_ != k).allTrue, s"n = $n, k = $k")
        assert(Array.tabulate(n)(_ == k).any, s"n = $n, k = $k")
      end for
  }
end EveryLengthSuite
