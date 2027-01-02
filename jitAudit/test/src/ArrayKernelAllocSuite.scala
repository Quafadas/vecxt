package vecxt.jit

import vecxt.IntCounts
import vecxt.IntGemm
import vecxt.ScaleOutput
import vecxt.all.{*, given}

/** D1 for the array methods annotated `@AllocFree` that [[D1Suite]] and [[RunKernelAllocSuite]] do not have.
  *
  * `tanh!` is missing because it does allocate where the JDK has no vector version of it, as on ARM.
  */
abstract class ArrayKernelAllocSuite(scope: String) extends AllocSuite(scope):

  // Between 0 and 1, where every function here is defined. Copied before each call, so the values do not drift.
  private val ud = Array.tabulate(N)(i => 0.1 + (i % 9) / 12.0)
  private val uf = ud.map(_.toFloat)
  private val shortD = Array(0.5)
  private val shortF = Array(0.5f)

  private inline def inPlace(label: String)(inline double: Array[Double] => Unit)(
      inline float: Array[Float] => Unit
  ): Unit =
    test(s"$scope: $label") {
      assertAllocFree(s"doublearrays.$label") {
        System.arraycopy(ud, 0, od, 0, N)
        double(od)
      }
      assertAllocFree(s"floatarrays.$label") {
        System.arraycopy(uf, 0, of, 0, N)
        float(of)
      }
    }

  inPlace("acos!")(_.`acos!`)(_.`acos!`)
  inPlace("asin!")(_.`asin!`)(_.`asin!`)
  inPlace("atan!")(_.`atan!`)(_.`atan!`)
  inPlace("cbrt!")(_.`cbrt!`)(_.`cbrt!`)
  inPlace("cos!")(_.`cos!`)(_.`cos!`)
  inPlace("cosh!")(_.`cosh!`)(_.`cosh!`)
  inPlace("exp!")(_.`exp!`)(_.`exp!`)
  inPlace("expm1!")(_.`expm1!`)(_.`expm1!`)
  inPlace("log!")(_.`log!`)(_.`log!`)
  inPlace("log10!")(_.`log10!`)(_.`log10!`)
  inPlace("log1p!")(_.`log1p!`)(_.`log1p!`)
  inPlace("sqrt!")(_.`sqrt!`)(_.`sqrt!`)
  inPlace("sin!")(_.`sin!`)(_.`sin!`)
  inPlace("sinh!")(_.`sinh!`)(_.`sinh!`)
  inPlace("tan!")(_.`tan!`)(_.`tan!`)
  inPlace("**!(2.0)")(_.`**!`(2.0))(_.`**!`(2.0f))
  inPlace("**!(3.0)")(_.`**!`(3.0))(_.`**!`(3.0f))
  inPlace("**!(2.5)")(_.`**!`(2.5))(_.`**!`(2.5f))
  inPlace("**!(0.0)")(_.`**!`(0.0))(_.`**!`(0.0f))
  inPlace("minClamp!")(_.`minClamp!`(0.5))(_.`minClamp!`(0.5f))
  inPlace("maxClamp!")(_.`maxClamp!`(0.5))(_.`maxClamp!`(0.5f))

  // Fewer elements than lanes, which has a loop of its own.
  test(s"$scope: unary operations on a short array") {
    assertAllocFree("doublearrays.sqrt!, one element")(shortD.`sqrt!`)
    assertAllocFree("floatarrays.sqrt!, one element")(shortF.`sqrt!`)
  }

  test(s"$scope: doublearrays.multInPlace") {
    assertAllocFree("doublearrays.multInPlace")(od.multInPlace(1.0))
    assertAllocFree("doublearrays.multInPlace, segment")(od.multInPlace(1.0, 3, 1000))
  }

  test(s"$scope: doublearrays.logSumExp") {
    assertAllocFree("doublearrays.logSumExp") { doubleSink = xd.logSumExp }
  }

  test(s"$scope: doublearrays.sum") {
    assertAllocFree("doublearrays.sum") { doubleSink = xd.sum }
  }

  test(s"$scope: doublearrays.mean") {
    assertAllocFree("doublearrays.mean") { doubleSink = xd.mean }
  }

  test(s"$scope: doublearrays.product") {
    assertAllocFree("doublearrays.product") { doubleSink = xd.product }
  }

  test(s"$scope: doublearrays.max") {
    assertAllocFree("doublearrays.max") { doubleSink = xd.max }
  }

  test(s"$scope: doublearrays.min") {
    assertAllocFree("doublearrays.min") { doubleSink = xd.min }
  }

  test(s"$scope: doublearrays.variance") {
    assertAllocFree("doublearrays.variance") { doubleSink = xd.variance }
  }

  test(s"$scope: doublearrays.std") {
    assertAllocFree("doublearrays.std") { doubleSink = xd.std }
  }

  test(s"$scope: doublearrays.stdDev") {
    assertAllocFree("doublearrays.stdDev") { doubleSink = xd.stdDev }
  }

  test(s"$scope: doublearrays.norm") {
    assertAllocFree("doublearrays.norm") { doubleSink = xd.norm }
  }

  test(s"$scope: doublearrays.argmax") {
    assertAllocFree("doublearrays.argmax") { intSink = xd.argmax }
  }

  test(s"$scope: doublearrays.argmin") {
    assertAllocFree("doublearrays.argmin") { intSink = xd.argmin }
  }

  test(s"$scope: doublearrays.dot") {
    assertAllocFree("doublearrays.dot") { doubleSink = xd.dot(yd) }
  }

  test(s"$scope: doublearrays.covariance") {
    assertAllocFree("doublearrays.covariance") { doubleSink = xd.covariance(yd) }
  }

  test(s"$scope: doublearrays.pearsonCorrelationCoefficient") {
    assertAllocFree("doublearrays.pearsonCorrelationCoefficient") { doubleSink = xd.pearsonCorrelationCoefficient(yd) }
  }

  test(s"$scope: doublearrays.corr") {
    assertAllocFree("doublearrays.corr") { doubleSink = xd.corr(yd) }
  }

  test(s"$scope: floatarrays.logSumExp") {
    assertAllocFree("floatarrays.logSumExp") { floatSink = xf.logSumExp }
  }

  test(s"$scope: floatarrays.sum") {
    assertAllocFree("floatarrays.sum") { floatSink = xf.sum }
  }

  test(s"$scope: floatarrays.mean") {
    assertAllocFree("floatarrays.mean") { floatSink = xf.mean }
  }

  test(s"$scope: floatarrays.product") {
    assertAllocFree("floatarrays.product") { floatSink = xf.product }
  }

  test(s"$scope: floatarrays.max") {
    assertAllocFree("floatarrays.max") { floatSink = xf.max }
  }

  test(s"$scope: floatarrays.min") {
    assertAllocFree("floatarrays.min") { floatSink = xf.min }
  }

  test(s"$scope: floatarrays.variance") {
    assertAllocFree("floatarrays.variance") { floatSink = xf.variance }
  }

  test(s"$scope: floatarrays.std") {
    assertAllocFree("floatarrays.std") { floatSink = xf.std }
  }

  test(s"$scope: floatarrays.stdDev") {
    assertAllocFree("floatarrays.stdDev") { floatSink = xf.stdDev }
  }

  test(s"$scope: floatarrays.norm") {
    assertAllocFree("floatarrays.norm") { floatSink = xf.norm }
  }

  test(s"$scope: floatarrays.argmax") {
    assertAllocFree("floatarrays.argmax") { intSink = xf.argmax }
  }

  test(s"$scope: floatarrays.argmin") {
    assertAllocFree("floatarrays.argmin") { intSink = xf.argmin }
  }

  test(s"$scope: floatarrays.dot") {
    assertAllocFree("floatarrays.dot") { floatSink = xf.dot(yf) }
  }

  test(s"$scope: floatarrays.covariance") {
    assertAllocFree("floatarrays.covariance") { floatSink = xf.covariance(yf) }
  }

  test(s"$scope: floatarrays.pearsonCorrelationCoefficient") {
    assertAllocFree("floatarrays.pearsonCorrelationCoefficient") { floatSink = xf.pearsonCorrelationCoefficient(yf) }
  }

  test(s"$scope: floatarrays.corr") {
    assertAllocFree("floatarrays.corr") { floatSink = xf.corr(yf) }
  }

  // Small enough for the sums of squares to underflow, so the correlation is computed again after scaling.
  test(s"$scope: doublearrays.pearsonCorrelationCoefficient, rescaled") {
    val tiny = yd.map(_ * 1e-200)
    assertAllocFree("doublearrays.pearsonCorrelationCoefficient, rescaled") {
      doubleSink = tiny.pearsonCorrelationCoefficient(yd)
    }
  }

  test(s"$scope: doublearrays.norm(from, len)") {
    assertAllocFree("doublearrays.norm(from, len)") { doubleSink = xd.norm(3, 1000) }
  }

  test(s"$scope: intarrays.mean") {
    assertAllocFree("intarrays.mean") { doubleSink = xi.mean }
  }

  test(s"$scope: intarrays.variance") {
    assertAllocFree("intarrays.variance") { doubleSink = xi.variance }
  }

  test(s"$scope: intarrays.std") {
    assertAllocFree("intarrays.std") { doubleSink = xi.std }
  }

  test(s"$scope: intarrays.stdDev") {
    assertAllocFree("intarrays.stdDev") { doubleSink = xi.stdDev }
  }

  test(s"$scope: intarrays.contiguous") {
    val range = Array.range(0, N)
    assertAllocFree("intarrays.contiguous") { booleanSink = range.contiguous }
  }

  // Once reading the whole array, and once stopping at the first vector.
  test(s"$scope: BooleanArrays.allTrue") {
    assertAllocFree("BooleanArrays.allTrue, whole array") { booleanSink = allTrue.allTrue }
    assertAllocFree("BooleanArrays.allTrue, early exit") { booleanSink = allFalse.allTrue }
  }

  test(s"$scope: BooleanArrays.any") {
    assertAllocFree("BooleanArrays.any, whole array") { booleanSink = allFalse.any }
    assertAllocFree("BooleanArrays.any, early exit") { booleanSink = allTrue.any }
  }

  test(s"$scope: ScaleOutput") {
    assertAllocFree("ScaleOutput(Double)")(ScaleOutput(od, N, 1.5))
    assertAllocFree("ScaleOutput(Float)")(ScaleOutput(of, N, 1.5f))
  }

  test(s"$scope: IntCounts.total") {
    assertAllocFree("IntCounts.total") { intSink = IntCounts.total(xi) }
  }

  // Not a multiple of the tile's rows or columns, so both whole tiles and edges are measured.
  test(s"$scope: IntGemm kernels") {
    val (rows, cols, inner) = (50, 30, 20)
    val a = Array.tabulate(rows * inner)(_ % 5)
    val b = Array.tabulate(inner * cols)(_ % 7)
    val packedA = new Array[Int](4096)
    val packedB = new Array[Int](4096)
    val edge = new Array[Int](1024)
    val c = new Array[Int](rows * cols)
    assertAllocFree("IntGemm.packA, adjacent rows")(IntGemm.packA(rows, inner, a, 0, 1, rows, packedA))
    assertAllocFree("IntGemm.packA, adjacent columns")(IntGemm.packA(rows, inner, a, 0, inner, 1, packedA))
    assertAllocFree("IntGemm.packB")(IntGemm.packB(inner, cols, 1, b, 0, 1, inner, packedB))
    assertAllocFree("IntGemm.block")(IntGemm.block(rows, cols, inner, packedA, packedB, c, 0, rows, edge))
    assertAllocFree("IntGemm.tile")(IntGemm.tile(inner, packedA, 0, packedB, 0, c, 0, rows))
  }
end ArrayKernelAllocSuite
