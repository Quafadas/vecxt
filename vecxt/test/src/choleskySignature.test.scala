package vecxt

import munit.FunSuite

// Used only inside `compileErrors`, so the compiler calls it unused. It is needed.
import all.*

class CholeskySignatureSuite extends FunSuite:

  // `cholesky` is a compile error on JS and Native. The only thing wrong with a call that is valid on the JVM should be
  // that it is not implemented, rather than a mismatch in parameter names or result type.
  private def assertOnlyUnimplemented(errors: String): Unit =
    val count = "error:".r.findAllIn(errors).size
    assert(
      errors.isEmpty || (count == 1 && errors.contains("Unimplemented on JS / Native")),
      errors
    )
  end assertOnlyUnimplemented

  test("cholesky for Double has the same signature on every platform") {
    assertOnlyUnimplemented(
      compileErrors("val l: Matrix[Double] = cholesky(m = Matrix[Double](Array(4.0), (1, 1)))")
    )
  }

  test("cholesky for Float has the same signature on every platform") {
    assertOnlyUnimplemented(
      compileErrors("val l: Matrix[Float] = cholesky(m = Matrix[Float](Array(4.0f), (1, 1)))")
    )
  }

end CholeskySignatureSuite
