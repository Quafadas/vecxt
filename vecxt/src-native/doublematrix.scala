package vecxt

/** Empty on Native. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[NativeDoubleMatrix]].
  */
object JvmNativeDoubleMatrix:
  // extension (m: Matrix[Double])

  //   inline def +(m2: Matrix[Double]): Matrix[Double] =
  //     sameDimMatCheck(m, m2)
  //     val newArr = m.raw.add(m2.raw)
  //     Matrix(newArr, m.shape)(using BoundsCheck.DoBoundsCheck.no)
  //   end +
  // end extension
end JvmNativeDoubleMatrix

/** Empty on Native. It is here so that `vecxt.all` can export the same names on every platform; the operations are in
  * [[NativeDoubleMatrix]].
  */
object JsDoubleMatrix:

end JsDoubleMatrix
