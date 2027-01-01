package vecxt

import vecxt.all.*

object Eigenvalues:
  inline def eig(
      m: Matrix[Double]
  ): (eigenvalues: Array[Double], complexEigenValues: Array[Double], eigenVectors: Matrix[Double]) =
    scala.compiletime.error(
      "Unimplemented on JS / Native at the moment"
    )

  @scala.annotation.targetName("eigFloat")
  inline def eig(
      m: Matrix[Float]
  ): (eigenvalues: Array[Float], complexEigenValues: Array[Float], eigenVectors: Matrix[Float]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end Eigenvalues
