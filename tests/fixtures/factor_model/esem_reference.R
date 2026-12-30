suppressMessages({library(lavaan); library(nonnest2); library(jsonlite)})
# Reference values for the Python ESEM implementation.  Data were generated
# once with NumPy default_rng(20261231): n=800, 12 indicators, 3 factors,
# target loadings .75, one .10 cross-loading per indicator, factor
# correlations .45/.30/.40, residual variances .45, residual correlations
# x1-x2 .35, x5-x6 .25, x9-x10 -.20.  Neither operating code nor CI uses R.
d <- read.csv("tests/fixtures/factor_model/esem_reference_data.csv")
target <- matrix(0, 12, 3)
target[1:4, 1] <- 1; target[5:8, 2] <- 1; target[9:12, 3] <- 1
m_esem <- "
efa(\"block\")*f1 + efa(\"block\")*f2 + efa(\"block\")*f3 =~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12
x1 ~~ x2
x5 ~~ x6
x9 ~~ x10
"
m_trait <- "
f1 =~ x1 + x2 + x3 + x4
f2 =~ x5 + x6 + x7 + x8
f3 =~ x9 + x10 + x11 + x12
"
f_esem <- sem(m_esem, data=d, std.lv=TRUE, missing="fiml",
              meanstructure=TRUE,
              rotation=list("target", target=target,
                            row_weights="none", std_ov=TRUE))
f_trait <- cfa(m_trait, data=d, std.lv=TRUE, missing="fiml",
               meanstructure=TRUE)
dump_fit <- function(f) {
  pe <- parameterEstimates(f, standardized=TRUE)
  list(
    coefficients=lapply(seq_len(nrow(pe)), function(i) list(
      lhs=pe$lhs[i], op=pe$op[i], rhs=pe$rhs[i],
      est=pe$est[i], se=pe$se[i], std_all=pe$std.all[i])),
    fit=as.list(fitMeasures(f, c("chisq","df","pvalue","cfi","tli",
      "rmsea","rmsea.ci.lower","rmsea.ci.upper","srmr","aic","bic",
      "logl","npar"))))
}
# nonnest2 vuongtest/icci are not used here: the ESEM information matrix
# is singular in the rotated parameterisation and calcLambda fails.
# Python Vuong arithmetic is asserted against nonnest2 in the CTC fixture.
out <- list(
  provenance=list(
    r_version=R.version.string,
    lavaan=as.character(packageVersion("lavaan")),
    nonnest2=as.character(packageVersion("nonnest2")),
    input_sha256=digest::digest(
      file="tests/fixtures/factor_model/esem_reference_data.csv",
      algo="sha256"),
    command="Rscript tests/fixtures/factor_model/esem_reference.R"),
  esem=dump_fit(f_esem),
  trait_only=dump_fit(f_trait),
  vuong_note="nonnest2 not applicable to rotated ESEM information matrix")
write_json(out, "tests/fixtures/factor_model/esem_reference_values.json",
           auto_unbox=TRUE, digits=10, pretty=TRUE, na="null")
cat("wrote esem_reference_values.json\n")
