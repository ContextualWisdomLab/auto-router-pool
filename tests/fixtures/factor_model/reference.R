suppressMessages({library(lavaan); library(nonnest2)})
d <- read.csv("tests/fixtures/factor_model/reference_data.csv")
m1 <- "g =~ a + b + c + d + e + f"
m2 <- "g =~ a + b + c\n h =~ d + e + f"
m3 <- "g =~ a + b + d\n h =~ c + e + f"
f1 <- cfa(m1, data=d, std.lv=TRUE, missing="fiml", meanstructure=TRUE)
f2 <- cfa(m2, data=d, std.lv=TRUE, missing="fiml", meanstructure=TRUE)
f3 <- cfa(m3, data=d, std.lv=TRUE, missing="fiml", meanstructure=TRUE)
fmt <- function(f) {
  pe <- parameterEstimates(f, standardized=TRUE)
  fm <- fitMeasures(f, c("chisq","df","pvalue","cfi","tli","rmsea","rmsea.ci.lower","rmsea.ci.upper","srmr","aic","bic","logl","npar"))
  list(coefficients=lapply(seq_len(nrow(pe)), function(i) as.list(pe[i,c("lhs","op","rhs","est","se","std.all")])),
       fit=as.list(fm))
}
vt <- vuongtest(f2, f3)
ic <- icci(f2, f3)
cat("R_VERSION", R.version.string, "\n")
cat("LAVAAN", as.character(packageVersion("lavaan")), "\n")
cat("NONNEST2", as.character(packageVersion("nonnest2")), "\n")
cat("VUONG_PRINT_BEGIN\n"); print(vt); cat("VUONG_PRINT_END\n")
cat("ICCI_PRINT_BEGIN\n"); print(ic); cat("ICCI_PRINT_END\n")
# machine-readable dump via dput-like lines
dump_fit <- function(name, f) {
  pe <- parameterEstimates(f, standardized=TRUE)
  for (i in seq_len(nrow(pe))) {
    cat(sprintf("COEF %s %s %s %s %.10f %.10f %.10f\n", name, pe$lhs[i], pe$op[i], pe$rhs[i], pe$est[i], pe$se[i], pe$std.all[i]))
  }
  fm <- fitMeasures(f, c("chisq","df","pvalue","cfi","tli","rmsea","rmsea.ci.lower","rmsea.ci.upper","srmr","aic","bic","logl","npar"))
  for (nm in names(fm)) cat(sprintf("FIT %s %s %.10f\n", name, nm, fm[[nm]]))
}
dump_fit("m1", f1); dump_fit("m2", f2); dump_fit("m3", f3)
