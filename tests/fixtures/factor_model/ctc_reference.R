suppressMessages({library(lavaan); library(nonnest2)})
d <- read.csv("tests/fixtures/factor_model/ctc_reference_data.csv")
m_trait <- "
code =~ code_aa + code_other
science =~ science_aa + science_other
reasoning =~ reasoning_aa + reasoning_other
"
m_ctc <- "
code =~ code_aa + code_other
science =~ science_aa + science_other
reasoning =~ reasoning_aa + reasoning_other
method =~ code_other + science_other + reasoning_other
method ~~ 0*code + 0*science + 0*reasoning
"
f1 <- cfa(m_trait, data=d, std.lv=TRUE, missing="fiml", meanstructure=TRUE)
f2 <- cfa(m_ctc, data=d, std.lv=TRUE, missing="fiml", meanstructure=TRUE)
cat("R_VERSION", R.version.string, "\n")
cat("LAVAAN", as.character(packageVersion("lavaan")), "\n")
cat("NONNEST2", as.character(packageVersion("nonnest2")), "\n")
dump_fit <- function(name, f) {
  pe <- parameterEstimates(f, standardized=TRUE)
  for (i in seq_len(nrow(pe))) {
    cat(sprintf("COEF %s %s %s %s %.10f %.10f %.10f\n", name, pe$lhs[i], pe$op[i], pe$rhs[i], pe$est[i], pe$se[i], pe$std.all[i]))
  }
  fm <- fitMeasures(f, c("chisq","df","pvalue","cfi","tli","rmsea","rmsea.ci.lower","rmsea.ci.upper","srmr","aic","bic","logl","npar"))
  for (nm in names(fm)) cat(sprintf("FIT %s %s %.10f\n", name, nm, fm[[nm]]))
}
dump_fit("trait_only", f1); dump_fit("ctc_m1", f2)
cat("VUONG_PRINT_BEGIN\n"); print(vuongtest(f1, f2)); cat("VUONG_PRINT_END\n")
cat("ICCI_PRINT_BEGIN\n"); print(icci(f1, f2)); cat("ICCI_PRINT_END\n")
