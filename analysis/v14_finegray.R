suppressPackageStartupMessages(library(survival))
p <- Sys.getenv("SLECI_OUT", "output_nephro")
p <- paste0(p, "/")
d <- read.csv(paste0(p, "_v14_competing_input.csv"))
out <- file(paste0(p, "_v14_finegray.txt"), open = "wt", encoding = "UTF-8")
w <- function(...) cat(..., "\n", file = out, sep = "")

d$t_pos <- as.numeric(d$t_pos)
d$t_last_assess <- as.numeric(d$t_last_assess)
d$t_death_icu <- as.numeric(d$t_death_icu)
d$aki_any <- as.integer(d$aki_any)

d$delirium <- ifelse(!is.na(d$t_pos) & !is.na(d$t_last_assess) &
                       d$t_pos <= d$t_last_assess, 1L, 0L)
d$death <- ifelse(!is.na(d$t_death_icu), 1L, 0L)

drop <- is.na(d$t_last_assess) | d$t_last_assess <= 0
d <- d[!drop, ]

d$stop_time <- ifelse(d$delirium == 1L, d$t_pos, d$t_last_assess)
d$stop_time <- pmin(d$stop_time,
                    ifelse(d$death == 1L, d$t_death_icu, Inf), na.rm = TRUE)
d <- d[!is.na(d$stop_time) & d$stop_time > 0, ]

d$status <- ifelse(d$delirium == 1L & d$t_pos <= d$stop_time + 1e-9, 1L,
                   ifelse(d$death == 1L & d$t_death_icu <= d$stop_time + 1e-9, 2L, 0L))

w("Competing-risk analysis, base population n=", nrow(d))
w("  delirium events: ", sum(d$status == 1L), " | ICU deaths as competing events: ",
  sum(d$status == 2L), " | censored: ", sum(d$status == 0L))
w("  median follow-up (h): ", sprintf("%.1f", median(d$stop_time)))

covs <- c("aki_any", "age", "female", "charlson_norheum", "lupus_nephritis",
          "renal_disease", "diabetes")
d$status_cs <- as.integer(d$status == 1L)
f <- as.formula(paste("Surv(stop_time, status_cs) ~", paste(covs, collapse = " + ")))

w("")
w("-- cause-specific Cox (death censored) --")
m1 <- coxph(f, data = d, ties = "efron")
s1 <- summary(m1)
w(sprintf("  AKI: HR %.2f (%.2f-%.2f), p=%.4f",
          s1$conf.int["aki_any", 1], s1$conf.int["aki_any", 3],
          s1$conf.int["aki_any", 4], s1$coefficients["aki_any", 5]))

w("")
w("-- Fine-Gray subdistribution hazard --")
d$status_fg <- factor(d$status, levels = c(0, 1, 2),
                      labels = c("censor", "event", "compete"))
fg <- try(finegray(Surv(stop_time, status_fg) ~ .,
                   data = d[, c("stop_time", "status_fg", covs)],
                   etype = "event"), silent = TRUE)
if (inherits(fg, "try-error")) {
  w("  Fine-Gray failed; the 2 competing events per covariate are insufficient.")
} else {
  m2 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ aki_any + age + female +
                charlson_norheum + lupus_nephritis + renal_disease + diabetes,
              data = fg, weights = fgwt, ties = "efron")
  s2 <- summary(m2)
  w(sprintf("  AKI: sHR %.2f (%.2f-%.2f), p=%.4f",
            s2$conf.int["aki_any", 1], s2$conf.int["aki_any", 3],
            s2$conf.int["aki_any", 4], s2$coefficients["aki_any", 5]))
  w("  note: ", sum(d$status == 2L), " competing events for 26 parameters; unstable.")
}
close(out)
