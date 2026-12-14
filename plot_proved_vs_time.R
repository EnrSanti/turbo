#!/usr/bin/env Rscript
# Cactus-style plot: number of instances proved (y) vs time (x), one step line per run.
#
# usage: Rscript plot_proved_vs_time.R [RESTART_SUMMARY] [BASELINE_SUMMARY] [MODE] [T] [OUT_PREFIX] [SUBPROBLEMS_LABEL]
#   defaults: logs/restart_each_2000s_sub18_job5514818/summary.csv
#             logs/baseline/norestart_2000s_sub18_job5514817/summary.csv
#             restart_each  2000  <restart dir>/proved_vs_time_<MODE>
#
# Reads summary.csv (analyze_mznc_results.py): rows with mode == MODE from the first file, mode == norestart
# from the second.
#   proved = status OPTIMAL or UNSAT, or SAT without "(timeout)" (satisfaction solved), with time_s <= T
#   time   = time_s (solveTime, preprocessing included). Instances proved at time 0 (e.g. UNSAT found during
#            preprocessing) are drawn at the left edge of the log axis.
# Writes OUT_PREFIX.png (no PDF) and OUT_PREFIX.csv (instance, run, time_s of every proved instance).
# In R, source("plot_proved_vs_time.R") also shows the plot before saving it.

suppressPackageStartupMessages(library(ggplot2))

args  <- commandArgs(trailingOnly = TRUE)
rsum  <- if (length(args) >= 1) args[1] else "logs/restart_each_2000s_sub18_job5514818/summary.csv"
bsum  <- if (length(args) >= 2) args[2] else "logs/baseline/norestart_2000s_sub18_job5514817/summary.csv"
mode  <- if (length(args) >= 3) args[3] else "restart_each"
Tlim  <- if (length(args) >= 4) as.numeric(args[4]) else 2000
out   <- if (length(args) >= 5) args[5] else file.path(dirname(rsum), paste0("proved_vs_time_", mode))
subpb <- if (length(args) >= 6) args[6] else "4,096"

proved <- function(path, m, label) {
  d <- read.csv(path, stringsAsFactors = FALSE)
  d <- d[d$mode == m, ]
  ok <- d$status %in% c("OPTIMAL", "UNSAT") | d$status == "SAT"
  ok <- ok & !is.na(d$time_s) & d$time_s <= Tlim
  data.frame(instance = d$instance[ok], run = label, time_s = d$time_s[ok], n_total = nrow(d))
}

lab_b <- "no restart"
lab_r <- if (mode == "restart_each") "restart (each single idle block)" else mode
p <- rbind(proved(bsum, "norestart", lab_b), proved(rsum, mode, lab_r))
write.csv(p[, c("instance", "run", "time_s")], paste0(out, ".csv"), row.names = FALSE)

xmin <- 0.1
steps <- do.call(rbind, lapply(split(p, p$run), function(d) {
  t <- sort(pmax(d$time_s, xmin))
  n <- seq_along(t)
  # start at 0 proved, step up at every proof time, run flat to T
  data.frame(run = d$run[1], time = c(xmin, t, Tlim), proved = c(0, n, length(t)))
}))
steps$run <- factor(steps$run, levels = c(lab_b, lab_r))
fin <- aggregate(proved ~ run, steps, max)
ntot <- max(p$n_total)

cols <- setNames(c("#f2a600", "#2A6FDB"), c(lab_b, lab_r))
g <- ggplot(steps, aes(time, proved, colour = run)) +
  geom_step(linewidth = 1, direction = "hv") +
  geom_text(data = fin, aes(x = Tlim, y = proved, label = paste0(proved, " / ", ntot)),
            hjust = -0.15, size = 3.4, colour = "#1f1f1f", show.legend = FALSE) +
  scale_colour_manual(NULL, values = cols) +
  scale_x_log10(limits = c(xmin, Tlim * 2.2), breaks = c(0.1, 1, 10, 100, 1000, Tlim),
                labels = function(x) format(x, scientific = FALSE, drop0trailing = TRUE)) +
  scale_y_continuous(limits = c(0, max(fin$proved) + 1), breaks = seq(0, 100, 2)) +
  labs(x = "Time (s)", y = "Instances proved (solved and unsat)",
       title = sprintf("Instances proved against time, 4096 subproblems",
                       subpb, Tlim)) +
  theme_minimal(base_size = 11) +
  theme(legend.position = c(0.02, 0.98), legend.justification = c(0, 1),
        legend.background = element_rect(fill = "white", colour = NA),
        panel.grid.minor = element_blank(),
        plot.title = element_text(size = 11, hjust = 0.5))

# show the plot (interactive R / RStudio), then save it as PNG (no PDF)
show_and_save <- function(p, file, ...) {
  if (interactive()) { print(p); readline(paste0(file, ": press <Enter> to save and continue ")) }
  ggsave(file, p, ...)
}
show_and_save(g, sprintf("%s.png", out), width = 7, height = 4.5, dpi = 200)
print(fin)
cat("wrote", out, ".{png,csv}\n")

