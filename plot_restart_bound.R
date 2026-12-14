#!/usr/bin/env Rscript
# Measured speedup vs maximum theoretical speedup, only the instances that HAD a restart.
#
# usage: Rscript plot_restart_bound.R [RESTART_DIR] [BASELINE_DIR] [MODE] [T] [OUT_PREFIX]
#   defaults: logs/restart_each_2000s_sub18_job5514818  logs/baseline/norestart_2000s_sub18_job5514817
#             restart_each  2000  RESTART_DIR/restart_bound_<MODE>
#
# Reads the logs directly (<dir>/<instance>/T<T>_<mode>.log), same definitions as make_paper_table.py /
# make_restart_summary_table.py, so the geometric mean matches the "speedup" column of the summary table:
#   search   = solveTime - initTime                       (preprocessing excluded)
#   nodes/s  = distinct tree nodes (enr_tree_nodes, fallback nodes) / search
#   speedup  = nodes/s(restart) / nodes/s(no restart)
#   kept     = instances whose restart log has enr_restarts >= 1 and both nodes/s defined
#   bound    = 100 / (100 - idle), idle = enr_pct_idle of the NO-RESTART run
#              (all blocks kept busy at the same per-node speed).
#
# Two plots (PNG only, no PDF; in R, source("plot_restart_bound.R") also shows them before saving):
#   OUT_PREFIX.png                  raw measured speedup
#   OUT_PREFIX_nodetime.png         normalized by the node exploration time: the bound assumes the same busy
#                                   time per node in both runs, so both runs are given the same one.
#       t        = search x (1 - idle/100) / tree nodes     busy block-time per node (one block; the number of
#                                                           blocks is the same in both runs and cancels)
#       speedup_norm = speedup x t_restart / t_norestart
#                    = (100 - idle_restart) / (100 - idle_norestart)    (busy-time ratio)
#       so speedup_norm / bound = (100 - idle_restart) / 100 <= 1: what is left is only the idle that the
#       restart run still has. The raw dots are drawn in grey for comparison.
# Writes also OUT_PREFIX.csv (one row per instance, both speedups).

suppressPackageStartupMessages(library(ggplot2))

args <- commandArgs(trailingOnly = TRUE)
# Relative paths are resolved against the repo root, so the script also works when it is
# source()d / run line by line from an R session whose working directory is elsewhere.
repo  <- path.expand("~/Scrivania/turbo")
abs_path <- function(p) if (grepl("^(/|~)", p)) path.expand(p) else file.path(repo, p)
rdir  <- abs_path(if (length(args) >= 1) args[1] else "logs/restart_each_2000s_sub18_job5514818")
bdir  <- abs_path(if (length(args) >= 2) args[2] else "logs/baseline/norestart_2000s_sub18_job5514817")
mode  <- if (length(args) >= 3) args[3] else "restart_each"
Tlim  <- if (length(args) >= 4) args[4] else "2000"
for (p in c(rdir, bdir)) if (!dir.exists(p)) stop("directory not found: ", p)
# number of subproblems from "_sub<F>_" in the restart dir: smallest 2^p >= F x 216 blocks (A100)
n_subpb <- {
  f <- suppressWarnings(as.numeric(sub("^.*_sub([0-9]+)_.*$", "\\1", basename(rdir))))
  if (is.na(f)) "?" else format(2^ceiling(log2(f * 216)), big.mark = ",")
}
out   <- if (length(args) >= 5) args[5] else file.path(rdir, paste0("restart_bound_", mode))

# last value of every "%%%mzn-stat: key=value" line (the log may repeat a key: keep the last one)
read_stats <- function(path) {
  if (!file.exists(path)) return(NULL)
  l <- grep("^%%%mzn-stat: [A-Za-z0-9_]+=", readLines(path, warn = FALSE), value = TRUE)
  if (length(l) == 0) return(NULL)
  kv <- sub("^%%%mzn-stat: ", "", l)
  k <- sub("=.*$", "", kv)
  v <- sub("^[^=]*=", "", kv)
  tapply(v, k, function(x) x[length(x)])
}
num <- function(s, key) {
  if (is.null(s) || is.na(s[key])) return(NA_real_)
  suppressWarnings(as.numeric(gsub('"', "", s[[key]])))
}
tree_nodes <- function(s) {
  tree <- num(s, "enr_tree_nodes")
  if (is.na(tree)) tree <- num(s, "tree_nodes")
  if (is.na(tree)) tree <- num(s, "nodes")
  tree
}
search_time <- function(s) {
  t <- num(s, "solveTime"); init <- num(s, "initTime"); if (is.na(init)) init <- 0
  if (is.na(t) || t - init <= 0) return(NA_real_)
  t - init
}

insts <- sort(basename(list.dirs(rdir, recursive = FALSE)))
rows <- lapply(insts, function(i) {
  r <- read_stats(file.path(rdir, i, sprintf("T%s_%s.log", Tlim, mode)))
  b <- read_stats(file.path(bdir, i, sprintf("T%s_norestart.log", Tlim)))
  if (is.null(r) || is.null(b)) return(NULL)
  data.frame(instance = i, family = sub("__.*$", "", i),
             restarts = num(r, "enr_restarts"),
             idle_base = num(b, "enr_pct_idle"), idle_restart = num(r, "enr_pct_idle"),
             nodes_base = tree_nodes(b), nodes_restart = tree_nodes(r),
             search_base = search_time(b), search_restart = search_time(r))
})
d <- do.call(rbind, rows)
if (is.null(d)) stop(sprintf("no instance with both logs: %s/*/T%s_%s.log and %s/*/T%s_norestart.log",
                             rdir, Tlim, mode, bdir, Tlim))
d$nps_base    <- d$nodes_base / d$search_base
d$nps_restart <- d$nodes_restart / d$search_restart
d <- d[!is.na(d$restarts) & d$restarts >= 1 & is.finite(d$nps_base) & is.finite(d$nps_restart) &
       d$nps_base > 0 & d$nps_restart > 0 & !is.na(d$idle_base) & !is.na(d$idle_restart), ]

d$speedup <- d$nps_restart / d$nps_base
d$bound   <- 100 / (100 - pmin(d$idle_base, 99.99))
d$ratio   <- d$speedup / d$bound                      # fraction of the theoretical maximum reached
# busy block-time per node (s), and the node-time-normalized speedup
d$t_node_base    <- d$search_base    * (1 - d$idle_base    / 100) / d$nodes_base
d$t_node_restart <- d$search_restart * (1 - d$idle_restart / 100) / d$nodes_restart
d$node_time_ratio <- d$t_node_restart / d$t_node_base   # > 1: a node costs more with restarts
d$speedup_norm <- d$speedup * d$node_time_ratio
d$ratio_norm   <- d$speedup_norm / d$bound
d <- d[order(d$idle_base), ]
write.csv(d, paste0(out, ".csv"), row.names = FALSE)

n  <- nrow(d)
fast_s   <- 5                                         # instances whose no-restart search < fast_s s are
is_fast  <- d$search_base < fast_s                    # drawn as black dots (no legend entry)
fast     <- d[is_fast, ]
black_dot <- function(y) geom_point(data = fast, aes(idle_base, .data[[y]]), colour = "#1f1f1f", size = 2.2,
                                    show.legend = FALSE)
cat(sprintf("black (no-restart search < %g s): %s\n", fast_s, paste(fast$instance, collapse = ", ")))
gm <- function(x) exp(mean(log(x)))
cat(sprintf("%s: %d instances with >= 1 restart\n", mode, n))
cat(sprintf("raw:        speedup geomean x%.2f (median x%.2f), measured/bound geomean %.3f (min %.2f, max %.2f)\n",
            gm(d$speedup), median(d$speedup), gm(d$ratio), min(d$ratio), max(d$ratio)))
cat(sprintf("normalized: speedup geomean x%.2f (median x%.2f), measured/bound geomean %.3f (min %.2f, max %.2f)\n",
            gm(d$speedup_norm), median(d$speedup_norm), gm(d$ratio_norm), min(d$ratio_norm), max(d$ratio_norm)))
cat(sprintf("node time restart / no restart: geomean %.3f (median %.3f, min %.2f, max %.2f)\n",
            gm(d$node_time_ratio), median(d$node_time_ratio), min(d$node_time_ratio), max(d$node_time_ratio)))

curve <- data.frame(idle = seq(0, 99.6, by = 0.1))
curve$bound <- 100 / (100 - curve$idle)
lab_bound <- "max theoretical speedup = 100 / (100 - idle)"
lab_meas  <- "speedup measured (restart / no restart)"
lab_norm  <- "normalized to the same node time"
lab_raw   <- "raw measured (not normalized)"
ylims <- c(min(0.75, d$speedup, d$speedup_norm), max(d$speedup, d$speedup_norm, d$bound) * 1.25)

base_plot <- function() {
  ggplot() +
    geom_line(data = curve, aes(idle, bound, colour = lab_bound), linewidth = 0.9) +
    scale_y_log10(breaks = c(0.75, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200),
                  labels = function(x) paste0("×", x), limits = ylims) +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 20), labels = function(x) paste0(x, "%")) +
    theme_minimal(base_size = 11) +
    theme(legend.position = c(0.02, 0.98), legend.justification = c(0, 1),
          legend.background = element_rect(fill = "white", colour = NA),
          panel.grid.minor = element_blank(),
          plot.title = element_text(hjust = 0.5), plot.subtitle = element_text(hjust = 0.5))
}

p_raw <- base_plot() +
  geom_point(data = d, aes(idle_base, speedup, colour = lab_meas), size = 2.2) +
  black_dot("speedup") +
  scale_colour_manual(NULL, values = setNames(c("grey60", "#f2a600"), c(lab_bound, lab_meas)),
                      breaks = c(lab_bound, lab_meas)) +
  labs(x = "Mean idle without restart (% of block time)",
       y = "Throughput speedup  (nodes/s)",
       title = sprintf("Measured vs theoretical speedup, %s subproblems", n_subpb))

p_norm <- base_plot() +
  geom_point(data = d, aes(idle_base, speedup, colour = lab_raw), size = 1.6) +
  geom_point(data = d, aes(idle_base, speedup_norm, colour = lab_norm), size = 2.2) +
  black_dot("speedup_norm") +
  scale_colour_manual(NULL, values = setNames(c("grey60", "#f2a600", "grey60"), c(lab_bound, lab_norm, lab_raw)),
                      breaks = c(lab_bound, lab_norm, lab_raw)) +
  labs(x = "mean idle without restart (% of block time)",
       y = "speedup at equal node time (log)",
       title = sprintf("Speedup at equal node time vs bound: %s, T = %s s, %d instances with a restart",
                       mode, Tlim, n),
       subtitle = sprintf(paste0("normalized geomean ×%.2f, normalized/bound %.3f; ",
                                 "node time restart/no restart ×%.2f (geomean)"),
                          gm(d$speedup_norm), gm(d$ratio_norm), gm(d$node_time_ratio)))

# show the plot (interactive R / RStudio), then save it as PNG (no PDF)
show_and_save <- function(p, file, ...) {
  if (interactive()) { print(p); readline(paste0(file, ": press <Enter> to save and continue ")) }
  ggsave(file, p, ...)
}
show_and_save(p_raw, sprintf("%s.png", out), width = 8, height = 5.2, dpi = 160)
show_and_save(p_norm, sprintf("%s_nodetime.png", out), width = 8, height = 5.2, dpi = 160)
cat(sprintf("written: %s.{png,csv} and %s_nodetime.png\n", out, out))

